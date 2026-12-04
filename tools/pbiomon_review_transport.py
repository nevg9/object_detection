#!/usr/bin/env python3
"""Run sealed media review shards between two dedicated mutually authenticated peers."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
from queue import Empty, Queue
import socket
import socketserver
import ssl
import struct
import subprocess
import sys
import threading
import uuid

from pbiomon_train import checksum, write_json


CHUNK = 1024**2


def now():
    return dt.datetime.now().astimezone().isoformat(timespec="seconds")


def tls_for(keys, server):
    protocol = ssl.PROTOCOL_TLS_SERVER if server else ssl.PROTOCOL_TLS_CLIENT
    ctx = ssl.SSLContext(protocol)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_2
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_REQUIRED
    ctx.load_cert_chain(str(keys / "local.crt"), str(keys / "local.key"))
    peer = keys / "peer.crt"
    ctx.load_verify_locations(cafile=str(peer))
    return ctx, hashlib.sha256(ssl.PEM_cert_to_DER_cert(peer.read_text())).digest()


def require_peer(connection, pin):
    if hashlib.sha256(connection.getpeercert(binary_form=True)).digest() != pin:
        raise ValueError("Media review peer certificate does not match its pin")


def exact_bytes(stream, count):
    data = stream.read(count)
    if len(data) != count:
        raise EOFError("Incomplete verified review stream")
    return data


def stopping_process(process):
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def serve(args):
    run = args.work
    run.mkdir(parents=True, exist_ok=False)
    source_review = args.review / "receipt.json"
    seal = json.loads(source_review.read_bytes())
    if seal["status"] != "whole_archive_review_prepared":
        raise ValueError("The source review is not sealed")
    shards = seal["files"]
    mask = threading.BoundedSemaphore(args.parallel)
    tls, peer = tls_for(args.keys, True)

    class Server(socketserver.ThreadingTCPServer):
        daemon_threads = True

    class Request(socketserver.BaseRequestHandler):
        def handle(self):
            if self.client_address[0] != args.peer:
                return
            self.request.settimeout(180)
            with mask, tls.wrap_socket(self.request, server_side=True) as connection:
                require_peer(connection, peer)
                with connection.makefile("rb") as incoming:
                    if exact_bytes(incoming, 4) != b"PBIO":
                        raise ValueError("Invalid media review request")
                    shard, = struct.unpack("!H", exact_bytes(incoming, 2))
                if f"plan/{shard:02x}.jsonl.gz" not in shards:
                    raise ValueError("Requested shard is outside the sealed manifest")
                key = f"{shard:02x}-{uuid.uuid4().hex[:10]}"
                attempt = run / key
                tool = Path(__file__).with_name("pbiomon_review_media.py")
                cmd = [sys.executable, "-u", str(tool), "--archive", str(args.archive), "--review", str(args.review),
                       "--splits", str(args.splits), "--work", str(attempt), "--shard", str(shard),
                       "--workers", str(args.workers), "--scope", args.scope]
                if args.saved_heldout_views:
                    cmd.extend(("--saved-heldout-views", str(args.saved_heldout_views)))
                digest = hashlib.sha256()
                count = 0
                with (run / f"{key}.log").open("xb") as log, subprocess.Popen(
                    cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=log,
                ) as process:
                    try:
                        for block in iter(lambda: process.stdout.read(CHUNK), b""):
                            connection.sendall(struct.pack("!I", len(block)) + block)
                            digest.update(block)
                            count += len(block)
                        if process.wait():
                            raise RuntimeError(f"Archive media reader failed for shard {shard}")
                        connection.sendall(struct.pack("!I", 0) + digest.digest())
                    finally:
                        stopping_process(process)
                write_json(run / f"{key}.json", {"status":"sent", "bytes":count,
                           "sha256":digest.hexdigest(), "at":now(), "shard":shard})

    with Server((args.bind, 0), Request) as server:
        write_json(run / "ready.json", {"status":"listening", "port":server.server_address[1],
                   "review_receipt_sha256":checksum(source_review), "split_plan_sha256":checksum(args.splits),
                   "saved_heldout_views": bool(args.saved_heldout_views)})
        print((run / "ready.json").read_text(), flush=True)
        server.serve_forever()


def audit_shard(args, device, shard, tls, peer):
    dest = args.work / f"{shard:02x}"
    if (dest / "transport.json").is_file():
        evidence = json.loads((dest / "transport.json").read_bytes())
        if evidence["review_receipt_sha256"] != args.review_sha256:
            raise ValueError("A finished shard belongs to a different source snapshot")
        if checksum(dest / "receipt.json") != evidence["picture_review_receipt_sha256"]:
            raise ValueError("A finished shard has a changed receipt")
        return evidence
    attempt = args.work / f".{shard:02x}-{uuid.uuid4().hex[:10]}"
    tool = Path(__file__).with_name("pbiomon_review_models.py")
    cmd = [sys.executable, "-u", str(tool), "--out", str(attempt),
           "--primary", str(args.primary), "--primary-sha256", args.primary_sha256,
           "--secondary", str(args.secondary), "--secondary-sha256", args.secondary_sha256,
           "--control", str(args.control), "--batch", str(args.batch)]
    digest = hashlib.sha256()
    count = 0
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": device}
    with socket.create_connection((args.peer, args.port), timeout=25, source_address=(args.bind, 0)) as raw:
        raw.settimeout(180)
        with tls.wrap_socket(raw) as connection, (args.work / f"{attempt.name}.log").open("xb") as log:
            require_peer(connection, peer)
            connection.sendall(b"PBIO" + struct.pack("!H", shard))
            with connection.makefile("rb") as incoming, subprocess.Popen(
                cmd, stdin=subprocess.PIPE, stdout=log, stderr=subprocess.STDOUT, env=env,
            ) as process:
                try:
                    while size := struct.unpack("!I", exact_bytes(incoming, 4))[0]:
                        if size > CHUNK:
                            raise ValueError("Oversized media review chunk")
                        block = exact_bytes(incoming, size)
                        digest.update(block)
                        count += size
                        process.stdin.write(block)
                    if exact_bytes(incoming, 32) != digest.digest():
                        raise ValueError("Archive media review stream digest differs")
                    process.stdin.close()
                    if process.wait():
                        raise RuntimeError(f"Picture review failed for shard {shard} on device {device}")
                finally:
                    stopping_process(process)
    receipt_path = attempt / "receipt.json"
    seal = json.loads(receipt_path.read_bytes())
    if (seal["status"] != "picture_review_screened" or seal["input"]["shard"] != shard
            or seal["input"]["review_receipt_sha256"] != args.review_sha256
            or seal["input"]["split_plan_sha256"] != args.split_sha256):
        raise ValueError("Picture review receipt is outside the requested source and split")
    evidence = {"status":"verified", "device":device, "bytes":count, "stream_sha256":digest.hexdigest(),
                "at":now(), "review_receipt_sha256":args.review_sha256,
                "picture_review_receipt_sha256":checksum(receipt_path), "counts":seal["counts"], "shard":shard}
    write_json(attempt / "transport.json", evidence)
    attempt.rename(dest)
    return evidence


def audit(args):
    args.work.mkdir(parents=True, exist_ok=True)
    tls, peer = tls_for(args.keys, False)
    pending = Queue()
    for shard in args.shards:
        pending.put(shard)

    def worker(device):
        receipts = []
        while True:
            try:
                shard = pending.get_nowait()
            except Empty:
                return receipts
            for attempt in range(3):
                try:
                    receipt = audit_shard(args, device, shard, tls, peer)
                except (OSError, RuntimeError, EOFError) as error:
                    print(f"Attempt {attempt + 1} failed for shard {shard}: {error}", flush=True)
                    if attempt == 2:
                        raise
                else:
                    print(json.dumps(receipt), flush=True)
                    receipts.append(receipt)
                    break

    with ThreadPoolExecutor(max_workers=len(args.devices)) as pool:
        completed = [item for lane in pool.map(worker, args.devices) for item in lane]
    if {item["shard"] for item in completed} != set(args.shards):
        raise ValueError("Media review left missing shards")
    write_json(args.work / "receipt.json", {
        "status": "full_media_screen_complete", "at": now(), "review_receipt_sha256":args.review_sha256,
        "split_plan_sha256":args.split_sha256, "shards":sorted(args.shards),
        "shard_receipts": {str(row["shard"]): row["picture_review_receipt_sha256"] for row in completed},
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    server = sub.add_parser("serve")
    client = sub.add_parser("audit")
    for mode in (server, client):
        mode.add_argument("--keys", type=Path, required=True)
        mode.add_argument("--work", type=Path, required=True)
        mode.add_argument("--bind", required=True)
        mode.add_argument("--peer", required=True)
    for field in ("archive", "review", "splits"):
        server.add_argument(f"--{field}", type=Path, required=True)
    server.add_argument("--parallel", type=int, default=3)
    server.add_argument("--workers", type=int, default=4)
    server.add_argument("--scope", choices=("all", "training"), default="training")
    server.add_argument("--saved-heldout-views", type=Path)
    for field in ("primary", "secondary", "control"):
        client.add_argument(f"--{field}", type=Path, required=True)
    for field in ("primary-sha256", "secondary-sha256", "review-sha256", "split-sha256"):
        client.add_argument(f"--{field}", required=True)
    client.add_argument("--port", type=int, required=True)
    client.add_argument("--devices", nargs="+", required=True)
    client.add_argument("--shards", type=int, nargs="+", required=True)
    client.add_argument("--batch", type=int, default=16)
    args = parser.parse_args()
    os.umask(0o077)
    if args.mode == "serve":
        if args.saved_heldout_views and args.scope != "training":
            parser.error("--saved-heldout-views requires --scope training")
        serve(args)
    else:
        if (len(set(args.devices)) != len(args.devices) or len(set(args.shards)) != len(args.shards)
                or not all(0 <= shard < 256 for shard in args.shards)):
            parser.error("Review devices and shard IDs must be distinct")
        audit(args)


if __name__ == "__main__":
    main()
