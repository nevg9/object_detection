#!/usr/bin/env python3
"""Transfer a dataset stream between the configured peers using pinned mutual TLS."""

import argparse
from contextlib import ExitStack
from dataclasses import dataclass
import hashlib
from ipaddress import ip_address
import json
from pathlib import Path
import selectors
import socket
import ssl
import struct
import subprocess
import sys
import time


CHUNK = 1024 * 1024


def save(path, value):
    scratch = path.with_name("." + path.name + ".tmp")
    scratch.write_text(json.dumps(value, indent=2) + "\n")
    scratch.replace(path)


def read_exact(stream, size):
    data = stream.read(size)
    if len(data) != size:
        raise EOFError("Work stream ended before its sealed boundary")
    return data


def tls_context(directory, server):
    kind = ssl.PROTOCOL_TLS_SERVER if server else ssl.PROTOCOL_TLS_CLIENT
    tls = ssl.SSLContext(kind)
    tls.minimum_version = ssl.TLSVersion.TLSv1_2
    tls.check_hostname = False
    tls.verify_mode = ssl.CERT_REQUIRED
    tls.load_cert_chain(str(directory / "local.crt"), str(directory / "local.key"))
    peer = directory / "peer.crt"
    tls.load_verify_locations(cafile=str(peer))
    return tls, hashlib.sha256(ssl.PEM_cert_to_DER_cert(peer.read_text())).digest()


def authenticate(connection, expected):
    if hashlib.sha256(connection.getpeercert(binary_form=True)).digest() != expected:
        raise ValueError("Unexpected task peer certificate")


def scoped_address(value):
    address, _, interface = value.partition("%")
    ip = ip_address(address)
    if ip.version == 4:
        if interface:
            raise ValueError("An IPv4 address cannot have an interface scope")
        return str(ip), 0
    if ip.is_link_local != bool(interface):
        raise ValueError("A link-local IPv6 address requires an interface scope")
    return str(ip), 0, 0, socket.if_nametoindex(interface) if interface else 0


@dataclass(frozen=True)
class Route:
    name: str
    local: tuple
    peer: tuple

    @classmethod
    def from_addresses(cls, name, local, peer):
        source, target = scoped_address(local), scoped_address(peer)
        if len(source) != len(target) or source[2:] != target[2:]:
            raise ValueError("The stream endpoints must share an address family and interface")
        return cls(name, source, target)

    @property
    def family(self):
        return socket.AF_INET6 if len(self.local) == 4 else socket.AF_INET

    def matches(self, client):
        return ip_address(client[0]) == ip_address(self.peer[0]) and client[3:] == self.peer[3:]


def configured_routes(local, peer):
    primary = Route.from_addresses("management", local, peer)
    path = Path(__file__).resolve().with_name("transfer-route.json")
    if not path.is_file():
        return (primary,)
    config = json.loads(path.read_bytes())
    if (config["management_local"], config["management_peer"]) != (local, peer):
        return (primary,)
    try:
        fast = Route.from_addresses("fast_ipv6", config["fast_local"], config["fast_peer"])
    except OSError as error:
        print(f"Preferred stream interface unavailable. {error}", file=sys.stderr)
        return (primary,)
    if fast.family != socket.AF_INET6 or not fast.local[3] or not fast.peer[3]:
        raise ValueError("The preferred stream route requires scoped link-local IPv6 addresses")
    return primary, fast


def listen(route, port):
    server = socket.socket(route.family, socket.SOCK_STREAM)
    try:
        if route.family == socket.AF_INET6:
            server.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 1)
        server.bind((route.local[0], port, *route.local[2:]))
        server.listen(1)
    except OSError:
        server.close()
        raise
    return server


def accept_peer(selector):
    deadline = time.monotonic() + 120
    while time.monotonic() < deadline:
        for key, _ in selector.select(max(0, deadline - time.monotonic())):
            connection, address = key.fileobj.accept()
            if key.data.matches(address):
                return connection, key.data.name
            connection.close()
    raise TimeoutError("The configured stream peer did not connect")


def connect_peer(routes, port):
    for route in reversed(routes):
        raw = None
        try:
            raw = socket.socket(route.family, socket.SOCK_STREAM)
            raw.settimeout(3 if route.name == "fast_ipv6" else 20)
            raw.bind(route.local)
            raw.connect((route.peer[0], port, *route.peer[2:]))
            return raw, route.name
        except OSError as error:
            if raw is not None:
                raw.close()
            if route.name == "management":
                raise
            print(f"Preferred stream connection unavailable. {error}", file=sys.stderr)


def send(args, routes):
    start = time.monotonic()
    tls, pin = tls_context(args.keys, True)
    total = 0
    digest = hashlib.sha256()
    with ExitStack() as listeners, selectors.DefaultSelector() as selector:
        primary = listeners.enter_context(listen(routes[0], 0))
        port = primary.getsockname()[1]
        selector.register(primary, selectors.EVENT_READ, routes[0])
        for route in routes[1:]:
            try:
                fast = listeners.enter_context(listen(route, port))
            except OSError as error:
                print(f"Preferred stream listener unavailable. {error}", file=sys.stderr)
            else:
                selector.register(fast, selectors.EVENT_READ, route)
        save(args.receipt.with_suffix(".ready.json"), {
            "port": port, "bind": args.local, "transports": [key.data.name for key in selector.get_map().values()],
        })
        raw, transport = accept_peer(selector)
        with raw:
            raw.settimeout(120)
            with tls.wrap_socket(raw, server_side=True) as connection:
                authenticate(connection, pin)
                with subprocess.Popen(args.command, stdout=subprocess.PIPE) as process:
                    for block in iter(lambda: process.stdout.read(CHUNK), b""):
                        connection.sendall(struct.pack("!I", len(block)) + block)
                        total += len(block)
                        digest.update(block)
                    if process.wait():
                        raise RuntimeError("Source stream command failed")
                connection.sendall(struct.pack("!I", 0) + digest.digest())
    save(args.receipt, {"status": "sent", "bytes": total, "sha256": digest.hexdigest(),
                        "seconds": round(time.monotonic() - start, 3), "transport": transport})


def receive(args, routes):
    start = time.monotonic()
    tls, pin = tls_context(args.keys, False)
    total = 0
    digest = hashlib.sha256()
    raw, transport = connect_peer(routes, args.port)
    with raw:
        raw.settimeout(120)
        with tls.wrap_socket(raw) as connection:
            authenticate(connection, pin)
            with connection.makefile("rb") as stream, subprocess.Popen(args.command, stdin=subprocess.PIPE) as process:
                while size := struct.unpack("!I", read_exact(stream, 4))[0]:
                    if size > CHUNK:
                        raise ValueError("Oversized transfer chunk")
                    block = read_exact(stream, size)
                    process.stdin.write(block)
                    total += size
                    digest.update(block)
                if read_exact(stream, 32) != digest.digest():
                    raise ValueError("Full work stream digest mismatch")
                process.stdin.close()
                if process.wait():
                    raise RuntimeError("Destination stream command failed")
    save(args.receipt, {"status": "received", "bytes": total, "sha256": digest.hexdigest(),
                        "seconds": round(time.monotonic() - start, 3), "transport": transport})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("send", "receive"))
    parser.add_argument("--keys", type=Path, required=True)
    parser.add_argument("--local", required=True)
    parser.add_argument("--peer", required=True)
    parser.add_argument("--port", type=int)
    parser.add_argument("--receipt", type=Path, required=True)
    argv = sys.argv[1:]
    if "--" not in argv:
        parser.error("Supply the stream command after --")
    split = argv.index("--")
    args = parser.parse_args(argv[:split])
    args.command = argv[split + 1:]
    if not args.command or args.mode == "receive" and not 1 <= (args.port or 0) <= 65535:
        parser.error("A stream command and, for receive, a valid port are required")
    routes = configured_routes(args.local, args.peer)
    (send if args.mode == "send" else receive)(args, routes)


if __name__ == "__main__":
    main()
