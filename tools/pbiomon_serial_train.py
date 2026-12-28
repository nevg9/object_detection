#!/usr/bin/env python3
"""Run the sealed Pbiomon comparison serially on a fixed multi-node GPU fleet."""

import argparse
import concurrent.futures
import csv
import datetime as dt
import fcntl
import hashlib
import json
import os
import re
import shlex
import signal
import socket
import subprocess
import sys
import time
import uuid
from pathlib import Path

from pbiomon_train import (
    check_file, checksum, continuation, restore_outputs, strategy_training_options, verify_dataset, write_json,
)
from pbiomon_verify_replica_legacy import check_preseed_proof, frozen_legacy_catalog


STRATEGIES = ("A", "B", "C")
WAIT_SECONDS = 30


def now():
    return dt.datetime.now().astimezone().isoformat(timespec="seconds")


def read_json(path):
    return json.loads(path.read_bytes())


def optional_json(path):
    return read_json(path) if path.is_file() else None


def get_output(*args, timeout=15):
    return subprocess.check_output(args, text=True, timeout=timeout).strip()


def select_cards(exclusion_file):
    exclusions = optional_json(exclusion_file) or {"excluded": []}
    excluded = {card["uuid"] for card in exclusions["excluded"]}
    rows = get_output("nvidia-smi", "--query-gpu=index,uuid,name,memory.used,utilization.gpu,"
                      "ecc.errors.uncorrected.volatile.total", "--format=csv,noheader,nounits")
    apps = get_output("nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader")
    held = {row[0].strip() for row in csv.reader(apps.splitlines()) if row}
    return [gpu.strip() for _, gpu, model, memory, util, ecc in csv.reader(rows.splitlines())
            if model.strip() == "Tesla T4" and gpu.strip() not in excluded | held
            and int(memory) < 64 and int(util) == 0 and ecc.strip() == "0"]


def start_tick(pid):
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        return int(fields[19]) if fields[0] != "Z" else None
    except FileNotFoundError:
        return None


def boot_id():
    return Path("/proc/sys/kernel/random/boot_id").read_text().strip()


class SerialTraining:
    def __init__(self, config_path):
        self.config_path = config_path.resolve()
        self.config = read_json(config_path)
        self.root = Path(self.config["root"]).resolve()
        self.work = self.root / "serial-training"
        self.attempts = self.work / "attempts"
        self.name = self.config["node"]
        self.nodes = self.config["nodes"]
        self.leader = next(iter(self.nodes))
        self.local_gpus = self.config["training"]["local_gpus"]
        self.world = len(self.nodes) * self.local_gpus
        configured_strategies = self.config.get("strategies")
        if configured_strategies is not None:
            self.strategies = tuple(configured_strategies)
            if not self.strategies or any(s not in STRATEGIES for s in self.strategies):
                raise ValueError(f"Invalid strategies list: {self.strategies}")
        else:
            self.strategies = STRATEGIES
        if self.config["training"]["gpus"] != self.world:
            raise ValueError("The configured world size must cover every node's allocation")
        self.work.mkdir(parents=True, exist_ok=True)
        self.attempts.mkdir(exist_ok=True)

    def signal(self, status, **fields):
        write_json(self.work / "status.json", {"status": status, "at": now(), **fields})

    def event(self, event, **fields):
        with (self.work / "events.jsonl").open("a", encoding="utf-8") as log:
            log.write(json.dumps({"event": event, "at": now(), **fields}, ensure_ascii=False) + "\n")

    def attempt_dir(self, identifier):
        if not re.fullmatch(r"[ABC]-[0-9a-f]{12}", identifier):
            raise ValueError("Invalid attempt identifier")
        return self.attempts / identifier

    def status(self, identifier, *, check_gpu=True):
        directory = self.attempt_dir(identifier)
        ended = optional_json(directory / "exit.json")
        if ended is not None:
            return ended
        launch = optional_json(directory / "launch.json")
        if not launch:
            return {"status": "not_started"}
        if (launch["start_tick"] is not None and launch.get("boot_id") == boot_id()
                and start_tick(launch["pid"]) == launch["start_tick"]):
            if not check_gpu:
                return {"status": "running", **launch}
            rows = get_output("nvidia-smi", "--query-gpu=uuid,ecc.errors.uncorrected.volatile.total",
                              "--format=csv,noheader,nounits")
            errors = [gpu.strip() for gpu, ecc in csv.reader(rows.splitlines())
                      if gpu.strip() in launch["cards"] and ecc.strip() != "0"]
            return {"status": "running", "uncorrectable_gpu_errors": errors, **launch}
        path = directory / "torchrun.log"
        with path.open("rb") as log:
            log.seek(max(0, path.stat().st_size - 8000))
            tail = log.read().decode(errors="replace")
        return {"status": "lost", **launch, "tail": tail}

    def stop(self, identifier):
        state = self.status(identifier, check_gpu=False)
        if state["status"] != "running":
            return state
        pid = state["pid"]
        if os.getpgid(pid) != pid:
            raise ValueError("Worker process group changed")
        try:
            os.killpg(pid, signal.SIGTERM)
        except ProcessLookupError:
            return self.status(identifier, check_gpu=False)
        for _ in range(10):
            if start_tick(pid) != state["start_tick"]:
                break
            time.sleep(1)
        if start_tick(pid) == state["start_tick"]:
            os.killpg(pid, signal.SIGKILL)
        return {"status": "terminated", "pid": pid}

    def resources(self):
        network = self.nodes[self.name]
        fast = get_output("ip", "-4", "-o", "addr", "show", "dev", network["fast_if"])
        reachable = all(
            subprocess.run(["ping", "-q", "-I", network["fast"], "-c", "1", "-W", "2", node["fast"]],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0
            for name, node in self.nodes.items() if name != self.name
        ) if network["fast"] + "/" in fast else False
        return {"idle": select_cards(Path(self.config["exclusions"])), "fast": reachable,
                "free_bytes": os.statvfs(self.root).f_bavail * os.statvfs(self.root).f_frsize}

    def dataset(self):
        loader = optional_json(self.root / "data-loader-verification.json")
        if loader is None:
            return None
        if loader["status"] != "data_loader_verified":
            raise ValueError("The sealed dataset has no successful loader receipt")
        return {"receipt": str(self.root / "frozen" / "receipt.json"),
                "sha256": loader["dataset_receipt_sha256"]}, loader

    def validate_replica(self, directory, spec, loader, purpose):
        local = {**spec, "receipt": str(directory / "receipt.json")}
        _, sizes = verify_dataset(local, purpose)
        if sizes != loader["split_sizes"]:
            raise ValueError("Replica split sizes differ from the verified loader")
        has_derived = bool(self.derived_sync_dirs())
        for split, row in loader["verified_label_caches"].items():
            cache_path = directory / "labels" / (split + ".cache")
            if has_derived:
                if not cache_path.is_file():
                    raise ValueError(f"Missing label cache: {cache_path}")
            else:
                check_file(cache_path, row["sha256"])

    def preseed_matches(self, incoming, catalog):
        if not catalog:
            return False
        try:
            check_preseed_proof(incoming, self.work / "legacy-byte-proof", catalog)
        except (OSError, ValueError, KeyError, TypeError, EOFError):
            return False
        return True

    def replica(self, payload):
        spec, loader, purpose = payload["dataset"], payload["loader"], payload["purpose"]
        final = self.root / "frozen"
        existing = optional_json(self.work / "replica.json")
        reused = False
        if final.is_dir():
            if existing and existing["dataset"] == spec:
                return existing
            self.validate_replica(final, spec, loader, purpose)
        else:
            incoming = self.root / ".frozen-replica"
            catalog = payload.get("legacy_catalog")
            if not payload.get("transfer_complete"):
                return {"status": "awaiting_replica", "reuse_legacy": self.preseed_matches(incoming, catalog)}
            self.validate_replica(incoming, spec, loader, purpose)
            if payload.get("reused_legacy"):
                if not self.preseed_matches(incoming, catalog):
                    return {"status": "legacy_proof_changed"}
                reused = True
            incoming.rename(final)
        proof = {"status": "replica_verified", "dataset": spec, "at": now(), "reused_legacy": reused}
        write_json(self.work / "replica.json", proof)
        return proof

    def experiment_path(self, digest):
        if not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError("Invalid experiment digest")
        return self.work / "experiments" / (digest + ".json")

    def run_dir(self, job):
        return self.work / "runs" / job["experiment_sha256"][:16] / job["strategy"]

    def node_start(self, job):
        directory = self.attempt_dir(job["id"])
        directory.mkdir(exist_ok=True)
        with (directory / "launch.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            previous = self.status(job["id"], check_gpu=False)
            if previous["status"] != "not_started":
                return previous
            if job["strategy"] not in STRATEGIES or job["strategy"] != job["id"][0]:
                raise ValueError("Attempt and strategy disagree")
            cards = job["allocation"][self.name]
            if len(cards) != self.local_gpus or not set(cards) <= set(self.resources()["idle"]):
                raise RuntimeError("The planned cards have become occupied or unhealthy")
            experiment = check_file(self.experiment_path(job["experiment_sha256"]), job["experiment_sha256"])
            run = self.run_dir(job)
            run.mkdir(parents=True, exist_ok=True)
            raw = experiment.read_bytes()
            target = run / "experiment.json"
            if target.exists() and target.read_bytes() != raw:
                raise ValueError("Existing run differs from the sealed experiment")
            target.write_bytes(raw)
            write_json(directory / "job.json", job)
            with (directory / "torchrun.log").open("xb") as log:
                worker = subprocess.Popen(
                    [sys.executable, str(Path(__file__).resolve()), str(self.config_path), "node", job["id"]],
                    stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                )
            launch = {"pid": worker.pid, "start_tick": start_tick(worker.pid), "boot_id": boot_id(),
                      "cards": cards, "at": now()}
            write_json(directory / "launch.json", launch)
            return {"status": "running", **launch}

    def run_node(self, identifier):
        directory = self.attempt_dir(identifier)
        job = read_json(directory / "job.json")
        network = self.nodes[self.name]
        interface = network["fast_if"] if job["fabric"] == "fast" else network["management_if"]
        runtime = ":".join((network["pythonpath"], str(Path(__file__).resolve().parent)))
        environment = {
            **os.environ, "PYTHONPATH": runtime, "PYTHONDONTWRITEBYTECODE": "1", "YOLO_OFFLINE": "true",
            "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
            "CUDA_VISIBLE_DEVICES": ",".join(job["allocation"][self.name]),
            "NCCL_SOCKET_IFNAME": "=" + interface, "NCCL_IB_DISABLE": "1", "NCCL_DEBUG": "WARN",
            "PBIO_TRAIN_PROGRESS": str(directory / "progress.json"), "PBIO_GLOBAL_BATCH": str(job["batch"]),
        }
        command = [
            network["python"], "-m", "torch.distributed.run", "--nnodes", str(len(self.nodes)),
            "--nproc-per-node", str(self.local_gpus), "--node-rank", str(list(self.nodes).index(self.name)),
            "--master-addr", job["master"], "--master-port", str(job["port"]), "--max-restarts", "0",
            str(Path(__file__).with_name("pbiomon_train.py")),
            "--experiment", str(self.experiment_path(job["experiment_sha256"])),
            "--strategy", job["strategy"], "--ddp-worker",
        ]
        if job["resume"]:
            command.append("--resume")
        if job.get("pause_after"):
            command.extend(["--pause-after", str(job["pause_after"])])
        result = subprocess.run(command, env=environment)
        path = directory / "torchrun.log"
        with path.open("rb") as log:
            log.seek(max(0, path.stat().st_size - 16000))
            tail = log.read().decode(errors="replace")
        write_json(directory / "exit.json", {"status": "complete" if result.returncode == 0 else "failed",
                                             "exit_code": result.returncode, "at": now(), "tail": tail})

    def serve(self, verb, payload):
        if verb == "resources":
            return self.resources()
        if verb == "replica":
            return self.replica(payload)
        if verb == "start":
            return self.node_start(payload)
        if verb in ("status", "stop"):
            return (self.status if verb == "status" else self.stop)(payload["id"])
        raise ValueError("Unsupported worker operation")

    def ssh(self, key):
        keys = Path(self.config.get("ssh_keys", self.work / "keys"))
        return [
            "ssh", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes", "-o", "IdentitiesOnly=yes",
            "-o", "ConnectTimeout=8", "-o", "ServerAliveInterval=10", "-o", "ServerAliveCountMax=3",
            "-o", f"UserKnownHostsFile={keys / 'known_hosts'}",
            "-i", str(keys / key),
        ]

    def rpc(self, name, verb, payload=None):
        if name == self.name:
            return self.serve(verb, payload)
        host = self.nodes[name]["management"]
        command = self.config["ssh_scope"] + " " + verb
        result = subprocess.check_output([*self.ssh("worker"), "yuzhong@" + host, command],
                                         input=json.dumps(payload), text=True,
                                         timeout=600 if verb == "replica" else 45)
        return json.loads(result)

    def all_nodes(self, action):
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(self.nodes)) as pool:
            calls = {name: pool.submit(action, name) for name in self.nodes}
            results = {}
            for name, future in calls.items():
                try:
                    results[name] = future.result()
                except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
                    results[name] = {"status": "unreachable", "error": str(exc)}
        return results

    def copy(self, name, source, target, fabric, *, checksum_files=False, exclude_verified_legacy=False):
        host = self.nodes[name][fabric]
        command = ["rsync", "-a", "--mkpath", "--partial-dir=.pbiomon-partial", "--timeout=900",
                   "-e", shlex.join(self.ssh("replica"))]
        if checksum_files:
            command.extend(["--checksum", "--delete-delay"])
        if exclude_verified_legacy:
            command.extend(["--exclude=/images/train/legacy_*.jpg", "--exclude=/images/test/legacy_*.jpg"])
        if source.is_dir():
            command.append(str(source) + "/")
        else:
            command.append(str(source))
        command.append("yuzhong@" + host + ":" + self.config.get("transfer_prefix", "") + target)
        subprocess.run(command, check=True)

    def sync_replica(self, name, payload, fabric):
        if name == self.name:
            self.validate_replica(self.root / "frozen", payload["dataset"], payload["loader"], payload["purpose"])
            return {"status": "replica_verified"}
        result = self.rpc(name, "replica", payload)
        if result["status"] == "replica_verified":
            return result
        if result.get("reuse_legacy"):
            self.copy(name, self.root / "frozen", ".frozen-replica/", fabric, checksum_files=True,
                      exclude_verified_legacy=True)
            result = self.rpc(name, "replica", {**payload, "transfer_complete": True, "reused_legacy": True})
            if result["status"] != "legacy_proof_changed":
                return result
        self.copy(name, self.root / "frozen", ".frozen-replica/", fabric, checksum_files=True)
        return self.rpc(name, "replica", {**payload, "transfer_complete": True})

    def derived_sync_dirs(self):
        """Collect unique derived train_manifest / copy-paste directories under self.root to replicate."""
        seen = []
        training = self.config.get("training", {})
        overrides = training.get("strategy_overrides", {})
        for strategy in self.strategies:
            override = overrides.get(strategy, {})
            spec = override.get("train_manifest", training.get("train_manifest"))
            if not spec:
                continue
            receipt_path = check_file(Path(spec["receipt"]).resolve(), spec["sha256"])
            seal = json.loads(receipt_path.read_bytes())
            for folder in (receipt_path.parent,):
                rel = folder.relative_to(self.root)
                if rel not in seen:
                    seen.append(rel)
            cp_receipt = seal.get("copypaste_receipt")
            if cp_receipt:
                cp_path = check_file(Path(cp_receipt).resolve(), seal["copypaste_receipt_sha256"])
                cp_rel = cp_path.parent.relative_to(self.root)
                if cp_rel not in seen:
                    seen.append(cp_rel)
        return seen

    def prepare_experiment(self, spec):
        weights = self.config["weights"]
        for weight in weights.values():
            check_file(Path(weight["path"]), weight["sha256"])
        experiment = {
            "purpose": self.config["purpose"], "dataset": spec, "runtime": self.config["runtime"],
            "training": self.config["training"], "runs": str(self.work / "runs"), "weights": weights,
        }
        raw = (json.dumps(experiment, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode()
        digest = hashlib.sha256(raw).hexdigest()
        plan = self.experiment_path(digest)
        plan.parent.mkdir(exist_ok=True)
        if not plan.exists():
            temporary = plan.with_suffix(".tmp")
            temporary.write_bytes(raw)
            temporary.replace(plan)
        check_file(plan, digest)
        return digest, plan

    def monitor(self, job, *, launch):
        directory = self.attempt_dir(job["id"])
        if launch:
            started = self.all_nodes(lambda node: self.rpc(node, "start", job))
            if any(row["status"] not in {"running", "complete"} for row in started.values()):
                self.all_nodes(lambda node: self.rpc(node, "stop", job))
                return started
        while True:
            states = self.all_nodes(lambda node: self.rpc(node, "status", job))
            progress = optional_json(directory / "progress.json")
            self.signal("running", job=job, progress=progress,
                        nodes={name: row["status"] for name, row in states.items()})
            if all(row["status"] == "complete" for row in states.values()):
                return states
            last_progress = (directory / "progress.json").stat().st_mtime if progress else (
                dt.datetime.fromisoformat(job["queued_at"]).timestamp()
            )
            age = time.time() - last_progress
            if (any(row["status"] in {"failed", "lost", "not_started"}
                    or row.get("uncorrectable_gpu_errors") for row in states.values()) or age > 3600):
                self.all_nodes(lambda node: self.rpc(node, "stop", job))
                return states
            time.sleep(WAIT_SECONDS)

    def coordinate(self):
        if self.name != self.leader:
            raise ValueError("Run the coordinator on the rank-zero node")
        while not (ready := self.dataset()):
            finish = self.config.get("dataset_finish_status")
            dataset_progress = optional_json(Path(finish)) if finish else None
            if dataset_progress and dataset_progress["status"] == "dataset_preparation_failed":
                raise RuntimeError(f"Dataset preparation failed: {dataset_progress.get('reason')}")
            self.signal("waiting_for_verified_dataset", dataset_progress=dataset_progress)
            time.sleep(WAIT_SECONDS)
        spec, loader = ready
        digest, experiment = self.prepare_experiment(spec)
        payload = {"dataset": spec, "loader": loader, "purpose": self.config["purpose"]}
        self.signal("replicating_verified_dataset", dataset=spec, split_sizes=loader["split_sizes"])
        with (self.work / "replica-transfer.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if self.config.get("reuse_verified_legacy"):
                payload["legacy_catalog"] = frozen_legacy_catalog(self.root / "frozen", spec["sha256"])
            for _ in range(3):
                resources = self.all_nodes(lambda node: self.rpc(node, "resources"))
                fabric = "fast" if all(row.get("fast") for row in resources.values()) else "management"
                replicas = self.all_nodes(lambda node: self.sync_replica(node, payload, fabric))
                if all(row["status"] == "replica_verified" for row in replicas.values()):
                    break
                self.event("replica_retry", results=replicas)
                time.sleep(WAIT_SECONDS)
            else:
                raise RuntimeError(f"Dataset replication failed: {replicas}")
            if any(row.get("reused_legacy") for row in replicas.values()):
                if frozen_legacy_catalog(self.root / "frozen", spec["sha256"]) != payload["legacy_catalog"]:
                    raise ValueError("The source historical scope changed during replica synchronization")
        derived_dirs = self.derived_sync_dirs()
        for node in self.nodes:
            if node != self.name:
                self.copy(node, self.work / "weights", "serial-training/weights/", fabric)
                self.copy(node, experiment.parent, "serial-training/experiments/", fabric)
                for rel_dir in derived_dirs:
                    self.copy(node, self.root / rel_dir, str(rel_dir) + "/", fabric, checksum_files=True)
        self.event("fleet_inputs_verified", dataset=spec, split_sizes=loader["split_sizes"], fabric=fabric,
                   reused_legacy=[name for name, state in replicas.items() if state.get("reused_legacy")])

        active_path = self.work / "active-attempt.json"
        training = self.config["training"]
        report = {"dataset": spec, "split_sizes": loader["split_sizes"], "experiment_sha256": digest,
                  "strategies": {}}
        for strategy in self.strategies:
            run = self.run_dir({"experiment_sha256": digest, "strategy": strategy})
            attained = run / "training-status.json"
            if (status := optional_json(attained)) and status["status"] == "complete":
                report["strategies"][strategy] = self.verify_completed(run, digest)
                continue
            override = training.get("strategy_overrides", {}).get(strategy, {})
            batch, failures = int(override.get("batch", training["batch"])), 0
            while True:
                active = optional_json(active_path)
                if active and active["strategy"] == strategy and active["experiment_sha256"] == digest:
                    job = active
                    results = self.monitor(job, launch=False)
                else:
                    job, results = self.start_attempt(strategy, digest, batch, active_path, run)
                self.event("attempt_ended", job=job, nodes=results)
                active_path.unlink(missing_ok=True)
                if all(row["status"] == "complete" for row in results.values()):
                    status = read_json(attained)
                    if status["status"] == "paused" and job.get("pause_after"):
                        self.event("tested_checkpoint_pause", strategy=strategy, completed=status["completed_epochs"])
                        continue
                    report["strategies"][strategy] = self.verify_completed(run, digest)
                    write_json(self.work / "comparison-results.json", report)
                    self.event("strategy_complete", strategy=strategy, training=status)
                    break
                error = "\n".join(row.get("tail", "") + row.get("error", "") for row in results.values())
                failures += 1
                batch = job["batch"]
                if re.search(r"out of memory|OutOfMemoryError", error, re.IGNORECASE) and batch > self.world:
                    batch = max(self.world, batch - 2 * self.world if batch > 4 * self.world else (batch // (2 * self.world)) * self.world)
                    self.event("retry_smaller_microbatch", strategy=strategy, batch=batch)
                elif failures > 2:
                    raise RuntimeError(f"{strategy} failed repeatedly. See the latest attempt logs.")
                else:
                    self.event("retry_failed_attempt", strategy=strategy, attempt=job["id"])
                time.sleep(WAIT_SECONDS)
        write_json(self.work / "comparison-results.json", report)
        self.signal("complete", experiment_sha256=digest, dataset=spec, strategies=list(self.strategies))

    def verify_completed(self, run, digest):
        status = read_json(run / "training-status.json")
        expected_epochs = strategy_training_options(self.config["training"], status["strategy"])["epochs"]
        if (status["status"] != "complete" or status["experiment_sha256"] != digest
                or status["completed_epochs"] != expected_epochs):
            raise ValueError(f"Run did not complete the sealed schedule: {run}")
        check_file(run / "weights" / "last.pt", status["last_sha256"])
        check_file(run / "weights" / "best.pt", status["best_sha256"])
        with (run / "results.csv").open(newline="") as stream:
            final = list(csv.DictReader(stream, skipinitialspace=True))[-1]
        if int(final["epoch"]) != status["completed_epochs"]:
            raise ValueError("Recorded metrics do not match the final epoch")
        return {**status, "final_test_metrics": {key: float(value) for key, value in final.items()
                                                if key.startswith("metrics/")}}

    def start_attempt(self, strategy, digest, batch, active_path, run):
        resources = self.all_nodes(lambda node: self.rpc(node, "resources"))
        while any(len(row.get("idle", [])) < self.local_gpus for row in resources.values()):
            self.signal("waiting_for_training_cards", strategy=strategy,
                        requested=self.world, resources=resources)
            time.sleep(WAIT_SECONDS)
            resources = self.all_nodes(lambda node: self.rpc(node, "resources"))
        fabric = "fast" if all(row.get("fast") for row in resources.values()) else "management"
        master = self.nodes[self.leader][fabric]
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as rendezvous:
            rendezvous.bind((master, 0))
            port = rendezvous.getsockname()[1]
        root = run / "continuations"
        resume = any(root.glob("epoch-*"))
        if resume:
            expected_epochs = strategy_training_options(self.config["training"], strategy)["epochs"]
            checkpoint, record = continuation(run, digest, expected_epochs)
            restore_outputs(run, checkpoint, record)
            relative = str(checkpoint.parent.relative_to(self.root)) + "/"
            for node in self.nodes:
                if node != self.name:
                    self.copy(node, checkpoint.parent, relative, fabric)
        identifier = strategy + "-" + uuid.uuid4().hex[:12]
        if not resume and run.is_dir():
            archived = self.attempt_dir(identifier) / "prior-uncommitted"
            for relative in ("results.csv", "weights", "training-status.json"):
                prior = run / relative
                if prior.exists():
                    archived.mkdir(parents=True, exist_ok=True)
                    prior.rename(archived / prior.name)
        job = {
            "id": identifier, "strategy": strategy, "experiment_sha256": digest,
            "allocation": {node: row["idle"][:self.local_gpus] for node, row in resources.items()},
            "fabric": fabric, "master": master, "port": port, "batch": batch, "resume": resume,
            "queued_at": now(),
            "pause_after": self.config.get("pause_first", {}).get(strategy) if not resume else None,
        }
        write_json(active_path, job)
        self.event("starting_attempt", job=job)
        return job, self.monitor(job, launch=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("mode", choices=("coordinator", "worker", "node"))
    parser.add_argument("identifier", nargs="?")
    args = parser.parse_args()
    os.umask(0o077)
    fleet = SerialTraining(args.config)
    if args.mode == "worker":
        scope, verb = os.environ["SSH_ORIGINAL_COMMAND"].split(" ", 1)
        if scope != fleet.config["ssh_scope"]:
            raise ValueError("Unexpected worker scope")
        print(json.dumps(fleet.serve(verb, json.load(sys.stdin)), ensure_ascii=False))
    elif args.mode == "node":
        fleet.run_node(args.identifier)
    else:
        with (fleet.work / "coordinator.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            try:
                fleet.coordinate()
            except Exception as exc:
                fleet.signal("blocked", detail=str(exc))
                fleet.event("blocked", detail=str(exc))
                raise


if __name__ == "__main__":
    main()
