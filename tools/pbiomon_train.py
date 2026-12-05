#!/usr/bin/env python3
"""Run a pinned Pbiomon comparison and resume from an intact epoch checkpoint."""

import argparse
import csv
import datetime as dt
import fcntl
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time


TRAIN_IMAGE_SIZE = 640
TRAIN_REPORT_INTERVAL = 50
TEST_BATCH_PER_GPU = 8
DETECTION_METRICS = ("metrics/precision(B)", "metrics/recall(B)", "metrics/mAP50(B)", "metrics/mAP50-95(B)")


def compact_training_video_settings():
    import cv2

    return {
        "encoding": "webp_lossless",
        "imgsz": TRAIN_IMAGE_SIZE,
        "ultralytics": "8.4.220",
        "opencv": cv2.__version__,
        "opencv_build_sha256": hashlib.sha256(cv2.getBuildInformation().encode()).hexdigest(),
    }


def checksum(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def check_file(path, expected):
    if not path.is_file() or checksum(path) != expected:
        raise ValueError(f"Digest mismatch or missing file: {path}")
    return path


def write_json(path, value):
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def local_child(root, relative):
    path = (root / relative).resolve()
    if root not in path.parents:
        raise ValueError(f"Path outside dataset: {relative}")
    return path


def verify_dataset(spec, purpose):
    receipt = check_file(Path(spec["receipt"]).resolve(), spec["sha256"])
    seal = json.loads(receipt.read_bytes())
    if seal["purpose"] != purpose or seal["status"] != "frozen":
        raise ValueError("Dataset purpose or freeze status does not match the experiment")
    small_class = seal.get("split_policy") == "small_class_train_test"
    if purpose == "comparison":
        sources = seal["train_sources"]
        if not sources["legacy"] or not (sources["archive_photo"] + sources["archive_video"]):
            raise ValueError("A formal comparison needs accepted legacy and archive samples")
        if not seal["split_sizes"]["test"]:
            raise ValueError("Independent test set is empty")
        artifacts = ("manifest.jsonl.gz", "classes.json", "train.txt", "test.txt")
        if not small_class:
            artifacts += ("val.txt",)
        for artifact in artifacts:
            if artifact not in seal["files"]:
                raise ValueError(f"Dataset receipt is missing {artifact}")
    root = receipt.parent
    files = {
        name: check_file(local_child(root, name), digest)
        for name, digest in seal["files"].items()
    }
    if small_class:
        config = json.loads(files["data.yaml"].read_bytes())
        if (set(seal["split_sizes"]) != {"train", "test"} or "val.txt" in files
                or config["train"] != "train.txt" or config["val"] != "test.txt" or config["test"] != "test.txt"):
            raise ValueError("The train/test policy requires one shared held-out test manifest")
    return files["data.yaml"], seal["split_sizes"]


def continuation(run, experiment_digest, epoch_limit):
    for folder in sorted((run / "continuations").glob("epoch-*"), reverse=True):
        receipt = json.loads((folder / "receipt.json").read_bytes())
        if receipt["experiment_sha256"] != experiment_digest:
            raise ValueError(f"Checkpoint belongs to a different experiment: {folder}")
        if not 0 < receipt["completed_epochs"] < epoch_limit:
            continue
        return check_file(folder / "last.pt", receipt["checkpoint_sha256"]), receipt
    raise ValueError("No resumable epoch checkpoint")


def restore_outputs(run, checkpoint, previous):
    for name, relative in {"best.pt": "weights/best.pt", "results.csv": "results.csv"}.items():
        source = check_file(checkpoint.parent / name, previous["outputs"][name])
        target = run / relative
        temporary = target.with_name("." + target.name + ".restore")
        shutil.copyfile(source, temporary)
        temporary.replace(target)


def preserve_legacy_head(model, weights, old_count, new_count):
    import torch
    from ultralytics.nn.modules.head import Detect

    original, expanded = weights.model[-1], model.model[-1]
    if (
        type(original) is not Detect or type(expanded) is not Detect
        or original.nc != old_count or expanded.nc != new_count
        or original.end2end or expanded.end2end
        or len(original.cv3) != len(expanded.cv3)
    ):
        raise ValueError("Strategy A needs a compatible YOLO11m detection head")
    with torch.no_grad():
        for old_branch, new_branch in zip(original.cv3, expanded.cv3):
            old_out, new_out = old_branch[-1], new_branch[-1]
            if (
                not isinstance(old_out, torch.nn.Conv2d)
                or not isinstance(new_out, torch.nn.Conv2d)
                or old_out.weight.shape != new_out.weight[:old_count].shape
                or old_out.bias is None or new_out.bias is None
                or old_out.bias.shape != new_out.bias[:old_count].shape
            ):
                raise ValueError("Strategy A classification output cannot be expanded in place")
            new_out.weight[:old_count].copy_(old_out.weight)
            new_out.bias[:old_count].copy_(old_out.bias)
            if not (
                torch.equal(new_out.weight[:old_count], old_out.weight)
                and torch.equal(new_out.bias[:old_count], old_out.bias)
            ):
                raise ValueError("Strategy A legacy class weights failed transfer verification")
    return len(original.cv3)


def run_training(args, experiment, experiment_digest, run, data, counts, initial):
    purpose = experiment["purpose"]
    options = experiment["training"]
    external = args.ddp_worker and "local_gpus" in options
    report_test_each_epoch = external and purpose == "comparison" and set(counts) == {"train", "test"}
    gpus = options.get("gpus", 1)
    local_gpus = options["local_gpus"] if external else gpus
    batch = int(os.environ.get("PBIO_GLOBAL_BATCH", options["batch"])) if external else options["batch"]
    rank = int(os.environ.get("RANK", "-1"))
    leader = rank in (-1, 0)
    os.environ["YOLO_OFFLINE"] = "true"
    os.environ["YOLO_CONFIG_DIR"] = str(run / "config" / str(rank))
    os.environ["MPLCONFIGDIR"] = str(run / "matplotlib" / str(rank))

    import torch
    import ultralytics
    import yaml
    from ultralytics import YOLO, settings
    from ultralytics.data import utils as dataset_utils
    from ultralytics.models.yolo.detect import DetectionTrainer

    requested = experiment["runtime"]
    runtime = {
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "ultralytics": ultralytics.__version__,
    }
    if requested != runtime:
        raise ValueError(f"Runtime mismatch: expected {requested}, got {runtime}")
    spec = experiment["dataset"]
    dataset_receipt = check_file(Path(spec["receipt"]).resolve(), spec["sha256"])
    seal = json.loads(dataset_receipt.read_bytes())
    compact = [seal[name]["settings"] for name in ("prepared_archive_training", "compact_training_video") if name in seal]
    if compact:
        actual = compact_training_video_settings()
        if actual["ultralytics"] != ultralytics.__version__ or any(expected != actual for expected in compact):
            raise ValueError("Prepared training media requires the sealed Ultralytics and OpenCV settings")
    if not torch.cuda.is_available() or torch.cuda.device_count() != local_gpus:
        raise ValueError(f"Set CUDA_VISIBLE_DEVICES to exactly {local_gpus} available GPU(s)")
    device = ",".join(str(index) for index in range(local_gpus))
    settings.update({
        k: False for k in ("sync", "hub", "wandb", "mlflow", "neptune", "clearml",
                          "comet", "tensorboard") if k in settings
    })
    font = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
    if font.is_file():
        dataset_utils.check_font = lambda *unused, **kwargs: font
    definition = yaml.safe_load(data.read_text(encoding="utf-8"))
    if definition.get("download"):
        raise ValueError("Frozen data YAML must reference local data")
    names = definition["names"]
    if isinstance(names, list):
        names = dict(enumerate(names))
    if sorted(names) != list(range(len(names))):
        raise ValueError("Dataset class IDs must be contiguous")
    if purpose == "comparison":
        registry = json.loads(data.with_name("classes.json").read_bytes())
        if [(row["id"], row["name"]) for row in registry] != sorted(names.items()):
            raise ValueError("Class registry and dataset YAML disagree")

    trainer_type = None
    if external:
        class ClusterDetectionTrainer(DetectionTrainer):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.world_size = gpus

            def get_dataloader(self, dataset_path, batch_size=16, rank=0, mode="train"):
                if mode == "val" and report_test_each_epoch:
                    batch_size = min(batch_size, TEST_BATCH_PER_GPU)
                return super().get_dataloader(dataset_path, batch_size, rank, mode)

            def _setup_ddp(self):
                # LOCAL_RANK addresses the local CUDA mask, RANK the global NCCL group.
                torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
                self.device = torch.device("cuda", torch.cuda.current_device())
                os.environ["TORCH_NCCL_BLOCKING_WAIT"] = "1"
                torch.distributed.init_process_group(
                    backend="nccl", timeout=dt.timedelta(minutes=20),
                    rank=rank, world_size=gpus,
                )

            def final_eval(self):
                # The last epoch already evaluates the test loader on every rank.
                # The standalone best.pt recheck invokes DDP metric collection on rank zero alone.
                pass

        trainer_type = ClusterDetectionTrainer
    if args.resume:
        checkpoint, previous = continuation(run, experiment_digest, options["epochs"])
        model = YOLO(str(checkpoint), task="detect")
        if (
            model.ckpt.get("optimizer") is None
            or not model.ckpt.get("scaler")
            or model.ckpt["epoch"] + 1 != previous["completed_epochs"]
            or Path(model.ckpt["train_args"]["data"]).resolve() != data
            or model.names != names
        ):
            raise ValueError("Resume checkpoint does not contain the expected data and training state")
    else:
        model = YOLO(str(initial), task="detect")
        if args.strategy == "A":
            old_names = model.names
            if any(names.get(index) != name for index, name in old_names.items()):
                raise ValueError("Strategy A requires all original class IDs and names")
            if len(names) > len(old_names):
                class ExpandedDetectionTrainer(trainer_type or DetectionTrainer):
                    def get_model(self, cfg=None, weights=None, verbose=True):
                        target = super().get_model(cfg=cfg, weights=weights, verbose=verbose)
                        levels = preserve_legacy_head(target, weights, len(old_names), len(names))
                        if leader:
                            write_json(run / "head-transfer.json", {
                                "legacy_classes": len(old_names), "total_classes": len(names),
                                "added_classes": len(names) - len(old_names), "verified_head_levels": levels,
                            })
                        return target

                trainer_type = ExpandedDetectionTrainer

    gc_frozen = False

    def check_loaded(trainer):
        nonlocal gc_frozen
        actual = {"train": len(trainer.train_loader.dataset), "val": len(trainer.test_loader.dataset)}
        expected = {"train": counts["train"], "val": counts["val"] if "val" in counts else counts["test"]}
        if actual != expected:
            raise ValueError(f"Ultralytics loaded unexpected split sizes: {actual}")
        dataset = trainer.train_loader.dataset
        if compact and (
            dataset.imgsz != TRAIN_IMAGE_SIZE or dataset.rect or dataset.tile or trainer.args.multi_scale
        ):
            raise ValueError("Prepared training media requires the fixed 640 detection loader")
        if not trainer.amp:
            raise ValueError("FP16 AMP did not pass runtime checks")
        if external and purpose == "comparison" and not gc.get_freeze_count():
            # The loaded dataset lives for the run. Scanning its object graph between steps
            # can pause one rank for seconds while the others wait for its next reduction.
            gc.collect()
            gc.freeze()
            gc_frozen = True
            print(f"Pbiomon rank {rank}: froze {gc.get_freeze_count()} initialized Python objects", flush=True)

    def save_continuation(trainer):
        completed = trainer.epoch + 1
        if completed >= options["epochs"]:
            return
        base = run / "continuations"
        base.mkdir(exist_ok=True)
        temporary = base / f".epoch-{completed:06d}-{os.getpid()}"
        temporary.mkdir()
        hashes = {}
        for source in (trainer.last, trainer.best, trainer.csv):
            copied = temporary / source.name
            shutil.copyfile(source, copied)
            with copied.open("rb") as stream:
                os.fsync(stream.fileno())
            hashes[copied.name] = checksum(copied)
        write_json(temporary / "receipt.json", {
            "completed_epochs": completed, "experiment_sha256": experiment_digest,
            "checkpoint_sha256": hashes.pop("last.pt"), "outputs": hashes,
        })
        temporary.rename(base / f"epoch-{completed:06d}")
        if args.pause_after == completed:
            trainer.stop = True

    def mark_resume(trainer):
        if not args.resume or not leader:
            return
        if trainer.start_epoch != previous["completed_epochs"] or not trainer.optimizer.state:
            raise ValueError("Optimizer or epoch was not restored")
        write_json(run / "resume-verified.json", {
            **previous, "strategy": args.strategy, "optimizer_states": len(trainer.optimizer.state),
            "scaler": trainer.scaler.state_dict(), "resumed_at": dt.datetime.now().astimezone().isoformat(),
        })

    def write_test_report(trainer, epoch, metrics, checkpoint_digest):
        if not leader:
            return
        if metrics is None:
            raise ValueError(f"Missing held-out test metrics at epoch {epoch}")
        scores = {key: float(metrics[key]) for key in DETECTION_METRICS}
        if not all(map(math.isfinite, scores.values())):
            raise ValueError(f"Non-finite held-out test metrics at epoch {epoch}")
        reports = run / "epoch-test-metrics"
        reports.mkdir(exist_ok=True)
        result = {"strategy": args.strategy, "epoch": epoch, "split": "test", "images": counts["test"],
                  "experiment_sha256": experiment_digest, "dataset_receipt_sha256": spec["sha256"],
                  "checkpoint_sha256": checkpoint_digest, "world_size": gpus,
                  "batch_per_gpu": trainer.test_loader.batch_size, "metrics": scores,
                  "at": dt.datetime.now().astimezone().isoformat()}
        write_json(reports / f"epoch-{epoch:06d}.json", result)
        print("Pbiomon test metrics " + json.dumps(result, ensure_ascii=False), flush=True)

    def evaluate_for_report(trainer):
        # Keep intermediate test results out of checkpoint selection and early stopping.
        best_fitness = trainer.best_fitness
        try:
            trainer._clear_memory(0.5)
            metrics, _ = trainer.validate()
            return metrics
        finally:
            trainer.best_fitness = best_fitness

    def report_completed_epoch(trainer):
        epoch = trainer.epoch + 1
        if epoch < options["epochs"]:
            metrics = evaluate_for_report(trainer)
            if leader:
                receipt = run / "continuations" / f"epoch-{epoch:06d}" / "receipt.json"
                write_test_report(trainer, epoch, metrics, json.loads(receipt.read_bytes())["checkpoint_sha256"])
        elif leader:
            write_test_report(trainer, epoch, trainer.metrics, checksum(trainer.last))

    def report_resumed_checkpoint(trainer):
        if not args.resume:
            return
        completed = previous["completed_epochs"]
        path = run / "epoch-test-metrics" / f"epoch-{completed:06d}.json"
        existing = json.loads(path.read_bytes()) if leader and path.is_file() else {}
        already_reported = [existing.get("checkpoint_sha256") == previous["checkpoint_sha256"]]
        torch.distributed.broadcast_object_list(already_reported, src=0)
        if already_reported[0]:
            return
        with (checkpoint.parent / "results.csv").open(newline="") as stream:
            last_epoch = list(csv.DictReader(stream, skipinitialspace=True))[-1]
        # The validator needs loss names and tensor shapes before the first resumed batch.
        loss_items = {key.removeprefix("train/"): torch.tensor(float(value), device=trainer.device)
                      for key, value in last_epoch.items() if key.startswith("train/")}
        if int(last_epoch["epoch"]) != completed or not loss_items:
            raise ValueError("The resumed checkpoint has no matching training loss record")
        original_epoch = getattr(trainer, "epoch", None)
        original_loss = trainer.loss
        original_loss_items = getattr(trainer, "loss_items", None)
        trainer.epoch = completed - 1
        trainer.loss_items = loss_items
        trainer.loss = sum(loss_items.values())
        try:
            metrics = evaluate_for_report(trainer)
        finally:
            trainer.epoch = original_epoch if original_epoch is not None else completed - 1
            trainer.loss = original_loss
            trainer.loss_items = original_loss_items
        write_test_report(trainer, completed, metrics, previous["checkpoint_sha256"])

    model.add_callback("on_train_start", check_loaded)
    model.add_callback("on_train_start", mark_resume)
    model.add_callback("on_model_save", save_continuation)
    if report_test_each_epoch:
        model.add_callback("on_train_start", report_resumed_checkpoint)
        model.add_callback("on_fit_epoch_end", report_completed_epoch)
    if external and leader:
        progress_path = Path(os.environ["PBIO_TRAIN_PROGRESS"])
        phase, batches, epoch_step, last_event = "initializing", 0, 0, 0.0
        latest_training_metrics = None

        def progress(trainer=None, *, force=False):
            nonlocal last_event
            current = time.monotonic()
            if force or current - last_event >= 20:
                last_event = current
                write_json(progress_path, {
                    "phase": phase, "epoch": getattr(trainer, "epoch", -1) + 1,
                    "batches": batches, "world_size": gpus, "batch": batch,
                    "training_metrics": latest_training_metrics,
                    "at": dt.datetime.now().astimezone().isoformat(),
                })

        def count_batch(trainer):
            nonlocal batches, epoch_step, latest_training_metrics
            batches += 1
            epoch_step += 1
            due = epoch_step % TRAIN_REPORT_INTERVAL == 0
            if due:
                latest_training_metrics = {
                    "strategy": args.strategy, "epoch": trainer.epoch + 1,
                    "epoch_step": epoch_step, "steps_per_epoch": len(trainer.train_loader),
                    "batch": batch, "losses": trainer.label_loss_items(trainer.tloss),
                    "at": dt.datetime.now().astimezone().isoformat(),
                }
                encoded = json.dumps(latest_training_metrics, ensure_ascii=False)
                with progress_path.with_name("training-metrics.jsonl").open("a", encoding="utf-8") as stream:
                    stream.write(encoded + "\n")
                print("Pbiomon training metrics " + encoded, flush=True)
            progress(trainer, force=due)

        def begin_epoch(trainer):
            nonlocal phase, epoch_step, latest_training_metrics
            phase = "training"
            epoch_step = 0
            latest_training_metrics = None
            progress(trainer, force=True)

        def begin_evaluation(_validator):
            nonlocal phase
            phase = "evaluating"
            progress(model.trainer, force=True)

        progress(force=True)
        model.add_callback("on_train_epoch_start", begin_epoch)
        model.add_callback("on_train_batch_end", count_batch)
        model.add_callback("on_val_start", begin_evaluation)
        model.add_callback("on_val_batch_end", lambda _: progress(model.trainer))
        model.add_callback("on_fit_epoch_end", lambda trainer: progress(trainer, force=True))
    common = {
        "data": str(data), "epochs": options["epochs"], "batch": batch,
        "imgsz": TRAIN_IMAGE_SIZE, "workers": options["workers"], "device": device, "amp": True,
        "optimizer": "AdamW", "lr0": options["lr0"], "nbs": options["nbs"],
        "seed": options["seed"], "patience": 0, "val": "val" in counts, "plots": False,
        "cache": False, "compile": False, "pretrained": True,
        "project": str(run.parent), "name": run.name, "exist_ok": True,
    }
    if purpose == "launch-check":
        common.update(close_mosaic=0, mosaic=0.0, verbose=False)
    try:
        if args.resume:
            resume_overrides = {"batch": batch, "workers": options["workers"]} if external else {}
            model.train(trainer=trainer_type, resume=str(checkpoint), data=str(data), device=device,
                        save_dir=str(run), **resume_overrides)
        else:
            model.train(trainer=trainer_type, **common)
    finally:
        if gc_frozen:
            gc.unfreeze()
    if external and torch.distributed.is_initialized():
        torch.distributed.barrier(device_ids=[int(os.environ["LOCAL_RANK"])])
        torch.distributed.destroy_process_group()
    if not leader:
        return
    finished = model.trainer.epoch + 1 >= options["epochs"]
    write_json(run / "training-status.json", {
        "status": "complete" if finished else "paused",
        "strategy": args.strategy, "purpose": purpose,
        "experiment_sha256": experiment_digest, "completed_epochs": model.trainer.epoch + 1,
        "last_sha256": checksum(model.trainer.last), "best_sha256": checksum(model.trainer.best),
        "updated_at": dt.datetime.now().astimezone().isoformat(),
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--strategy", choices=("A", "B", "C"), required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--pause-after", type=int, help="Pause a launch check after the specified epoch")
    parser.add_argument("--ddp-worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    os.umask(0o077)
    raw = args.experiment.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    plan = json.loads(raw)
    purpose = plan["purpose"]
    if purpose not in ("launch-check", "comparison") or set(plan["weights"]) != {"A", "B", "C"}:
        parser.error("Invalid experiment purpose or strategy list")
    if args.pause_after is not None and (
        purpose != "launch-check" or args.resume or not 0 < args.pause_after < plan["training"]["epochs"]
    ):
        parser.error("--pause-after requires a new launch check and a non-final epoch")
    data, counts = verify_dataset(plan["dataset"], purpose)
    spec = plan["weights"][args.strategy]
    initial = check_file(Path(spec["path"]).resolve(), spec["sha256"])
    root = Path(plan["runs"]).resolve() / digest[:16]
    root.mkdir(parents=True, exist_ok=True)
    run = root / args.strategy
    if "local_gpus" in plan["training"]:
        if not args.ddp_worker:
            parser.error("Launch this distributed experiment through the serial trainer")
        rank, world, local_rank, local_world = (
            int(os.environ[name]) for name in ("RANK", "WORLD_SIZE", "LOCAL_RANK", "LOCAL_WORLD_SIZE")
        )
        training = plan["training"]
        batch = int(os.environ.get("PBIO_GLOBAL_BATCH", training["batch"]))
        if (world != training["gpus"] or local_world != training["local_gpus"]
                or not 0 <= rank < world or not 0 <= local_rank < local_world <= world
                or not world <= batch <= training["batch"] or batch % world
                or (run / "experiment.json").read_bytes() != raw):
            raise ValueError("Distributed worker differs from the prepared cluster experiment")
        run_training(args, plan, digest, run, data, counts, initial)
        return
    gpus = plan["training"].get("gpus", 1)
    if type(gpus) is not int or gpus < 1 or plan["training"]["batch"] % gpus:
        parser.error("Training batch must be divisible by the GPU count")
    if args.ddp_worker:
        if (
            int(os.environ.get("WORLD_SIZE", "0")) != gpus
            or int(os.environ.get("LOCAL_WORLD_SIZE", "0")) != gpus
            or (run / "experiment.json").read_bytes() != raw
        ):
            raise ValueError("Distributed workers must use the prepared single-node experiment")
        run_training(args, plan, digest, run, data, counts, initial)
        return
    reached = run / "training-status.json"
    with (root / f"{args.strategy}.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.resume:
            if (run / "experiment.json").read_bytes() != raw:
                raise ValueError("Existing run has a different experiment")
            if reached.is_file() and json.loads(reached.read_bytes())["status"] == "complete":
                raise ValueError("Run already completed")
            checkpoint, previous = continuation(run, digest, plan["training"]["epochs"])
            restore_outputs(run, checkpoint, previous)
        else:
            run.mkdir()
            (run / "experiment.json").write_bytes(raw)
        if gpus == 1:
            run_training(args, plan, digest, run, data, counts, initial)
        else:
            subprocess.run([
                sys.executable, "-m", "torch.distributed.run", "--standalone",
                "--nproc-per-node", str(gpus), str(Path(__file__).resolve()), *sys.argv[1:], "--ddp-worker",
            ], check=True)


if __name__ == "__main__":
    main()
