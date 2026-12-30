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
SUPPORTED_OPTIMIZERS = ("SGD", "MuSGD", "AdamW", "auto")
BIAS_COLLAPSE_WARNING_THRESHOLD = -15.5
BUCKET_DEFINITIONS = (
    ("all", None, None),
    ("main_ge10", 10, None),
    ("main_ge20", 20, None),
    ("frequent", 1001, None),
    ("common", 20, 1000),
    ("rare_10_19", 10, 19),
    ("tail_lt10", 0, 9),
)


def default_close_mosaic(epochs):
    if epochs <= 5:
        return 0
    return min(10, max(1, round(epochs * 0.15)))


def strategy_training_options(training, strategy):
    merged = {key: value for key, value in training.items() if key != "strategy_overrides"}
    overrides = training.get("strategy_overrides", {})
    if overrides:
        if not isinstance(overrides, dict):
            raise ValueError("training.strategy_overrides must be a mapping")
        if strategy in overrides:
            if not isinstance(overrides[strategy], dict):
                raise ValueError(f"training.strategy_overrides[{strategy}] must be a mapping")
            merged.update(overrides[strategy])
    optimizer = merged.get("optimizer", "SGD")
    if optimizer not in SUPPORTED_OPTIMIZERS:
        raise ValueError(f"Unsupported optimizer: {optimizer}")
    epochs = int(merged["epochs"])
    if epochs < 1:
        raise ValueError("training.epochs must be positive")
    lr0 = float(merged["lr0"])
    if not (math.isfinite(lr0) and lr0 > 0):
        raise ValueError("training.lr0 must be finite and positive")
    warmup_bias_lr = float(merged.get("warmup_bias_lr", 0.0))
    if not (math.isfinite(warmup_bias_lr) and warmup_bias_lr >= 0.0):
        raise ValueError("training.warmup_bias_lr must be finite and non-negative")
    if optimizer == "AdamW" and warmup_bias_lr > lr0 * 1.0001:
        raise ValueError(
            f"Unsafe AdamW warmup_bias_lr={warmup_bias_lr} exceeds lr0={lr0}; "
            "this collapses long-tail classification biases during warmup"
        )
    close_mosaic = int(merged.get("close_mosaic", default_close_mosaic(epochs)))
    if not 0 <= close_mosaic <= epochs:
        raise ValueError("training.close_mosaic must be between 0 and epochs")
    use_film = bool(merged.get("use_film", False))
    film_v4 = bool(merged.get("film_v4", False)) and use_film
    free_bias = bool(merged.get("free_bias", False))
    legacy_eval_interval = int(merged.get("legacy_eval_interval", 1))
    if legacy_eval_interval < 1:
        raise ValueError("training.legacy_eval_interval must be >= 1")
    sp_temp = float(merged.get("sp_temp", 0.5))
    if not (math.isfinite(sp_temp) and sp_temp > 0):
        raise ValueError("training.sp_temp must be finite and positive")
    imgsz = int(merged.get("imgsz", TRAIN_IMAGE_SIZE))
    if imgsz < 32 or imgsz % 32 != 0:
        raise ValueError(f"training.imgsz must be a positive multiple of 32, got {imgsz}")
    watermark_margin = float(merged.get("watermark_margin", 0.08))
    if not (0.0 < watermark_margin < 0.35):
        raise ValueError("training.watermark_margin must be in (0.0, 0.35)")
    attr_dropout = float(merged.get("attr_dropout", 0.0))
    if not (0.0 <= attr_dropout < 0.8):
        raise ValueError("training.attr_dropout must be in [0.0, 0.8)")
    attr_label_smoothing = float(merged.get("attr_label_smoothing", 0.0))
    if not (0.0 <= attr_label_smoothing < 0.5):
        raise ValueError("training.attr_label_smoothing must be in [0.0, 0.5)")
    merged.update({
        "optimizer": optimizer,
        "epochs": epochs,
        "imgsz": imgsz,
        "lr0": lr0,
        "lrf": float(merged.get("lrf", 0.01)),
        "momentum": float(merged.get("momentum", 0.937)),
        "weight_decay": float(merged.get("weight_decay", 0.0005)),
        "warmup_epochs": float(merged.get("warmup_epochs", 3.0)),
        "warmup_bias_lr": warmup_bias_lr,
        "cos_lr": bool(merged.get("cos_lr", True)),
        "close_mosaic": close_mosaic,
        "erasing": float(merged.get("erasing", 0.0)),
        "mixup": float(merged.get("mixup", 0.0)),
        "mosaic": float(merged.get("mosaic", 1.0)),
        "copy_paste": float(merged.get("copy_paste", 0.0)),
        "degrees": float(merged.get("degrees", 0.0)),
        "translate": float(merged.get("translate", 0.1)),
        "scale": float(merged.get("scale", 0.5)),
        "fliplr": float(merged.get("fliplr", 0.5)),
        "hsv_h": float(merged.get("hsv_h", 0.015)),
        "hsv_s": float(merged.get("hsv_s", 0.7)),
        "hsv_v": float(merged.get("hsv_v", 0.4)),
        "camera_trap_aug": bool(merged.get("camera_trap_aug", False)),
        "watermark_mask": bool(merged.get("watermark_mask", False)),
        "watermark_mask_prob": float(merged.get("watermark_mask_prob", 0.35)),
        "watermark_margin": watermark_margin,
        "close_camera_trap_on_close_mosaic": bool(merged.get("close_camera_trap_on_close_mosaic", True)),
        "attr_head": bool(merged.get("attr_head", False)),
        "use_film": use_film,
        "film_v4": film_v4,
        "c_attr": int(merged.get("c_attr", 128)),
        "sp_emb_dim": int(merged.get("sp_emb_dim", 64)),
        "sp_temp": sp_temp,
        "cls_gender": float(merged.get("cls_gender", 0.30 if film_v4 else 0.15)),
        "cls_age": float(merged.get("cls_age", 0.30 if film_v4 else 0.15)),
        "attr_known_weight": float(
            merged.get("attr_known_weight", 0.35 if film_v4 else (0.40 if use_film else 0.30))
        ),
        "attr_dropout": attr_dropout,
        "attr_label_smoothing": attr_label_smoothing,
        "age_balance_power": float(merged.get("age_balance_power", 0.25 if film_v4 else 0.0)),
        "free_bias": free_bias,
        "protected_adamw": bool(merged.get("protected_adamw", optimizer == "AdamW" and not free_bias)),
        "cls_bias_eps": float(merged.get("cls_bias_eps", 1e-2)),
        "select_on_archive": bool(merged.get("select_on_archive", True)),
        "deterministic": bool(merged.get("deterministic", True)),
        "find_unused_parameters": bool(merged.get("find_unused_parameters", not film_v4)),
        "nccl_async_error_handling": bool(merged.get("nccl_async_error_handling", film_v4)),
        "legacy_eval_interval": legacy_eval_interval,
    })
    return merged


def should_run_full_eval(epoch, total_epochs, legacy_eval_interval):
    """Return True when this epoch should evaluate the full test set (Archive + Legacy)."""
    interval = max(1, int(legacy_eval_interval))
    return interval <= 1 or epoch >= total_epochs or (epoch % interval == 0)


def build_archive_subset_dataset(full_ds):
    """Build an in-memory Archive-only shallow copy of a val YOLODataset without touching .cache files."""
    import copy as copy_mod
    import numpy as np

    im_files = getattr(full_ds, "im_files", None)
    if not im_files:
        return None
    arch_indices = [i for i, f in enumerate(im_files) if not Path(f).name.startswith("legacy_")]
    if not arch_indices or len(arch_indices) == len(im_files):
        return None

    sub = copy_mod.copy(full_ds)
    n_arch = len(arch_indices)
    sub.im_files = [full_ds.im_files[i] for i in arch_indices]
    if getattr(full_ds, "labels", None) is not None:
        sub.labels = [full_ds.labels[i] for i in arch_indices]
    if getattr(full_ds, "npy_files", None) is not None and len(full_ds.npy_files) == len(im_files):
        sub.npy_files = [full_ds.npy_files[i] for i in arch_indices]
    sub.ni = n_arch
    sub.ims = [None] * n_arch
    sub.im_hw0 = [None] * n_arch
    sub.im_hw = [None] * n_arch
    sub.buffer = []
    if getattr(full_ds, "rect", False) and getattr(full_ds, "batch", None) is not None and getattr(full_ds, "batch_shapes", None) is not None:
        old_per_img_shapes = full_ds.batch_shapes[full_ds.batch]
        sub_shapes = old_per_img_shapes[arch_indices]
        new_bi = np.floor(np.arange(n_arch) / max(1, int(full_ds.batch_size))).astype(int)
        nb = int(new_bi[-1]) + 1
        sub.batch_shapes = np.stack([sub_shapes[new_bi == b].max(axis=0) for b in range(nb)], axis=0)
        sub.batch = new_bi
    return sub


def verify_derived_train_manifest(spec, dataset_receipt_sha256):
    if not isinstance(spec, dict) or not spec.get("receipt") or not spec.get("sha256"):
        raise ValueError("Derived train_manifest requires receipt path and sha256")
    receipt_path = check_file(Path(spec["receipt"]).resolve(), spec["sha256"])
    seal = json.loads(receipt_path.read_bytes())
    if seal.get("dataset_receipt_sha256") != dataset_receipt_sha256:
        raise ValueError("Derived train_manifest belongs to a different frozen dataset")
    manifest_file = local_child(receipt_path.parent, seal["train_manifest"])
    check_file(manifest_file, seal["train_manifest_sha256"])
    total_lines = int(seal["total_train_entries"])
    if total_lines < 1:
        raise ValueError("Derived train_manifest is empty")
    return manifest_file, total_lines, seal


def compute_bucket_metrics(ap_class_index, ap50_per_class, ap_per_class, p_per_class, r_per_class,
                           nt_per_class, train_class_counts):
    rows = []
    for idx, cid_raw in enumerate(ap_class_index):
        cid = int(cid_raw)
        targets = int(nt_per_class[cid]) if nt_per_class is not None and cid < len(nt_per_class) else 0
        rows.append({
            "class_id": cid,
            "train_images": int(train_class_counts.get(str(cid), 0)),
            "targets": targets,
            "ap50": float(ap50_per_class[idx]),
            "ap50_95": float(ap_per_class[idx]),
            "precision": float(p_per_class[idx]),
            "recall": float(r_per_class[idx]),
        })
    buckets = {}
    for name, low, high in BUCKET_DEFINITIONS:
        matched = [
            row for row in rows
            if (low is None or row["train_images"] >= low)
            and (high is None or row["train_images"] <= high)
        ]
        if matched:
            n = len(matched)
            buckets[name] = {
                "classes": n,
                "targets": sum(row["targets"] for row in matched),
                "precision": round(sum(row["precision"] for row in matched) / n, 6),
                "recall": round(sum(row["recall"] for row in matched) / n, 6),
                "mAP50": round(sum(row["ap50"] for row in matched) / n, 6),
                "mAP50-95": round(sum(row["ap50_95"] for row in matched) / n, 6),
            }
        else:
            buckets[name] = {
                "classes": 0, "targets": 0,
                "precision": None, "recall": None, "mAP50": None, "mAP50-95": None,
            }
    total_targets = sum(row["targets"] for row in rows)
    if total_targets > 0:
        buckets["weighted"] = {
            "classes": len(rows),
            "targets": total_targets,
            "mAP50": round(sum(row["ap50"] * row["targets"] for row in rows) / total_targets, 6),
            "mAP50-95": round(sum(row["ap50_95"] * row["targets"] for row in rows) / total_targets, 6),
        }
    else:
        buckets["weighted"] = {"classes": 0, "targets": 0, "mAP50": None, "mAP50-95": None}
    return buckets


def extract_validator_bucket_metrics(validator, train_class_counts):
    if validator is None or not hasattr(validator, "metrics") or validator.metrics is None:
        return None
    box = getattr(validator.metrics, "box", None)
    if box is None:
        return None
    ap_idx = getattr(box, "ap_class_index", None)
    if ap_idx is None or len(ap_idx) == 0:
        return None
    nt_per_class = getattr(validator.metrics, "nt_per_class", None)
    return compute_bucket_metrics(
        ap_idx, box.ap50, box.ap, box.p, box.r, nt_per_class, train_class_counts
    )


def compute_head_bias_health(model, train_class_counts, *, legacy_class_count=1167,
                             added_class_ids=None,
                             species_class_counts=None,
                             collapse_threshold=BIAS_COLLAPSE_WARNING_THRESHOLD):
    import torch

    unwrapped = getattr(model, "module", model)
    layers = getattr(unwrapped, "model", None)
    if layers is None or len(layers) == 0:
        return None
    head = layers[-1]
    branches = getattr(head, "one2one_cv3", None) or getattr(head, "cv3", None)
    if not branches:
        return None
    biases = [branch[-1].bias.detach().float().cpu() for branch in branches if branch[-1].bias is not None]
    if not biases:
        return None
    mean_bias = torch.stack(biases, dim=0).mean(dim=0)
    nc = int(mean_bias.numel())

    # If using AttrDetect (species head), match counts by species_class_counts
    effective_counts = train_class_counts
    use_species_mode = False
    if species_class_counts is not None and nc == len(species_class_counts):
        effective_counts = species_class_counts
        use_species_mode = True

    groups = {
        "train_1_10": [i for i in range(nc) if 1 <= int(effective_counts.get(str(i), 0)) <= 10],
        "train_11_50": [i for i in range(nc) if 11 <= int(effective_counts.get(str(i), 0)) <= 50],
        "train_51_200": [i for i in range(nc) if 51 <= int(effective_counts.get(str(i), 0)) <= 200],
        "train_gt10k": [i for i in range(nc) if int(effective_counts.get(str(i), 0)) > 10000],
    }
    if not use_species_mode:
        if added_class_ids is not None:
            valid_added = sorted(int(i) for i in added_class_ids if 0 <= int(i) < nc)
            if valid_added:
                groups["added_classes"] = valid_added
        elif nc > legacy_class_count:
            groups["added_classes"] = list(range(legacy_class_count, nc))

    stats = {}
    for name, indices in groups.items():
        if not indices:
            continue
        vals = mean_bias[indices]
        stats[name] = {
            "classes": len(indices),
            "mean": round(float(vals.mean()), 4),
            "min": round(float(vals.min()), 4),
            "max": round(float(vals.max()), 4),
        }
    tail = stats.get("train_1_10")
    collapse_warning = bool(tail is not None and tail["mean"] < collapse_threshold)
    return {
        "num_classes": nc,
        "collapse_threshold": collapse_threshold,
        "collapse_warning": collapse_warning,
        "groups": stats,
    }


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
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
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


def preserve_legacy_head(model, weights, old_count, new_count, *, new_weight_std=0.01, seed=0,
                         target_to_legacy=None):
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
    if target_to_legacy is not None:
        mapping = {}
        for dst, src in target_to_legacy.items():
            dst_i, src_i = int(dst), int(src)
            if not (0 <= dst_i < new_count and 0 <= src_i < old_count):
                raise ValueError(f"Strategy A legacy mapping out of range: {dst_i} <- {src_i}")
            mapping[dst_i] = src_i
    else:
        mapping = None
    generator = torch.Generator()
    generator.manual_seed(int(seed))
    with torch.no_grad():
        for old_branch, new_branch in zip(original.cv3, expanded.cv3):
            old_out, new_out = old_branch[-1], new_branch[-1]
            if (
                not isinstance(old_out, torch.nn.Conv2d)
                or not isinstance(new_out, torch.nn.Conv2d)
                or old_out.weight.shape[1:] != new_out.weight.shape[1:]
                or old_out.weight.shape[0] != old_count or new_out.weight.shape[0] != new_count
                or old_out.bias is None or new_out.bias is None
                or old_out.bias.shape[0] != old_count or new_out.bias.shape[0] != new_count
            ):
                raise ValueError("Strategy A classification output cannot be expanded in place")
            legacy_bias_prior = float(old_out.bias.detach().float().mean().item())
            if mapping is None:
                if new_count < old_count:
                    raise ValueError("Strategy A in-place expansion cannot shrink class count without target_to_legacy")
                new_out.weight[:old_count].copy_(old_out.weight)
                new_out.bias[:old_count].copy_(old_out.bias)
                if new_count > old_count:
                    # Keep newly added head slices calm at step 0 so random logits do not shock legacy classes.
                    added_w = torch.empty(
                        new_out.weight[old_count:].shape, dtype=torch.float32
                    ).normal_(0.0, float(new_weight_std), generator=generator)
                    new_out.weight[old_count:].copy_(added_w.to(device=new_out.weight.device, dtype=new_out.weight.dtype))
                    new_out.bias[old_count:].fill_(legacy_bias_prior)
                if not (
                    torch.equal(new_out.weight[:old_count], old_out.weight)
                    and torch.equal(new_out.bias[:old_count], old_out.bias)
                ):
                    raise ValueError("Strategy A legacy class weights failed transfer verification")
            else:
                # Initialize all new channels calmly first, then transfer every mapped legacy channel exactly.
                fresh_w = torch.empty(
                    new_out.weight.shape, dtype=torch.float32
                ).normal_(0.0, float(new_weight_std), generator=generator)
                new_out.weight.copy_(fresh_w.to(device=new_out.weight.device, dtype=new_out.weight.dtype))
                new_out.bias.fill_(legacy_bias_prior)
                for dst_i, src_i in sorted(mapping.items()):
                    new_out.weight[dst_i].copy_(old_out.weight[src_i])
                    new_out.bias[dst_i].copy_(old_out.bias[src_i])
                for dst_i, src_i in sorted(mapping.items()):
                    if not (
                        torch.equal(new_out.weight[dst_i], old_out.weight[src_i])
                        and torch.equal(new_out.bias[dst_i], old_out.bias[src_i])
                    ):
                        raise ValueError(f"Strategy A mapped legacy class failed transfer verification: {dst_i} <- {src_i}")
    return len(original.cv3)


def run_training(args, experiment, experiment_digest, run, data, counts, initial):
    purpose = experiment["purpose"]
    options = strategy_training_options(experiment["training"], args.strategy)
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

    import copy as copy_mod
    import cv2
    import numpy as np
    import torch
    import torchvision
    import ultralytics
    import yaml
    from ultralytics import YOLO, settings
    from ultralytics.data import utils as dataset_utils
    from ultralytics.models.yolo.detect import DetectionTrainer, DetectionValidator
    from ultralytics.utils import RANK as ULTRA_RANK
    from ultralytics.utils.metrics import box_iou
    import pbiomon_attr_head
    import pbiomon_augment

    # Prevent OpenCV thread oversubscription on 32-core 8-GPU nodes and enable TensorCore autotuning for fixed 640px.
    cv2.setNumThreads(0)
    cv2.ocl.setUseOpenCL(False)
    torch.backends.cudnn.benchmark = True
    pbiomon_attr_head.install_attr_criterion_hook()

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
    class_counts_path = dataset_receipt.parent / "class-counts.json"
    train_class_counts = (
        json.loads(class_counts_path.read_bytes()).get("train", {}).get("images", {})
        if class_counts_path.is_file() else {}
    )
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
    registry = None
    added_class_ids = None
    attr_schema = None
    sp_train_counts = None
    if purpose == "comparison":
        registry = json.loads(data.with_name("classes.json").read_bytes())
        if [(row["id"], row["name"]) for row in registry] != sorted(names.items()):
            raise ValueError("Class registry and dataset YAML disagree")
        if registry and any("source_legacy_id" in row for row in registry):
            added_class_ids = [int(row["id"]) for row in registry if row.get("source_legacy_id") is None]
        if registry and any("species" in row for row in registry):
            attr_schema = pbiomon_attr_head.build_attribute_schema(registry)
            sp_train_counts = pbiomon_attr_head.aggregate_species_train_counts(
                train_class_counts, attr_schema["cls_to_sp"], attr_schema["nc_sp"]
            )

    expected_train_count = counts["train"]
    effective_data = data
    if options.get("train_manifest"):
        derived_train_file, derived_count, derived_seal = verify_derived_train_manifest(
            options["train_manifest"], spec["sha256"]
        )
        expected_train_count = derived_count
        effective_data = run / "derived-data.yaml"
        derived_def = {
            **definition,
            "path": str(data.parent.resolve()),
            "train": str(derived_train_file),
            "val": definition["val"],
            "test": definition["test"],
            "names": [names[i] for i in range(len(names))],
        }
        if leader:
            write_json(effective_data, derived_def)
            write_json(run / "derived-train-manifest.json", {
                "receipt": str(Path(options["train_manifest"]["receipt"]).resolve()),
                "sha256": options["train_manifest"]["sha256"],
                "train_manifest": str(derived_train_file),
                "total_train_entries": derived_count,
                "derived_kind": derived_seal.get("kind"),
            })
        elif not effective_data.is_file():
            # Ensure non-leader workers on other nodes also have their local derived-data.yaml.
            write_json(effective_data, derived_def)

    split_validator_cls = None
    if attr_schema is not None:
        _cls_to_sp_list = attr_schema["cls_to_sp"]
        _cls_to_g_list = attr_schema["cls_to_g"]
        _cls_to_a_list = attr_schema["cls_to_a"]

        class PbiomonSplitValidator(DetectionValidator):
            def init_metrics(self, model):
                super().init_metrics(model)
                self._im_is_archive = []
                self._sp_stats = {"tp": [], "conf": [], "pred_cls": [], "target_cls": []}
                self._attr_counts = []
                self.cohort_metrics = None
                self._cls_to_sp_t = torch.tensor(_cls_to_sp_list, dtype=torch.long, device=self.device)
                self._cls_to_g_t = torch.tensor(_cls_to_g_list, dtype=torch.long, device=self.device)
                self._cls_to_a_t = torch.tensor(_cls_to_a_list, dtype=torch.long, device=self.device)

            def update_metrics(self, preds, batch):
                super().update_metrics(preds, batch)
                im_files = batch.get("im_file") or []
                for si, pred in enumerate(preds):
                    fname = Path(im_files[si]).name if si < len(im_files) else ""
                    self._im_is_archive.append(not fname.startswith("legacy_"))
                    pbatch = self._prepare_batch(si, batch)
                    predn = self._prepare_pred(pred)
                    gt_cls = pbatch["cls"].long()
                    gt_sp = self._cls_to_sp_t[gt_cls] if len(gt_cls) else gt_cls
                    if len(predn["cls"]):
                        p_cls = predn["cls"].long()
                        p_sp = self._cls_to_sp_t[p_cls]
                        keep = torchvision.ops.batched_nms(predn["bboxes"], predn["conf"], p_sp, 0.7)
                        sp_predn = {
                            "bboxes": predn["bboxes"][keep],
                            "conf": predn["conf"][keep],
                            "cls": p_sp[keep].to(predn["cls"].dtype),
                        }
                        kept_raw_cls = p_cls[keep]
                    else:
                        sp_predn = {"bboxes": predn["bboxes"], "conf": predn["conf"], "cls": predn["cls"]}
                        kept_raw_cls = predn["cls"].long()
                    sp_pbatch = {**pbatch, "cls": gt_sp.to(pbatch["cls"].dtype)}
                    sp_stat = self._process_batch(sp_predn, sp_pbatch)
                    _to_np = lambda t: t.detach().cpu().numpy() if hasattr(t, "detach") else np.asarray(t)
                    self._sp_stats["tp"].append(_to_np(sp_stat["tp"]))
                    self._sp_stats["conf"].append(_to_np(sp_predn["conf"]))
                    self._sp_stats["pred_cls"].append(_to_np(sp_predn["cls"]))
                    self._sp_stats["target_cls"].append(_to_np(sp_pbatch["cls"]))

                    # Attribute accuracy @ conf>=0.25 & IoU>=0.50 on species-matched boxes
                    g_ok = g_tot = a_ok = a_tot = 0
                    if len(gt_cls) and len(kept_raw_cls):
                        c_keep = sp_predn["conf"] >= 0.25
                        if c_keep.any():
                            pb = sp_predn["bboxes"][c_keep]
                            pc = kept_raw_cls[c_keep]
                            psp = sp_predn["cls"][c_keep].long()
                            ious = box_iou(pbatch["bboxes"], pb)  # (N_gt, N_pred)
                            same_sp = gt_sp.unsqueeze(1) == psp.unsqueeze(0)
                            ious_same = ious * same_sp.to(ious.dtype)
                            best_iou, best_j = ious_same.max(dim=1)
                            matched = best_iou >= 0.50
                            if matched.any():
                                m_gt_cls = gt_cls[matched]
                                m_pr_cls = pc[best_j[matched]]
                                gt_g = self._cls_to_g_t[m_gt_cls]
                                pr_g = self._cls_to_g_t[m_pr_cls]
                                mg = gt_g > 0
                                g_tot = int(mg.sum().item())
                                g_ok = int((pr_g[mg] == gt_g[mg]).sum().item()) if g_tot else 0
                                gt_a = self._cls_to_a_t[m_gt_cls]
                                pr_a = self._cls_to_a_t[m_pr_cls]
                                ma = gt_a > 0
                                a_tot = int(ma.sum().item())
                                a_ok = int((pr_a[ma] == gt_a[ma]).sum().item()) if a_tot else 0
                    self._attr_counts.append((g_ok, g_tot, a_ok, a_tot))

            def gather_stats(self):
                super().gather_stats()
                if torch.distributed.is_available() and torch.distributed.is_initialized():
                    payload = (self._im_is_archive, self._sp_stats, self._attr_counts)
                    if ULTRA_RANK == 0:
                        gathered = [None] * torch.distributed.get_world_size()
                        torch.distributed.gather_object(payload, gathered, dst=0)
                        merged_arch, merged_attr = [], []
                        merged_sp = {"tp": [], "conf": [], "pred_cls": [], "target_cls": []}
                        for im_a, sp_d, at_l in gathered:
                            merged_arch.extend(im_a)
                            merged_attr.extend(at_l)
                            for k in merged_sp:
                                merged_sp[k].extend(sp_d[k])
                        self._im_is_archive = merged_arch
                        self._sp_stats = merged_sp
                        self._attr_counts = merged_attr
                    else:
                        torch.distributed.gather_object(payload, None, dst=0)
                        self._im_is_archive = []
                        self._sp_stats = {"tp": [], "conf": [], "pred_cls": [], "target_cls": []}
                        self._attr_counts = []

            def get_stats(self):
                if ULTRA_RANK in (-1, 0):
                    self.cohort_metrics = pbiomon_attr_head.compute_split_cohort_report(
                        self.metrics.stats,
                        self._sp_stats,
                        self._im_is_archive,
                        self._attr_counts,
                        train_class_counts,
                        sp_train_counts,
                        compute_bucket_metrics,
                    )
                return super().get_stats()

        split_validator_cls = PbiomonSplitValidator

    class PbiomonDetectionTrainer(DetectionTrainer):
        def __init__(self, *t_args, **t_kwargs):
            super().__init__(*t_args, **t_kwargs)
            self._archive_test_loader = None
            if external:
                self.world_size = gpus

        def build_dataset(self, img_path, mode="train", batch=None):
            ds = super().build_dataset(img_path, mode=mode, batch=batch)
            if mode == "train" and (options["camera_trap_aug"] or options["watermark_mask"]):
                pbiomon_augment.install_camera_trap_transforms(
                    ds,
                    camera_trap_aug=options["camera_trap_aug"],
                    watermark_mask=options["watermark_mask"],
                    watermark_mask_prob=options["watermark_mask_prob"],
                    watermark_margin=options["watermark_margin"],
                    close_degrade_on_close_mosaic=options["close_camera_trap_on_close_mosaic"],
                )
            return ds

        def get_dataloader(self, dataset_path, batch_size=16, rank=0, mode="train"):
            if external and mode == "val" and report_test_each_epoch:
                batch_size = min(batch_size, TEST_BATCH_PER_GPU)
            return super().get_dataloader(dataset_path, batch_size, rank, mode)

        def get_archive_test_loader(self):
            if self._archive_test_loader is not None:
                return self._archive_test_loader
            from ultralytics.data.build import build_dataloader

            arch_ds = build_archive_subset_dataset(self.test_loader.dataset)
            if arch_ds is None:
                return None
            val_rank = rank if external else ULTRA_RANK
            val_workers = min(2, max(1, options["workers"]))
            self._archive_test_loader = build_dataloader(
                arch_ds,
                batch=self.test_loader.batch_size,
                workers=val_workers,
                shuffle=False,
                rank=val_rank,
                device=self.device,
            )
            return self._archive_test_loader

        def _setup_ddp(self):
            if external:
                # LOCAL_RANK addresses the local CUDA mask, RANK the global NCCL group.
                torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
                self.device = torch.device("cuda", torch.cuda.current_device())
                if options["nccl_async_error_handling"]:
                    os.environ.pop("TORCH_NCCL_BLOCKING_WAIT", None)
                    os.environ["TORCH_NCCL_ASYNC_ERROR_HANDLING"] = "1"
                else:
                    os.environ["TORCH_NCCL_BLOCKING_WAIT"] = "1"
                torch.distributed.init_process_group(
                    backend="nccl", timeout=dt.timedelta(minutes=20),
                    rank=rank, world_size=gpus,
                )
            else:
                super()._setup_ddp()

        def _setup_train(self):
            if not options["find_unused_parameters"] and self.world_size > 1:
                orig_ddp = torch.nn.parallel.DistributedDataParallel

                def _fast_ddp(*d_args, **d_kwargs):
                    d_kwargs["find_unused_parameters"] = False
                    return orig_ddp(*d_args, **d_kwargs)

                torch.nn.parallel.DistributedDataParallel = _fast_ddp
                try:
                    super()._setup_train()
                finally:
                    torch.nn.parallel.DistributedDataParallel = orig_ddp
            else:
                super()._setup_train()

        def final_eval(self):
            if external:
                # The last epoch already evaluates the test loader on every rank.
                # The standalone best.pt recheck invokes DDP metric collection on rank zero alone.
                pass
            else:
                super().final_eval()

        def get_model(self, cfg=None, weights=None, verbose=True):
            target = super().get_model(cfg=cfg, weights=weights, verbose=verbose)
            if options["attr_head"] and registry is not None:
                source_head = None
                if weights is not None:
                    w_layers = getattr(weights, "model", None)
                    if w_layers and isinstance(w_layers[-1], pbiomon_attr_head.AttrDetect):
                        source_head = w_layers[-1]
                info = pbiomon_attr_head.upgrade_model_to_attr_detect(
                    target, registry, train_class_counts, counts["train"], seed=options["seed"],
                    use_film=options["use_film"], c_attr=options["c_attr"],
                    sp_emb_dim=options["sp_emb_dim"], free_bias=options["free_bias"],
                    film_v4=options["film_v4"], sp_temp=options["sp_temp"],
                    age_balance_power=options["age_balance_power"],
                    cls_gender=options["cls_gender"], cls_age=options["cls_age"],
                    attr_known_weight=options["attr_known_weight"],
                    attr_dropout=options["attr_dropout"],
                    attr_label_smoothing=options["attr_label_smoothing"],
                    source_head=source_head,
                )
                if leader and not info.get("already_upgraded"):
                    write_json(run / "attr-head.json", {
                        "nc": info["nc"],
                        "nc_sp": info["nc_sp"],
                        "use_film": info.get("use_film"),
                        "film_v4": info.get("film_v4"),
                        "c_attr": info.get("c_attr"),
                        "sp_emb_dim": info.get("sp_emb_dim"),
                        "sp_temp": info.get("sp_temp"),
                        "free_bias": info.get("free_bias"),
                        "warm_started": info.get("warm_started"),
                        "attr_gender_gain": info.get("attr_gender_gain"),
                        "attr_age_gain": info.get("attr_age_gain"),
                        "attr_known_weight": info.get("attr_known_weight"),
                        "attr_dropout": info.get("attr_dropout"),
                        "attr_label_smoothing": info.get("attr_label_smoothing"),
                        "age_dir_weights": info.get("age_dir_weights"),
                        "channels": info["channels"],
                        "species_with_gender": info["species_with_gender"],
                        "species_with_age": info["species_with_age"],
                    })
            return target

        def build_optimizer(self, model, name="auto", lr=0.001, momentum=0.9, decay=1e-5, iterations=1e5):
            if options["optimizer"] == "AdamW" and options["protected_adamw"] and not options["free_bias"]:
                return pbiomon_attr_head.build_protected_adamw(
                    model, lr=lr, momentum=momentum, decay=decay, cls_bias_eps=options["cls_bias_eps"]
                )
            return super().build_optimizer(model, name=name, lr=lr, momentum=momentum, decay=decay, iterations=iterations)

        def get_validator(self):
            if split_validator_cls is not None:
                return split_validator_cls(
                    self.test_loader, save_dir=self.save_dir, args=copy_mod.copy(self.args), _callbacks=self.callbacks
                )
            return super().get_validator()

    trainer_type = PbiomonDetectionTrainer
    if args.resume:
        checkpoint, previous = continuation(run, experiment_digest, options["epochs"])
        model = YOLO(str(checkpoint), task="detect")
        if (
            model.ckpt.get("optimizer") is None
            or not model.ckpt.get("scaler")
            or model.ckpt["epoch"] + 1 != previous["completed_epochs"]
            or Path(model.ckpt["train_args"]["data"]).resolve() != effective_data.resolve()
            or model.names != names
        ):
            raise ValueError("Resume checkpoint does not contain the expected data and training state")
    else:
        model = YOLO(str(initial), task="detect")
        if args.strategy == "A" and not options["attr_head"]:
            old_names = model.names
            has_explicit_mapping = bool(registry) and any("source_legacy_id" in row for row in registry)
            if has_explicit_mapping:
                target_to_legacy = {}
                for row in registry:
                    src_id = row.get("source_legacy_id")
                    if src_id is None:
                        continue
                    src_id = int(src_id)
                    if src_id not in old_names:
                        raise ValueError(f"Strategy A source_legacy_id {src_id} absent from initial checkpoint")
                    expected_old_name = row.get("source_legacy_name")
                    if expected_old_name is not None and old_names[src_id] != expected_old_name:
                        raise ValueError(
                            f"Strategy A source_legacy_name mismatch for {src_id}: "
                            f"registry expects {expected_old_name!r}, checkpoint has {old_names[src_id]!r}"
                        )
                    target_to_legacy[int(row["id"])] = src_id
                needs_head_transfer = (
                    len(names) != len(old_names)
                    or target_to_legacy != {i: i for i in range(len(old_names))}
                )
            else:
                target_to_legacy = None
                if any(names.get(index) != name for index, name in old_names.items()):
                    raise ValueError("Strategy A requires all original class IDs and names")
                needs_head_transfer = len(names) > len(old_names)
            if needs_head_transfer:
                class ExpandedDetectionTrainer(trainer_type or DetectionTrainer):
                    def get_model(self, cfg=None, weights=None, verbose=True):
                        target = super().get_model(cfg=cfg, weights=weights, verbose=verbose)
                        levels = preserve_legacy_head(
                            target, weights, len(old_names), len(names),
                            seed=options["seed"], target_to_legacy=target_to_legacy,
                        )
                        if leader:
                            inherited = len(target_to_legacy) if target_to_legacy is not None else len(old_names)
                            write_json(run / "head-transfer.json", {
                                "legacy_classes": len(old_names), "total_classes": len(names),
                                "inherited_legacy_classes": inherited,
                                "added_classes": len(names) - inherited,
                                "mapping_mode": "source_legacy_id" if target_to_legacy is not None else "prefix_identity",
                                "verified_head_levels": levels,
                                "new_weight_std": 0.01,
                            })
                        return target

                trainer_type = ExpandedDetectionTrainer

    gc_frozen = False

    def check_loaded(trainer):
        nonlocal gc_frozen
        actual = {"train": len(trainer.train_loader.dataset), "val": len(trainer.test_loader.dataset)}
        expected = {"train": expected_train_count, "val": counts["val"] if "val" in counts else counts["test"]}
        if actual != expected:
            raise ValueError(f"Ultralytics loaded unexpected split sizes: {actual} (expected {expected})")
        dataset = trainer.train_loader.dataset
        if compact and (
            dataset.imgsz != options["imgsz"] or dataset.rect or dataset.tile or trainer.args.multi_scale
        ):
            raise ValueError(f"Prepared training media requires the fixed {options['imgsz']} detection loader")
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

    best_tracker_path = run / "weights" / "best_main_ge10.json"
    best_archive_path = run / "weights" / "best_archive.json"
    best_archive_sp_path = run / "weights" / "best_archive_species.json"

    def _save_best_ckpt(tracker_path, weights_path, epoch, metric_name, score, checkpoint_path, checkpoint_digest, extra):
        previous_best = json.loads(tracker_path.read_bytes()) if tracker_path.is_file() else None
        if previous_best is not None and float(previous_best["metric_value"]) >= float(score):
            return False
        weights_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = weights_path.with_name("." + weights_path.name + ".tmp")
        shutil.copyfile(checkpoint_path, temporary)
        with temporary.open("rb") as stream:
            os.fsync(stream.fileno())
        temporary.replace(weights_path)
        write_json(tracker_path, {
            "strategy": args.strategy,
            "epoch": epoch,
            "metric_name": metric_name,
            "metric_value": float(score),
            "checkpoint_sha256": checkpoint_digest,
            "experiment_sha256": experiment_digest,
            "dataset_receipt_sha256": spec["sha256"],
            **extra,
            "updated_at": dt.datetime.now().astimezone().isoformat(),
        })
        return True

    def maybe_update_best_main(epoch, bucket_metrics, cohort_metrics, checkpoint_path, checkpoint_digest):
        if not leader or not checkpoint_path.is_file():
            return
        arch = (cohort_metrics or {}).get("archive") or {}
        arch_exact = arch.get("exact_1283") or {}
        arch_buckets = arch_exact.get("buckets") or {}
        arch_sp = arch.get("species_431") or {}

        if options["select_on_archive"] and arch_buckets:
            primary = arch_buckets.get("main_ge10") or {}
            metric_name = "archive.main_ge10.mAP50-95"
            score = primary.get("mAP50-95")
            if score is None:
                metric_name = "archive.all.mAP50-95"
                score = arch_exact.get("mAP50-95")
        else:
            primary = (bucket_metrics or {}).get("main_ge10") or {}
            metric_name = "main_ge10.mAP50-95"
            score = primary.get("mAP50-95")
            if score is None:
                metric_name = "all.mAP50-95"
                score = ((bucket_metrics or {}).get("all") or {}).get("mAP50-95")

        if score is not None and math.isfinite(score):
            extra = {"bucket_metrics": arch_buckets or bucket_metrics, "archive_species": arch_sp}
            updated = _save_best_ckpt(
                best_tracker_path, run / "weights" / "best_main_ge10.pt",
                epoch, metric_name, score, checkpoint_path, checkpoint_digest, extra,
            )
            if updated and options["select_on_archive"] and arch_buckets:
                _save_best_ckpt(
                    best_archive_path, run / "weights" / "best_archive.pt",
                    epoch, metric_name, score, checkpoint_path, checkpoint_digest, extra,
                )

        sp_score = arch_sp.get("mAP50-95")
        if sp_score is not None and math.isfinite(sp_score):
            _save_best_ckpt(
                best_archive_sp_path, run / "weights" / "best_archive_species.pt",
                epoch, "archive.species_431.mAP50-95", sp_score, checkpoint_path, checkpoint_digest,
                {"archive_species": arch_sp, "archive_exact": {k: v for k, v in arch_exact.items() if k != "buckets"}},
            )

    def write_test_report(trainer, epoch, metrics, checkpoint_digest, checkpoint_path=None,
                          *, eval_images=None, eval_scope="full"):
        if not leader:
            return
        if metrics is None:
            raise ValueError(f"Missing held-out test metrics at epoch {epoch}")
        scores = {key: float(metrics[key]) for key in DETECTION_METRICS}
        if not all(map(math.isfinite, scores.values())):
            raise ValueError(f"Non-finite held-out test metrics at epoch {epoch}")
        validator = getattr(trainer, "validator", None)
        bucket_metrics = extract_validator_bucket_metrics(validator, train_class_counts)
        cohort_metrics = getattr(validator, "cohort_metrics", None) if validator is not None else None
        eval_model = getattr(getattr(trainer, "ema", None), "ema", None) or getattr(trainer, "model", None)
        bias_health = (
            compute_head_bias_health(
                eval_model, train_class_counts, added_class_ids=added_class_ids,
                species_class_counts=sp_train_counts,
            )
            if eval_model is not None and train_class_counts else None
        )
        reports = run / "epoch-test-metrics"
        reports.mkdir(exist_ok=True)
        result = {"strategy": args.strategy, "epoch": epoch, "split": "test",
                  "eval_scope": eval_scope,
                  "images": int(eval_images) if eval_images is not None else counts["test"],
                  "experiment_sha256": experiment_digest, "dataset_receipt_sha256": spec["sha256"],
                  "checkpoint_sha256": checkpoint_digest, "world_size": gpus,
                  "batch_per_gpu": trainer.test_loader.batch_size, "metrics": scores,
                  "bucket_metrics": bucket_metrics, "cohort_metrics": cohort_metrics,
                  "head_bias_health": bias_health,
                  "at": dt.datetime.now().astimezone().isoformat()}
        write_json(reports / f"epoch-{epoch:06d}.json", result)
        if checkpoint_path is not None:
            maybe_update_best_main(epoch, bucket_metrics, cohort_metrics, checkpoint_path, checkpoint_digest)
        print("Pbiomon test metrics " + json.dumps(result, ensure_ascii=False), flush=True)
        if cohort_metrics and cohort_metrics.get("archive"):
            arch = cohort_metrics["archive"]
            ae = arch.get("exact_1283") or {}
            asp = arch.get("species_431") or {}
            aat = arch.get("attributes_at_025") or {}
            fmt = lambda v: f"{v:.4f}" if isinstance(v, (int, float)) else "n/a"
            print(
                f"Pbiomon epoch {epoch:02d} ARCHIVE ({arch.get('images', 0)} imgs): "
                f"Exact1283 mAP50={fmt(ae.get('mAP50'))} mAP95={fmt(ae.get('mAP50-95'))} wAP50={fmt(ae.get('wAP50'))} | "
                f"Species431 sp_mAP50={fmt(asp.get('mAP50'))} sp_mAP95={fmt(asp.get('mAP50-95'))} sp_wAP50={fmt(asp.get('wAP50'))} | "
                f"GenderAcc={fmt(aat.get('gender_acc'))} AgeAcc={fmt(aat.get('age_acc'))}",
                flush=True,
            )
        if bucket_metrics:
            m10 = bucket_metrics.get("main_ge10") or {}
            fq = bucket_metrics.get("frequent") or {}
            cm = bucket_metrics.get("common") or {}
            r10 = bucket_metrics.get("rare_10_19") or {}
            t10 = bucket_metrics.get("tail_lt10") or {}
            wt = bucket_metrics.get("weighted") or {}
            fmt = lambda v: f"{v:.4f}" if isinstance(v, (int, float)) else "n/a"
            print(
                f"Pbiomon epoch {epoch:02d} buckets (mAP50-95): "
                f"main>=10={fmt(m10.get('mAP50-95'))} ({m10.get('classes', 0)}c) | "
                f"freq={fmt(fq.get('mAP50-95'))} common={fmt(cm.get('mAP50-95'))} "
                f"rare10-19={fmt(r10.get('mAP50-95'))} tail<10={fmt(t10.get('mAP50-95'))} | "
                f"wAP95={fmt(wt.get('mAP50-95'))}",
                flush=True,
            )
        if bias_health and bias_health.get("collapse_warning"):
            tail_b = bias_health["groups"].get("train_1_10", {})
            print(
                f"WARNING Pbiomon epoch {epoch:02d} long-tail head bias collapse detected: "
                f"train_1_10 mean={tail_b.get('mean')} min={tail_b.get('min')} "
                f"(threshold={bias_health['collapse_threshold']})",
                flush=True,
            )

    def evaluate_for_report(trainer, *, full_eval=True):
        # Keep intermediate test results out of checkpoint selection and early stopping.
        best_fitness = trainer.best_fitness
        orig_loader = getattr(trainer.validator, "dataloader", None)
        active_loader = orig_loader
        scope = "full"
        if not full_eval and hasattr(trainer, "get_archive_test_loader"):
            arch_loader = trainer.get_archive_test_loader()
            if arch_loader is not None:
                active_loader = arch_loader
                trainer.validator.dataloader = arch_loader
                scope = "archive_only"
        try:
            trainer._clear_memory(0.5)
            metrics, _ = trainer.validate()
            n_imgs = len(active_loader.dataset) if active_loader is not None else counts["test"]
            return metrics, n_imgs, scope
        finally:
            if orig_loader is not None:
                trainer.validator.dataloader = orig_loader
            trainer.best_fitness = best_fitness

    def report_completed_epoch(trainer):
        epoch = trainer.epoch + 1
        if epoch < options["epochs"]:
            full_eval = should_run_full_eval(epoch, options["epochs"], options["legacy_eval_interval"])
            metrics, eval_images, eval_scope = evaluate_for_report(trainer, full_eval=full_eval)
            if leader:
                ckpt_dir = run / "continuations" / f"epoch-{epoch:06d}"
                receipt = ckpt_dir / "receipt.json"
                write_test_report(
                    trainer, epoch, metrics,
                    json.loads(receipt.read_bytes())["checkpoint_sha256"],
                    checkpoint_path=ckpt_dir / "last.pt",
                    eval_images=eval_images, eval_scope=eval_scope,
                )
        elif leader:
            write_test_report(
                trainer, epoch, trainer.metrics, checksum(trainer.last),
                checkpoint_path=trainer.last, eval_images=counts["test"], eval_scope="full",
            )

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
            full_eval = should_run_full_eval(completed, options["epochs"], options["legacy_eval_interval"])
            metrics, eval_images, eval_scope = evaluate_for_report(trainer, full_eval=full_eval)
        finally:
            trainer.epoch = original_epoch if original_epoch is not None else completed - 1
            trainer.loss = original_loss
            trainer.loss_items = original_loss_items
        write_test_report(
            trainer, completed, metrics, previous["checkpoint_sha256"],
            checkpoint_path=checkpoint, eval_images=eval_images, eval_scope=eval_scope,
        )

    if options["protected_adamw"] and not options["free_bias"]:
        model.add_callback("on_train_batch_end", lambda trainer: pbiomon_attr_head.clamp_species_cls_bias(trainer.model))
    model.add_callback("on_train_start", check_loaded)
    model.add_callback("on_train_start", mark_resume)
    model.add_callback("on_model_save", save_continuation)
    if report_test_each_epoch:
        model.add_callback("on_train_start", report_resumed_checkpoint)
        model.add_callback("on_fit_epoch_end", report_completed_epoch)
    if external and leader:
        progress_path = Path(os.environ["PBIO_TRAIN_PROGRESS"])
        phase, batches, epoch_step, last_event = "initializing", 0, 0, 0.0
        epoch_start_mono, last_report_mono = 0.0, 0.0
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
            nonlocal batches, epoch_step, last_report_mono, latest_training_metrics
            batches += 1
            epoch_step += 1
            steps_per_epoch = len(trainer.train_loader)
            due = (epoch_step % TRAIN_REPORT_INTERVAL == 0) or (epoch_step == steps_per_epoch)
            if due:
                now_mono = time.monotonic()
                dt_window = max(now_mono - last_report_mono, 1e-6) if last_report_mono else max(now_mono - epoch_start_mono, 1e-6)
                last_report_mono = now_mono
                window_steps = TRAIN_REPORT_INTERVAL if epoch_step % TRAIN_REPORT_INTERVAL == 0 else (epoch_step % TRAIN_REPORT_INTERVAL)
                steps_per_sec = window_steps / dt_window
                imgs_per_sec = round(steps_per_sec * batch, 1)
                eta_sec = round(max(0, steps_per_epoch - epoch_step) / max(steps_per_sec, 1e-6), 1)
                opt = getattr(trainer, "optimizer", None)
                lrs = {f"pg{i}": round(float(g["lr"]), 7) for i, g in enumerate(opt.param_groups)} if opt else {}
                gpu_mem_gb = (
                    round(torch.cuda.memory_reserved(trainer.device) / 1e9, 2)
                    if torch.cuda.is_available() and getattr(trainer.device, "type", "") == "cuda"
                    else None
                )
                bias_snap = None
                if epoch_step % (TRAIN_REPORT_INTERVAL * 4) == 0 and train_class_counts:
                    health = compute_head_bias_health(
                        getattr(trainer, "model", None), train_class_counts, added_class_ids=added_class_ids,
                        species_class_counts=sp_train_counts,
                    )
                    if health:
                        bias_snap = {
                            "train_1_10": (health["groups"].get("train_1_10") or {}).get("mean"),
                            "added": (health["groups"].get("added_classes") or {}).get("mean"),
                            "gt10k": (health["groups"].get("train_gt10k") or {}).get("mean"),
                            "warning": health["collapse_warning"],
                        }
                latest_training_metrics = {
                    "strategy": args.strategy, "epoch": trainer.epoch + 1,
                    "epoch_step": epoch_step, "steps_per_epoch": steps_per_epoch,
                    "batch": batch, "losses": trainer.label_loss_items(trainer.tloss),
                    "lr": lrs, "imgs_per_sec": imgs_per_sec, "eta_epoch_sec": eta_sec,
                    "gpu_mem_gb": gpu_mem_gb, "head_bias_snapshot": bias_snap,
                    "at": dt.datetime.now().astimezone().isoformat(),
                }
                encoded = json.dumps(latest_training_metrics, ensure_ascii=False)
                with progress_path.with_name("training-metrics.jsonl").open("a", encoding="utf-8") as stream:
                    stream.write(encoded + "\n")
                print("Pbiomon training metrics " + encoded, flush=True)
            progress(trainer, force=due)

        def begin_epoch(trainer):
            nonlocal phase, epoch_step, epoch_start_mono, last_report_mono, latest_training_metrics
            phase = "training"
            epoch_step = 0
            epoch_start_mono = time.monotonic()
            last_report_mono = epoch_start_mono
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
        "data": str(effective_data), "epochs": options["epochs"], "batch": batch,
        "imgsz": options["imgsz"], "workers": options["workers"], "device": device, "amp": True,
        "optimizer": options["optimizer"], "lr0": options["lr0"], "lrf": options["lrf"],
        "momentum": options["momentum"], "weight_decay": options["weight_decay"],
        "warmup_epochs": options["warmup_epochs"], "warmup_bias_lr": options["warmup_bias_lr"],
        "cos_lr": options["cos_lr"], "close_mosaic": options["close_mosaic"],
        "mosaic": options["mosaic"], "mixup": options["mixup"], "erasing": options["erasing"],
        "copy_paste": options["copy_paste"], "degrees": options["degrees"],
        "translate": options["translate"], "scale": options["scale"], "fliplr": options["fliplr"],
        "hsv_h": options["hsv_h"], "hsv_s": options["hsv_s"], "hsv_v": options["hsv_v"],
        "nbs": options["nbs"],
        "seed": options["seed"], "deterministic": options["deterministic"],
        "patience": 0, "val": "val" in counts, "plots": False,
        "cache": False, "compile": False, "pretrained": True,
        "project": str(run.parent), "name": run.name, "exist_ok": True,
    }
    if purpose == "launch-check":
        common.update(close_mosaic=0, mosaic=0.0, verbose=False)
    try:
        if args.resume:
            resume_overrides = {"batch": batch, "workers": options["workers"]} if external else {}
            model.train(trainer=trainer_type, resume=str(checkpoint), data=str(effective_data), device=device,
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
    status_payload = {
        "status": "complete" if finished else "paused",
        "strategy": args.strategy, "purpose": purpose,
        "experiment_sha256": experiment_digest, "completed_epochs": model.trainer.epoch + 1,
        "last_sha256": checksum(model.trainer.last), "best_sha256": checksum(model.trainer.best),
        "optimizer": options["optimizer"], "lr0": options["lr0"],
        "warmup_bias_lr": options["warmup_bias_lr"], "cos_lr": options["cos_lr"],
        "close_mosaic": options["close_mosaic"],
        "updated_at": dt.datetime.now().astimezone().isoformat(),
    }
    if best_tracker_path.is_file():
        best_meta = json.loads(best_tracker_path.read_bytes())
        status_payload.update({
            "best_main_ge10_epoch": best_meta["epoch"],
            "best_main_ge10_metric": best_meta["metric_value"],
            "best_main_ge10_sha256": best_meta["checkpoint_sha256"],
        })
    write_json(run / "training-status.json", status_payload)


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
    effective_training = strategy_training_options(plan["training"], args.strategy)
    if args.pause_after is not None and (
        purpose != "launch-check" or args.resume or not 0 < args.pause_after < effective_training["epochs"]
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
            checkpoint, previous = continuation(run, digest, effective_training["epochs"])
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
