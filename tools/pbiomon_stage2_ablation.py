#!/usr/bin/env python3
"""Run the bounded image1 Stage-2 comparison. Never update deployment weights."""

import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

from pbiomon_serial_train import now, read_json, select_cards, start_tick
from pbiomon_train import check_file, checksum, write_json

TOOLS = Path(__file__).resolve().parent
SCORE = {"alpha": 1.0, "beta": 0.0, "species_prior_power": 0.5, "attribute_score_power": 0.65}
BASE = dict(species_cycles=False, source_age_sampling=False, gender_known_weight=0.35,
            age_known_weight=0.35, joint_weight=0.0, logit_adj_tau=0.5)
TRIALS = {"A": {"species_cycles": True}, "B": {"source_age_sampling": True},
          "C": {"gender_known_weight": 0.7}, "D": {"joint_weight": 0.2},
          "tau": {"logit_adj_tau": 0.25}}
PRIMARY = "exact50"
TARGET = .60
PROBE = dict(cap=512, seed=0, epochs=20, weights=[.25, .50])
# Fractions, not percentage points. These are screening tolerances, not confidence bounds.
MIN_GAIN = 0.001
LIMITS = {
    "exact95": .002, "weighted50": .002, "species50": .002, "box_recall": .002,
    "empty_no_animal": .002, "human_no_animal": .002, "person_recall": .002,
    "archive_photo": .01, "archive_video": .01, "gender_0": .01, "gender_1": .01,
    "gender_2": .01, "age_0": .01, "age_1": .01, "age_2": .01, "age_3": .01,
}


def summary(report):
    """Compare epoch-18 EMA predictions at one fixed operating point."""
    raw = report["archive_animal_alpha100_ungated"]
    gated = report["archive_animal_alpha100_conf020_bg070_per050"]
    if (report["stage2_epoch"] != 18 or report["scoring"] != SCORE or not report["reuse_props"]
            or (raw["images"], raw["total_proposals"], raw["routed_to_stage2"],
                raw["exact_1283"]["targets"], raw["exact_1283"]["classes"]) != (20245, 42116, 42116, 22342, 395)):
        raise ValueError("Expected the frozen v2 proposal set and epoch-18 scoring configuration")
    op, = [x for x in report["operating_points"] if x["params"] == dict(
        conf_s1=.2, person_direct_conf=.45, theta_bg=.7, theta_person=.5, protect_person=True)]
    emp, hum = op["empty_domain"], op["human_domain"]
    if (emp["images"], hum["all_images"]) != (8269, 7917):
        raise ValueError("Unexpected empty/human regression cohort")
    slices = gated["animal_boxes"]["recall_at_iou50"]
    for keys in (("archive_video", "archive_photo"), ("gender_0", "gender_1", "gender_2"),
                 ("age_0", "age_1", "age_2", "age_3")):
        if sum(slices[k]["targets"] for k in keys) != 22342:
            raise ValueError("Incomplete recall denominators")
    exact = raw["exact_1283"]
    rows = raw["exact_per_class"]
    if (len(rows) != 395 or len({r["id"] for r in rows}) != 395 or sum(r["targets"] for r in rows) != 22342
            or any(not 0 <= r["ap50"] <= 1 or r["targets"] <= 0 for r in rows)):
        raise ValueError("Incomplete Archive class breakdown")
    exact50 = math.fsum(r["ap50"] for r in rows) / len(rows)
    if not math.isclose(exact50, exact["mAP50"], abs_tol=5.01e-7):
        raise ValueError("Per-class AP and reported macro AP disagree")
    values = dict(exact95=exact["mAP50-95"], exact50=exact50, weighted50=exact["wAP50"],
                  species50=raw["species_431"]["mAP50"],
                  box_recall=op["animal_domain_gating"]["joint_box_recall_at_iou50"],
                  empty_no_animal=1 - emp["joint_fp_animal_imgs"] / emp["images"],
                  human_no_animal=1 - hum["joint_animal_imgs"] / hum["all_images"],
                  person_recall=hum["joint_person_img_recall"])
    values.update({k: slices[k]["recall"] for k in LIMITS if k not in values})
    if any(not math.isfinite(v) or not 0 <= v <= 1 for v in values.values()):
        raise ValueError("Invalid regression metrics")
    return values


def decide(candidate, references):
    """Require a meaningful gain with no accumulated regressions against earlier controls."""
    deltas, failed = {}, []
    for label, ref in references.items():
        delta = {k: round(candidate[k] - ref[k], 8) for k in (PRIMARY, *LIMITS)}
        deltas[label] = delta
        if not math.isfinite(delta[PRIMARY]) or delta[PRIMARY] < MIN_GAIN:
            failed.append(f"{label}/{PRIMARY}")
        failed.extend(f"{label}/{k}" for k, tol in LIMITS.items() if not math.isfinite(delta[k]) or delta[k] < -tol)
    return {"accepted": bool(deltas) and not failed, "failed": failed, "deltas": deltas}


def run_series(experiment):
    """Select settings, never weights. Rejections do not propagate into the next trial."""
    baseline = experiment("v2", BASE, None)
    anchor = "v2"
    scores = {anchor: baseline}
    config = BASE.copy()
    history = []
    best = dict(name=anchor, exact50=baseline[PRIMARY])

    def snapshot():
        return dict(baseline=baseline, history=list(history), next_base=anchor, settings=config,
                    best=best, target=TARGET, target_met=best[PRIMARY] >= TARGET)

    if baseline[PRIMARY] >= TARGET:
        yield snapshot()
        return
    for name, change in TRIALS.items():
        if name == "B":
            # The historical runs seeded the sampler only. Match random heads for B onward.
            scores["control"] = experiment("control", config, anchor)
            history.append(dict(name="control", parent=anchor, config=config, scores=scores["control"]))
            anchor = "control"
            if scores[anchor][PRIMARY] > best[PRIMARY]:
                best = dict(name=anchor, exact50=scores[anchor][PRIMARY])
            if best[PRIMARY] >= TARGET:
                yield snapshot()
                return
        trial = {**config, **change}
        tested = experiment(name, trial, anchor)
        outcome = decide(tested, scores)
        history.append(dict(name=name, parent=anchor, config=trial, scores=tested, **outcome))
        if outcome["accepted"]:
            anchor, config = name, trial
            scores[name] = tested
        if tested[PRIMARY] > best[PRIMARY]:
            best = dict(name=name, exact50=tested[PRIMARY])
        yield snapshot()
        if best[PRIMARY] >= TARGET:
            return


def progress(folder):
    """Read only completed metric records while a trainer may be appending the next one."""
    result = {}
    log = folder / "train.log"
    if log.is_file():
        with log.open("rb") as stream:
            stream.seek(max(0, log.stat().st_size - 65536))
            batches = re.findall(rb"\[S2 Ep(\d+)/(\d+)\] step (\d+)/(\d+)", stream.read())
        if batches:
            result.update(zip(("epoch", "epochs", "step", "steps"), map(int, batches[-1])))
        result["log_age_s"] = max(0, int(time.time() - log.stat().st_mtime))
    metrics = folder / "metrics.jsonl"
    if metrics.is_file():
        scores = []
        for line in metrics.read_bytes().splitlines(keepends=True):
            if not line.endswith(b"\n"):
                continue
            row = json.loads(line)
            if row.get("deployment_scoring") == SCORE:
                scores.append(dict(epoch=row["epoch"], exact50=row["deployment"]["exact_1283"]["mAP50"]))
        if scores:
            result.update(latest=scores[-1], peak=max(scores, key=lambda x: x[PRIMARY]))
    return result


def with_probe(step, assessment):
    """Keep a frozen-head result separate from the settings inherited by full training."""
    best = step["best"]
    for weight, result in assessment.items():
        value = result["scores"][PRIMARY]
        if value > best[PRIMARY]:
            best = dict(name=f"probe-{weight}", exact50=value)
    return dict(step, probe=assessment, best=best, target_met=best[PRIMARY] >= TARGET)


def training_args(config):
    args = ["--backbone", "dinov2-reg-base", "--person-ratio", "0.06", "--bg-ratio", "0.10",
            "--imgsz", "224", "--context-margin", "0.12", "--epochs", "18", "--freeze-epochs", "2",
            "--samples-per-epoch", "200000", "--sqrt-power", "0.5", "--batch-per-gpu", "64",
            "--workers", "4", "--head-lr", "0.0004", "--backbone-lr", "0.00003", "--freeze-head-lr", "0.001",
            "--eval-interval", "2", "--seed", "0", "--score-deployment"]
    for key, value in config.items():
        flag = "--" + key.replace("_", "-")
        if isinstance(value, bool):
            if value:
                args.append(flag)
        else:
            args.extend((flag, str(value)))
    return args


def verify_run(path, config, historical):
    import torch

    metrics = [json.loads(line) for line in (path / "metrics.jsonl").read_text().splitlines()]
    if [m["epoch"] for m in metrics] != list(range(2, 19, 2)):
        raise ValueError(f"Incomplete comparison run: {path}")
    if config["species_cycles"] and metrics[-1]["cumulative_unique_boxes"] != 770764:
        raise ValueError("Animal box coverage differs from the validated cycle schedule")
    if path.name != "stage2_dinov2_433_v2" and metrics[-1]["deployment_scoring"] != SCORE:
        raise ValueError("Different deployment scoring in training log")
    ckpt = torch.load(path / "last_stage2.pt", map_location="meta", weights_only=False)
    cfg = ckpt["config"]
    expected = dict(backbone="dinov2-reg-base", epochs=18, freeze_epochs=2, imgsz=224, context_margin=.12,
                    samples_per_epoch=200000, bg_ratio=.1, person_ratio=.06, sqrt_power=.5, num_extra_classes=2)
    if not historical:
        expected.update(sampling_seed=0, model_seed=0)
    if (ckpt["epoch"] != 18 or not ckpt.get("ema_state_dict")
            or any(cfg[k] != v for k, v in expected.items())
            or any(cfg.get(k, BASE[k] if historical else None) != v for k, v in config.items())):
        raise ValueError(f"Unexpected comparison checkpoint: {path}")


class Comparison:
    def __init__(self, args):
        self.args = args
        self.work = args.work
        runs = args.root / "runs"
        self.old = {"v2": runs / "stage2_dinov2_433_v2", "A": runs / "stage2_dinov2_433_v21a_cycles"}
        self.index = self.old["A"] / "train_boxes_index.jsonl.gz"
        self.props = args.root / "proposals"
        self.archive = self.props / "archive_20245_s1v2_conf001.jsonl.gz"
        self.neg = self.props / "stage2_hard_bg.jsonl.gz"
        self.people = self.props / "stage2_person_crops.jsonl.gz"
        self.weights = runs / "stage1_yolo11l_800/weights/best.pt"
        self.common = ["--frozen", str(args.frozen), "--archive-proposals", str(self.archive),
                       "--cache-dir", str(args.cache_dir)]
        self.current = None
        self.probe_dir = self.work / "probe"
        self.probe_args = [TOOLS / "pbiomon_stage2_probe.py", "--work", self.probe_dir,
                           "--frozen", args.frozen, "--seed", PROBE["seed"]]

    def inputs(self):
        recorded = {}
        for line in (self.old["A"] / "inputs.sha256").read_text().splitlines():
            sha, filename = line.split(maxsplit=1)
            recorded[Path(filename)] = sha
        receipt = self.args.frozen / "receipt.json"
        for p in (receipt, self.index, self.archive, self.neg, self.people):
            check_file(p, recorded[p])
        check_file(self.old["v2"] / self.index.name, recorded[self.index])
        files = read_json(receipt)["files"]
        for name in ("classes.json", "class-counts.json", "manifest.jsonl.gz", "train.txt", "test-archive.txt"):
            check_file(self.args.frozen / name, files[name])
        extra = [self.weights, self.props / "val_empty_s1v2.jsonl.gz", self.props / "val_human_all_s1v2.jsonl.gz"]
        extra.extend(self.args.root / "data/stage1_dataset" / f for f in
                     ("val_empty.txt", "val_human_all.txt", "val_human_labeled.txt"))
        return {**{str(p): sha for p, sha in recorded.items()}, **{str(p): checksum(p) for p in extra}}

    def status(self, state, **info):
        entry = dict(at=now(), status=state, trial=self.current, **info)
        write_json(self.work / "status.json", entry)
        print(json.dumps(entry, ensure_ascii=False), flush=True)

    def wait_for_a(self):
        self.current = "A"
        pid = int((self.old["A"] / "launcher.pid").read_text())
        tick = start_tick(pid)
        try:
            command = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
        except FileNotFoundError:
            command = []
        if tick is not None and str(self.old["A"]).encode() in command:
            while start_tick(pid) == tick:
                self.status("waiting_for_A", launcher_pid=pid, progress=progress(self.old["A"]))
                self.pause()
        verify_run(self.old["A"], {**BASE, **TRIALS["A"]}, True)

    def pause(self):
        if (self.work / "STOP").exists():
            raise InterruptedError("STOP file found")
        time.sleep(60)

    def launch(self, args, log, count):
        self.status("waiting_for_free_cards", count=count)
        while True:
            if (self.work / "STOP").exists():
                raise InterruptedError("STOP file found")
            cards = select_cards(self.args.exclusions) if count else []
            if len(cards) >= count:
                break
            self.pause()
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=",".join(cards[:count]), HF_HUB_OFFLINE="1",
                   TORCH_NCCL_ASYNC_ERROR_HANDLING="1", PYTHONUNBUFFERED="1")
        cmd = [sys.executable, *map(str, args)]
        write_json(log.with_suffix(".command.json"), {"argv": cmd, "devices": cards[:count]})
        self.status(log.stem, log=str(log))
        with log.open("x") as stream:
            with subprocess.Popen(cmd, env=env, stdout=stream, stderr=subprocess.STDOUT,
                                  stdin=subprocess.DEVNULL, pass_fds=(self.lock_fd,)) as child:
                while True:
                    try:
                        rc = child.wait(timeout=60)
                        break
                    except subprocess.TimeoutExpired:
                        update = progress(log.parent) if log.stem == "train" else {}
                        self.status(log.stem, log=str(log), pid=child.pid, progress=update)
                if rc:
                    raise subprocess.CalledProcessError(rc, cmd)

    def prepare_probe(self):
        self.current = "probe"
        folder = self.probe_dir
        if (folder / "sample.json").exists():
            return
        folder.mkdir()
        self.launch([*self.probe_args, "prepare", "--index", self.index, "--cap", PROBE["cap"]],
                    folder / "prepare.log", 0)

    def evaluate_probe(self, parent):
        self.current = "probe"
        folder = self.probe_dir
        checkpoint = self.old[parent] / "last_stage2.pt"
        saved = folder / "assessment.json"
        if not saved.exists():
            if self.inputs() != self.pinned:
                raise ValueError("Probe inputs changed after planning")
            if checksum(checkpoint) != read_json(self.work / parent / "result.json")["sha256"]:
                raise ValueError("Probe checkpoint no longer matches the baseline")
            write_json(folder / "trial.json", dict(parent=parent, checkpoint=str(checkpoint), **PROBE))
            self.launch(["-m", "torch.distributed.run", "--standalone", "--nproc_per_node=8",
                         *self.probe_args, "extract", "--cache-dir", self.args.cache_dir,
                         "--checkpoint", checkpoint], folder / "extract.log", 8)
            self.launch([*self.probe_args, "fit", "--epochs", PROBE["epochs"], "--checkpoint", checkpoint],
                        folder / "fit.log", 1)
            self.launch([TOOLS / "pbiomon_stage2_probe_eval.py", "--work", folder, "--frozen", self.args.frozen,
                         "--archive-proposals", self.archive, "--reference", self.work / parent,
                         "--weights", *PROBE["weights"]], folder / "assess.log", 0)
        assessment = read_json(saved)
        if (read_json(folder / "trial.json")["parent"] != parent
                or assessment["0.0"]["scores"] != read_json(self.work / parent / "result.json")["scores"]):
            raise ValueError("Probe reference mismatch")
        return assessment

    def experiment(self, name, config, parent):
        self.current = name
        folder = self.work / name
        spec = dict(name=name, config=config, parent=parent)
        result = folder / "result.json"
        if result.exists():
            previous = read_json(result)
            if previous["trial"] != spec:
                raise ValueError(f"Cannot reuse a different trial in {folder}")
            return previous["scores"]
        folder.mkdir()
        write_json(folder / "trial.json", spec)
        if self.inputs() != self.pinned:
            raise ValueError("Regression inputs changed during the comparison")
        model_dir = self.old.get(name, folder)
        if name not in self.old:
            shutil.copyfile(self.index, folder / self.index.name)
            self.launch(["-m", "torch.distributed.run", "--standalone", "--nproc_per_node=8",
                         TOOLS / "pbiomon_train_stage2.py", *self.common, "--out", folder,
                         "--hard-negatives", self.neg, "--person-crops", self.people,
                         *training_args(config)], folder / "train.log", 8)
        verify_run(model_dir, config, name in self.old)
        checkpoint = model_dir / "last_stage2.pt"
        report = folder / "joint.json"
        self.launch([TOOLS / "pbiomon_cascade_v2_joint_eval.py", *self.common, "--stage2-ckpt", checkpoint,
                     "--stage1-weights", self.weights, "--stage1-dataset-dir", self.args.root / "data/stage1_dataset",
                     "--save-props-dir", self.props, "--reuse-props", "--protect-person", "--by-origin",
                     "--alpha", "1", "--species-prior-power", "0.5", "--attribute-score-power", "0.65",
                     "--archive-cache", folder / "archive.npz", "--out", report], folder / "evaluate.log", 1)
        scores = summary(read_json(report))
        write_json(result, {"trial": spec, "scores": scores, "checkpoint": str(checkpoint),
                            "sha256": checksum(checkpoint), "at": now()})
        return scores

    def run(self):
        self.work.mkdir(parents=True, exist_ok=True)
        with (self.work / "controller.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.lock_fd = lock.fileno()
            try:
                self.status("checking_inputs")
                self.pinned = self.inputs()
                spec = dict(inputs=self.pinned, trials=TRIALS, primary=PRIMARY, target=TARGET,
                            probe=PROBE if self.args.probe else None,
                            min_gain=MIN_GAIN, limits=LIMITS,
                            commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=TOOLS, text=True).strip())
                if (self.work / "plan.json").exists() and read_json(self.work / "plan.json") != spec:
                    raise ValueError("Different plan or source revision")
                write_json(self.work / "plan.json", spec)
                if self.args.probe:
                    self.prepare_probe()
                self.wait_for_a()
                assessment = None
                for step in run_series(self.experiment):
                    if self.args.probe and not assessment and not step["target_met"]:
                        write_json(self.work / "comparison.json", step)
                        assessment = self.evaluate_probe(step["next_base"])
                    if assessment:
                        step = with_probe(step, assessment)
                    write_json(self.work / "comparison.json", step)
                    self.status("compared", best=step["best"], next_base=step["next_base"])
                    if step["target_met"]:
                        break
                self.status("target_met" if step["target_met"] else "series_finished_below_target",
                            settings=step["settings"], best=step["best"], target=TARGET)
            except Exception as exc:
                self.status("stopped", reason=str(exc))
                raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "frozen", "work", "cache-dir", "exclusions"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--probe", action="store_true",
                        help="Test a frozen-backbone exact classifier after the v2/A comparison")
    args = parser.parse_args()
    os.umask(0o077)
    runner = Comparison(args)
    if args.check_only:
        print(json.dumps(runner.inputs()))
        verify_run(runner.old["v2"], BASE, True)
        print("Free T4s:", len(select_cards(args.exclusions)))
    else:
        runner.run()


if __name__ == "__main__":
    main()
