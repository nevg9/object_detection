#!/usr/bin/env python3
"""Live tail-like training & epoch evaluation observer for Pbiomon serial training."""

from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path
import time


STRATEGIES = ("A", "B", "C")


def read_json(path: Path):
    try:
        return json.loads(path.read_bytes())
    except (FileNotFoundError, ValueError, OSError):
        return None


def clock(stamp: str | None) -> str:
    if not stamp:
        return dt.datetime.now().astimezone().strftime("%H:%M:%S")
    try:
        return dt.datetime.fromisoformat(stamp).strftime("%H:%M:%S")
    except ValueError:
        return str(stamp)


def fmt_eta(seconds) -> str:
    if not isinstance(seconds, (int, float)) or seconds < 0:
        return "--"
    sec = int(round(seconds))
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    return f"{h}h{m:02d}m" if h else f"{m:02d}m{s:02d}s"


def fmt_num(val, digits: int = 4) -> str:
    return f"{val:.{digits}f}" if isinstance(val, (int, float)) else "n/a"


def resolve_experiment_digest(work: Path, explicit: str | None) -> str | None:
    if explicit:
        return explicit
    active = read_json(work / "active-attempt.json") or {}
    if active.get("experiment_sha256"):
        return active["experiment_sha256"]
    exps = sorted((work / "experiments").glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    return exps[0].stem if exps else None


OLD_A_ARCHIVE_BASE = {
    "mAP50": 0.3999,
    "wAP50": 0.5703,
    "sp_mAP50": 0.4982,
    "sp_wAP50": 0.7064,
}


def fmt_delta(val, ref) -> str:
    if not isinstance(val, (int, float)):
        return ""
    return f"({val - ref:+.4f})"


def format_training_step(m: dict) -> str:
    step = m["epoch_step"]
    total = m["steps_per_epoch"]
    pct = 100.0 * step / max(total, 1)
    losses = "  ".join(
        f"{k.removeprefix('train/')}={v:.4f}"
        for k, v in (m.get("losses") or {}).items()
    )
    parts = [
        f"[{clock(m.get('at'))}]",
        f"[TRAIN {m['strategy']} Ep{m['epoch']:02d}]",
        f"step {step}/{total} ({pct:4.1f}%)",
        losses,
    ]
    lrs = m.get("lr") or {}
    if lrs:
        lr_w = lrs.get("pg0")
        lr_b = lrs.get("pg3") if "pg3" in lrs else lrs.get("pg2")
        if lr_w is not None and lr_b is not None:
            parts.append(f"lr={lr_w:.5f}/cls_b={lr_b:.5f}")
    if m.get("imgs_per_sec") is not None:
        parts.append(f"speed={m['imgs_per_sec']:.0f}img/s")
    if m.get("eta_epoch_sec") is not None:
        parts.append(f"ETA={fmt_eta(m['eta_epoch_sec'])}")
    if m.get("gpu_mem_gb") is not None:
        parts.append(f"VRAM={m['gpu_mem_gb']:.1f}G")
    snap = m.get("head_bias_snapshot")
    if snap and snap.get("train_1_10") is not None:
        flag = "WARN!" if snap.get("warning") else "ok"
        gt10k = snap.get("gt10k")
        gt10k_s = f"/gt10k={gt10k:.2f}" if isinstance(gt10k, (int, float)) else ""
        parts.append(f"bias(1-10)={snap['train_1_10']:.2f}{gt10k_s}[{flag}]")
    return " | ".join(parts)


def format_epoch_eval(rep: dict, best_meta: dict | None = None) -> list[str]:
    v = rep["metrics"]
    b = rep.get("bucket_metrics") or {}
    cohorts = rep.get("cohort_metrics") or {}
    arch = cohorts.get("archive") or {}
    leg = cohorts.get("legacy") or {}
    m10 = b.get("main_ge10") or {}
    fq = b.get("frequent") or {}
    cm = b.get("common") or {}
    r10 = b.get("rare_10_19") or {}
    t10 = b.get("tail_lt10") or {}
    wt = b.get("weighted") or {}
    is_best = bool(
        best_meta
        and best_meta.get("epoch") == rep["epoch"]
        and best_meta.get("checkpoint_sha256") == rep.get("checkpoint_sha256")
    )
    has_archive = bool(arch and arch.get("exact_1283"))
    star = ("  ★ NEW BEST (best_archive.pt)" if has_archive else "  ★ NEW BEST (best_main_ge10.pt)") if is_best else ""
    lines = ["=" * 114]
    if has_archive:
        ae = arch["exact_1283"]
        asp = arch.get("species_431") or {}
        aat = arch.get("attributes_at_025") or {}
        ab = ae.get("buckets") or {}
        am10 = ab.get("main_ge10") or {}
        afq = ab.get("frequent") or {}
        acm = ab.get("common") or {}
        ar10 = ab.get("rare_10_19") or {}
        at10 = ab.get("tail_lt10") or {}
        lines.append(
            f"[{clock(rep.get('at'))}] [VAL {rep['strategy']} Ep{rep['epoch']:02d}] "
            f"Archive({arch.get('images', 0):,}无泄露) | "
            f"Exact1283: mAP50={fmt_num(ae.get('mAP50'))}{fmt_delta(ae.get('mAP50'), OLD_A_ARCHIVE_BASE['mAP50'])} "
            f"mAP95={fmt_num(ae.get('mAP50-95'))} "
            f"wAP50={fmt_num(ae.get('wAP50'))}{fmt_delta(ae.get('wAP50'), OLD_A_ARCHIVE_BASE['wAP50'])}{star}"
        )
        if asp:
            lines.append(
                f"  Archive Species431: sp_mAP50={fmt_num(asp.get('mAP50'))}{fmt_delta(asp.get('mAP50'), OLD_A_ARCHIVE_BASE['sp_mAP50'])} "
                f"sp_mAP95={fmt_num(asp.get('mAP50-95'))} "
                f"sp_wAP50={fmt_num(asp.get('wAP50'))}{fmt_delta(asp.get('wAP50'), OLD_A_ARCHIVE_BASE['sp_wAP50'])} | "
                f"Attr@0.25: GenderAcc={fmt_num(aat.get('gender_acc'))}({aat.get('gender_labeled', 0)}) "
                f"AgeAcc={fmt_num(aat.get('age_acc'))}({aat.get('age_labeled', 0)})"
            )
        lines.append(
            f"  Archive Buckets(mAP95/R): "
            f"main>=10({am10.get('classes', 0)}c)={fmt_num(am10.get('mAP50-95'))}/{fmt_num(am10.get('recall'))} | "
            f"freq={fmt_num(afq.get('mAP50-95'))} common={fmt_num(acm.get('mAP50-95'))} "
            f"rare={fmt_num(ar10.get('mAP50-95'))} tail={fmt_num(at10.get('mAP50-95'))}"
        )
        if leg and leg.get("exact_1283"):
            le = leg["exact_1283"]
            lsp = leg.get("species_431") or {}
            lines.append(
                f"  Legacy({leg.get('images', 0):,}参考) | "
                f"Exact: mAP50={fmt_num(le.get('mAP50'))} wAP50={fmt_num(le.get('wAP50'))} | "
                f"Species431: sp_mAP50={fmt_num(lsp.get('mAP50'))} sp_wAP50={fmt_num(lsp.get('wAP50'))} | "
                f"All({rep['images']:,}): mAP50={v['metrics/mAP50(B)']:.4f}"
            )
    else:
        lines.append(
            f"[{clock(rep.get('at'))}] [VAL {rep['strategy']} Ep{rep['epoch']:02d}] "
            f"{rep['images']:,} imgs | "
            f"All: P={v['metrics/precision(B)']:.4f} R={v['metrics/recall(B)']:.4f} "
            f"mAP50={v['metrics/mAP50(B)']:.4f} mAP50-95={v['metrics/mAP50-95(B)']:.4f} | "
            f"wAP50={fmt_num(wt.get('mAP50'))} wAP95={fmt_num(wt.get('mAP50-95'))}{star}"
        )
        if b:
            lines.append(
                f"  Buckets (mAP50-95 / R): "
                f"main>=10({m10.get('classes', 0)}c)={fmt_num(m10.get('mAP50-95'))}/{fmt_num(m10.get('recall'))} | "
                f"freq(>1k)={fmt_num(fq.get('mAP50-95'))}/{fmt_num(fq.get('recall'))} | "
                f"common(20-1k)={fmt_num(cm.get('mAP50-95'))}/{fmt_num(cm.get('recall'))} | "
                f"rare(10-19)={fmt_num(r10.get('mAP50-95'))}/{fmt_num(r10.get('recall'))} | "
                f"tail(<10)={fmt_num(t10.get('mAP50-95'))}/{fmt_num(t10.get('recall'))}"
            )
    bh = rep.get("head_bias_health") or {}
    bg = bh.get("groups") or {}
    if bg:
        warn = "⚠️ COLLAPSE_WARNING" if bh.get("collapse_warning") else "OK"
        nc_lbl = f"({bh.get('num_classes')}c)" if bh.get("num_classes") else ""
        lines.append(
            f"  Head Bias{nc_lbl} [{warn}]: "
            f"1-10={fmt_num((bg.get('train_1_10') or {}).get('mean'), 2)} | "
            f"11-50={fmt_num((bg.get('train_11_50') or {}).get('mean'), 2)} | "
            f"51-200={fmt_num((bg.get('train_51_200') or {}).get('mean'), 2)} | "
            f">10k={fmt_num((bg.get('train_gt10k') or {}).get('mean'), 2)}"
        )
    lines.append("=" * 114)
    return lines


def read_new_metrics(path: Path, offset: int) -> tuple[list[dict], int]:
    try:
        with path.open("rb") as f:
            size = f.seek(0, 2)
            start = min(offset, size)
            f.seek(start)
            chunk = f.read()
    except FileNotFoundError:
        return [], offset
    if not chunk:
        return [], offset
    parts = chunk.split(b"\n")
    consumed = len(chunk) - len(parts[-1])
    rows = []
    for raw in parts[:-1]:
        try:
            rows.append(json.loads(raw))
        except ValueError:
            continue
    return rows, start + consumed


def watch(work: Path, digest: str | None, step_interval: int, min_sec: int, follow: bool, log_file: Path | None):
    def emit_lines(lines: list[str]):
        text = "\n".join(lines) + "\n"
        print(text, end="", flush=True)
        if log_file is not None:
            log_file.parent.mkdir(parents=True, exist_ok=True)
            with log_file.open("a", encoding="utf-8") as out:
                out.write(text)

    seen_evals: set[tuple[str, int]] = set()
    offsets: dict[str, int] = {}
    last_print_mono: dict[str, float] = {}
    last_phase_line: str | None = None

    while True:
        exp = resolve_experiment_digest(work, digest)
        if exp:
            # 1. Emit any completed epoch evaluation reports in order.
            for grp in STRATEGIES:
                run_dir = work / "runs" / exp[:16] / grp
                best_meta = read_json(run_dir / "weights" / "best_main_ge10.json")
                for ep_file in sorted((run_dir / "epoch-test-metrics").glob("epoch-*.json")):
                    rep = read_json(ep_file)
                    if not rep:
                        continue
                    key = (grp, int(rep["epoch"]))
                    if key not in seen_evals:
                        seen_evals.add(key)
                        emit_lines(format_epoch_eval(rep, best_meta))

            # 2. Emit training step metrics from active attempt (~every step_interval steps or min_sec seconds).
            active = read_json(work / "active-attempt.json") or {}
            if active.get("experiment_sha256") == exp and active.get("id"):
                aid = active["id"]
                attempt_dir = work / "attempts" / aid
                rows, new_off = read_new_metrics(attempt_dir / "training-metrics.jsonl", offsets.get(aid, 0))
                offsets[aid] = new_off
                now_mono = time.monotonic()
                for row in rows:
                    due_step = (row["epoch_step"] % step_interval == 0) or (row["epoch_step"] == row["steps_per_epoch"])
                    due_time = (now_mono - last_print_mono.get(aid, 0.0)) >= min_sec
                    if due_step or due_time:
                        emit_lines([format_training_step(row)])
                        last_print_mono[aid] = now_mono
                prog = read_json(attempt_dir / "progress.json") or {}
                phase = prog.get("phase")
                if phase in ("initializing", "evaluating"):
                    pline = f"[{clock(prog.get('at'))}] [{active['strategy']} Ep{prog.get('epoch') or '-'}] phase={phase} (batches={prog.get('batches', 0)}, global_batch={active.get('batch')})"
                    if pline != last_phase_line and (now_mono - last_print_mono.get(aid, 0.0)) >= min_sec:
                        emit_lines([pline])
                        last_phase_line = pline
                        last_print_mono[aid] = now_mono
            else:
                st = read_json(work / "status.json") or {}
                if st.get("status") in ("complete", "blocked", "waiting_for_training_cards"):
                    detail = f" detail={st['detail']}" if st.get("detail") else ""
                    pline = f"[{clock(st.get('at'))}] Coordinator status={st['status']}{detail}"
                    if pline != last_phase_line:
                        emit_lines([pline])
                        last_phase_line = pline
        else:
            st = read_json(work / "status.json") or {}
            pline = f"[{clock(st.get('at'))}] Coordinator status={st.get('status', 'waiting')}"
            if pline != last_phase_line:
                emit_lines([pline])
                last_phase_line = pline

        if not follow:
            break
        time.sleep(5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True, help="serial-training directory")
    parser.add_argument("--experiment", help="Optional 64-char experiment SHA256 (auto-detected if omitted)")
    parser.add_argument("--step-interval", type=int, default=200,
                        help="Print training losses every N steps (default 200 ~= 2 min on 16xT4)")
    parser.add_argument("--min-seconds", type=int, default=120,
                        help="Also emit an update at least every N seconds when new steps arrive (default 120)")
    parser.add_argument("--log-file", type=Path, help="Optional append-only text log file for plain `tail -f`")
    parser.add_argument("--follow", action="store_true", help="Continuously stream updates (like tail -f)")
    args = parser.parse_args()
    try:
        watch(args.work.resolve(), args.experiment, max(50, args.step_interval),
              max(30, args.min_seconds), args.follow, args.log_file)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
