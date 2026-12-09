from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .evaluate import number
from .prepare import EVENTS, read_csv, write_csv

DYNAMIC_EVENTS = ("p2", "p3", "p4", "p5", "p7")
PROTOCOLS = (
    ("fixed_1", 1),
    ("fixed_2", 2),
    ("golfdb_six_official_tolerance", "official"),
)
PAIRINGS = (
    ("rtmw", "golfpose"),
    ("rtmw", "blazepose"),
    ("rtmw", "yolo"),
    ("golfpose", "blazepose"),
)


def _hit(row: dict, threshold: int | str) -> bool:
    err = row["error_frames"]
    if err is None:
        return False
    limit = row["official_tolerance"] if threshold == "official" else int(threshold)
    return err <= limit


def _paired_ci_for(rows: list[dict], workflow: str, baseline: str, threshold: int | str, iterations: int = 2000) -> dict:
    def values(method: str) -> dict[tuple[str, str], float]:
        by: dict[tuple[str, str], list[int]] = defaultdict(list)
        for r in rows:
            if r["workflow_id"] == method:
                by[(r["source_group"], r["swing_id"])].append(int(_hit(r, threshold)))
        return {k: float(np.mean(v)) for k, v in by.items()}

    cur = values(workflow)
    base = values(baseline)
    if cur.keys() != base.keys():
        raise ValueError(f"Paired methods {workflow} vs {baseline} have different swing sets")
    groups: dict[str, list[float]] = defaultdict(list)
    for key in base:
        groups[key[0]].append(cur[key] - base[key])
    point = float(np.mean([v for g in groups.values() for v in g])) if groups else None
    wf_mean = float(np.mean(list(cur.values()))) if cur else None
    base_mean = float(np.mean(list(base.values()))) if base else None
    lo, hi = None, None
    if len(groups) >= 2:
        arrays = list(groups.values())
        rng = np.random.default_rng(20261127)
        samples = [
            np.mean([v for idx in rng.integers(len(arrays), size=len(arrays)) for v in arrays[idx]])
            for _ in range(iterations)
        ]
        lo, hi = np.percentile(samples, [2.5, 97.5]).tolist()
    return {
        "workflow_id": workflow,
        "baseline": baseline,
        "workflow_pce": wf_mean,
        "baseline_pce": base_mean,
        "delta_pce": point,
        "ci95_low": lo,
        "ci95_high": hi,
        "n_swings": len(base),
        "n_groups": len(groups),
        "ci_note": "cluster bootstrap source_group (2000 iters, seed 20261127); descriptive CI",
    }


def _load_event_rows(tables_dir: Path) -> list[dict]:
    raw = read_csv(tables_dir / "event_metrics.csv")
    rows: list[dict] = []
    for r in raw:
        err = number(r.get("error_frames"))
        pred = number(r.get("predicted_frame"))
        rows.append(
            {
                "run_id": r["run_id"],
                "workflow_id": r["workflow_id"],
                "swing_id": r["swing_id"],
                "source_group": r["source_group"],
                "event": r["event"],
                "predicted_frame": int(pred) if pred is not None and pred.is_integer() else None,
                "error_frames": err,
                "ordered": str(r.get("ordered", "")).lower() == "true",
                "complete_swing": str(r.get("complete_swing", "")).lower() == "true",
                "official_tolerance": int(float(r["official_tolerance"])),
            }
        )
    return rows


def _summarize_subset(rows: list[dict], threshold: int | str, expected_events: tuple[str, ...]) -> dict:
    per: dict[str, dict[str, dict]] = defaultdict(dict)
    for r in rows:
        per[r["swing_id"]][r["event"]] = r
    errors = [r["error_frames"] for r in rows if r["error_frames"] is not None]
    macro = float(np.mean([np.mean([int(_hit(ev, threshold)) for ev in sw.values()]) for sw in per.values()]))
    micro = float(np.mean([int(_hit(r, threshold)) for r in rows]))

    valid_seq_flags: list[bool] = []
    for sw in per.values():
        if not all(ev in sw for ev in expected_events):
            continue
        if not any(sw[ev]["complete_swing"] for ev in expected_events):
            continue
        frames = [sw[ev]["predicted_frame"] for ev in expected_events]
        ordered_sub = all(f is not None for f in frames) and all(a < b for a, b in zip(frames, frames[1:]))
        all_hit = all(_hit(sw[ev], threshold) for ev in expected_events)
        valid_seq_flags.append(bool(ordered_sub and all_hit))

    return {
        "n_events": len(rows),
        "n_swings": len(per),
        "macro": macro,
        "micro": micro,
        "coverage": len(errors) / len(rows) if rows else 0.0,
        "median_error": float(np.median(errors)) if errors else None,
        "p90_error": float(np.percentile(errors, 90)) if errors else None,
        "valid_sequence_rate": float(np.mean(valid_seq_flags)) if valid_seq_flags else None,
    }


def _classify_failure(log_text: str) -> str:
    low = log_text.lower()
    if "no_corroborated_wrist_rise_and_return" in low:
        return "untrusted_p1_p10_no_corroborated_wrist_rise_and_return"
    if "frame identification did not produce all ten valid indices" in low:
        return "incomplete_p1_p10_indices"
    if "golfer skeleton lost inside the swing window" in low:
        return "golfer_skeleton_lost_in_swing_window"
    if "no backswing found" in low:
        return "no_backswing_found"
    if "clip starts at or after the top of the backswing" in low:
        return "clip_starts_at_or_after_top"
    if "clip ends before the follow-through" in low:
        return "clip_ends_before_follow_through"
    if not log_text.strip():
        return "empty_log"
    return "other_cli_failure"


def build_p0_reports(
    tables_dir: Path,
    runs_dir: Path,
    gt_csv: Path,
) -> dict[str, Path]:
    rows = _load_event_rows(tables_dir)
    workflows = sorted({r["workflow_id"] for r in rows})

    # 1. T2_strong_baselines_ci.csv
    ci_rows: list[dict] = []
    for event_set_name, evs in (("all_6_events", tuple(EVENTS)), ("dynamic_5_events", DYNAMIC_EVENTS)):
        sub = [r for r in rows if r["event"] in evs]
        for proto, thresh in PROTOCOLS:
            for wf, base in PAIRINGS:
                res = _paired_ci_for(sub, wf, base, thresh)
                ci_rows.append({"event_set": event_set_name, "protocol": proto, **res})
    ci_path = tables_dir / "T2_strong_baselines_ci.csv"
    write_csv(ci_path, ci_rows)

    # 2. T2_dynamic5_events.csv
    dyn_rows = [r for r in rows if r["event"] in DYNAMIC_EVENTS]
    run_rows = read_csv(runs_dir / "runs.csv")
    completion_by_wf = {
        wf: float(np.mean([r.get("exit_code") in (0, "0") for r in run_rows if r["workflow_id"] == wf]))
        for wf in workflows
    }
    dyn_summary: list[dict] = []
    for wf in workflows:
        wf_dyn = [r for r in dyn_rows if r["workflow_id"] == wf]
        for proto, thresh in PROTOCOLS:
            stats = _summarize_subset(wf_dyn, thresh, DYNAMIC_EVENTS)
            ci_gp = _paired_ci_for(dyn_rows, wf, "golfpose", thresh) if wf != "golfpose" else {
                "delta_pce": 0.0, "ci95_low": 0.0, "ci95_high": 0.0, "n_groups": ci_rows[0]["n_groups"]
            }
            dyn_summary.append(
                {
                    "workflow_id": wf,
                    "protocol": proto,
                    "events": ",".join(DYNAMIC_EVENTS),
                    **stats,
                    "program_completion_rate": completion_by_wf[wf],
                    "baseline": "golfpose",
                    "delta_vs_golfpose": ci_gp["delta_pce"],
                    "ci95_low_vs_golfpose": ci_gp["ci95_low"],
                    "ci95_high_vs_golfpose": ci_gp["ci95_high"],
                    "n_groups": ci_gp["n_groups"],
                }
            )
    dyn_path = tables_dir / "T2_dynamic5_events.csv"
    write_csv(dyn_path, dyn_summary)

    # 3. P1_semantic_offset_analysis.csv
    gt_raw = read_csv(gt_csv)
    gt_map: dict[tuple[str, str], int] = {}
    for g in gt_raw:
        if g["event"] in EVENTS:
            gt_map[(g["swing_id"], g["event"])] = int(float(g["frame_lo"]))

    by_wf_swing: dict[tuple[str, str], dict[str, int | None]] = defaultdict(dict)
    for r in rows:
        by_wf_swing[(r["workflow_id"], r["swing_id"])][r["event"]] = r["predicted_frame"]

    p1_rows: list[dict] = []
    all6_by_wf_proto = {
        (wf, proto): _summarize_subset([r for r in rows if r["workflow_id"] == wf], thresh, tuple(EVENTS))
        for wf in workflows
        for proto, thresh in PROTOCOLS
    }
    dyn5_by_wf_proto = {
        (d["workflow_id"], d["protocol"]): d for d in dyn_summary
    }
    gt_p2_p1_gaps = [
        gt_map[(sw, "p2")] - gt_map[(sw, "p1")]
        for sw in {r["swing_id"] for r in rows}
        if (sw, "p1") in gt_map and (sw, "p2") in gt_map
    ]
    gt_gap_median = float(np.median(gt_p2_p1_gaps)) if gt_p2_p1_gaps else None

    for wf in workflows:
        signed_offsets: list[int] = []
        pred_gaps: list[int] = []
        for (w, sw), ev_map in by_wf_swing.items():
            if w != wf:
                continue
            p1_pred = ev_map.get("p1")
            p2_pred = ev_map.get("p2")
            if p1_pred is not None and (sw, "p1") in gt_map:
                signed_offsets.append(p1_pred - gt_map[(sw, "p1")])
            if p1_pred is not None and p2_pred is not None:
                pred_gaps.append(p2_pred - p1_pred)
        arr = np.array(signed_offsets, dtype=float)
        p1_rows.append(
            {
                "workflow_id": wf,
                "n_valid_p1": len(signed_offsets),
                "signed_offset_median_frames": float(np.median(arr)) if len(arr) else None,
                "signed_offset_mean_frames": float(np.mean(arr)) if len(arr) else None,
                "signed_offset_q25": float(np.percentile(arr, 25)) if len(arr) else None,
                "signed_offset_q75": float(np.percentile(arr, 75)) if len(arr) else None,
                "pct_later_than_gt": float(np.mean(arr > 0)) if len(arr) else None,
                "pct_earlier_than_gt": float(np.mean(arr < 0)) if len(arr) else None,
                "pct_exact_gt": float(np.mean(arr == 0)) if len(arr) else None,
                "pred_p2_minus_p1_median_frames": float(np.median(pred_gaps)) if pred_gaps else None,
                "gt_p2_minus_p1_median_frames": gt_gap_median,
                "all6_pce2": all6_by_wf_proto[(wf, "fixed_2")]["macro"],
                "dynamic5_pce2": dyn5_by_wf_proto[(wf, "fixed_2")]["macro"],
                "all6_valid_seq_rate_pce2": all6_by_wf_proto[(wf, "fixed_2")]["valid_sequence_rate"],
                "dynamic5_valid_seq_rate_pce2": dyn5_by_wf_proto[(wf, "fixed_2")]["valid_sequence_rate"],
                "all6_valid_seq_rate_official": all6_by_wf_proto[(wf, "golfdb_six_official_tolerance")]["valid_sequence_rate"],
                "dynamic5_valid_seq_rate_official": dyn5_by_wf_proto[(wf, "golfdb_six_official_tolerance")]["valid_sequence_rate"],
            }
        )
    p1_path = tables_dir / "P1_semantic_offset_analysis.csv"
    write_csv(p1_path, p1_rows)

    # 4. failure_cause_breakdown.csv
    fail_counts: dict[str, Counter[str]] = defaultdict(Counter)
    total_by_wf: Counter[str] = Counter()
    completed_by_wf: Counter[str] = Counter()
    logs_dir = runs_dir / "logs"
    for r in run_rows:
        wf = r["workflow_id"]
        total_by_wf[wf] += 1
        if r.get("semantic_status") == "completed" and r.get("exit_code") in (0, "0"):
            completed_by_wf[wf] += 1
            continue
        log_path = logs_dir / f"{r['run_id']}.log"
        log_text = log_path.read_text(encoding="utf-8", errors="replace") if log_path.exists() else ""
        fail_counts[wf][_classify_failure(log_text)] += 1

    fail_rows: list[dict] = []
    for wf in workflows:
        total = total_by_wf[wf]
        comp = completed_by_wf[wf]
        failed = total - comp
        for cause, cnt in fail_counts[wf].most_common():
            fail_rows.append(
                {
                    "workflow_id": wf,
                    "total_planned": total,
                    "completed": comp,
                    "failed": failed,
                    "failure_cause": cause,
                    "count": cnt,
                    "pct_of_planned": cnt / total if total else 0.0,
                    "pct_of_failed": cnt / failed if failed else 0.0,
                }
            )
    fail_path = tables_dir / "failure_cause_breakdown.csv"
    write_csv(fail_path, fail_rows)

    return {
        "strong_baselines_ci": ci_path,
        "dynamic5_events": dyn_path,
        "p1_semantic_offset": p1_path,
        "failure_cause_breakdown": fail_path,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate P0-1 statistical and failure-taxonomy tables")
    parser.add_argument("--tables", type=Path, default=Path("runs/external_eval/golfdb_split1_v2_tables"))
    parser.add_argument("--runs", type=Path, default=Path(r"E:\Golf_Posture_runs\golfdb_split1_v2"))
    parser.add_argument("--gt", type=Path, default=Path("benchmarks/external_eval/data/golfdb/events_gt.csv"))
    args = parser.parse_args()
    outputs = build_p0_reports(args.tables, args.runs, args.gt)
    for k, v in outputs.items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()
