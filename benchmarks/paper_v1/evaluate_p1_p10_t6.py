"""Full 10-event (P1-P10) and T6 (impact eligibility & interval coverage) evaluator for paper_v1."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from benchmarks.external_eval.evaluate import load_positions, number
from benchmarks.external_eval.prepare import read_csv, write_csv
from benchmarks.external_eval.report_p0 import _paired_ci_for, _summarize_subset
from benchmarks.paper_v1 import DYNAMIC_EVENTS_9, EVENTS_10

PAIRINGS = (
    ("rtmw", "golfpose"),
    ("rtmw", "blazepose"),
    ("rtmw", "yolo"),
    ("golfpose", "blazepose"),
)


def _interval_media_error_ms(pred_ms: float | None, lo_ms: float | None, hi_ms: float | None) -> float | None:
    if pred_ms is None or lo_ms is None or hi_ms is None:
        return None
    return float(max(lo_ms - pred_ms, 0.0, pred_ms - hi_ms))


def _load_impact_payload(output_path: Path, workflow_id: str) -> dict:
    if workflow_id == "blazepose":
        return {"t6_supported": False}
    idf_path = output_path / "identified_frames.json"
    if not idf_path.is_file():
        return {"t6_supported": True, "artifact_present": False}
    data = json.loads(idf_path.read_text(encoding="utf-8"))
    ia = data.get("impact_assessment") or {}
    ic = data.get("impact_contact") or {}
    between = ia.get("contact_between") if ia.get("contact_between") is not None else ic.get("contact_between")
    return {
        "t6_supported": True,
        "artifact_present": True,
        "output_status": ia.get("status") or ic.get("contact_status") or "",
        "scoring_eligible": ia.get("scoring_eligible"),
        "contact_between": between,
        "contact_captured": ic.get("contact_captured"),
    }


def evaluate_p1_p10_t6(
    manifest_csv: Path,
    events_gt_csv: Path,
    p7_gt_csv: Path,
    runs_csv: Path,
    out_dir: Path,
) -> dict[str, Path]:
    manifest = read_csv(manifest_csv)
    gt_events = read_csv(events_gt_csv)
    gt_p7_rows = read_csv(p7_gt_csv)
    tasks = read_csv(runs_csv)

    if any(t.get("semantic_status") in ("planned", "running") for t in tasks):
        raise ValueError("Unattempted/running tasks are not measured failures; finish the frozen task list first")
    if len({(t["workflow_id"], t["config_id"], t["swing_id"], t["repeat"]) for t in tasks}) != len(tasks):
        raise ValueError("Duplicate task keys; evaluate repeat/config profiles separately")
    if len({(t["config_id"], t["repeat"]) for t in tasks}) != 1:
        raise ValueError("Evaluate one config/repeat profile per report")

    planned_by_wf: dict[str, set[str]] = defaultdict(set)
    for t in tasks:
        planned_by_wf[t["workflow_id"]].add(t["swing_id"])
    if len({frozenset(s) for s in planned_by_wf.values()}) != 1:
        raise ValueError("Methods have different planned input sets")

    man_lookup = {r["swing_id"]: r for r in manifest}
    pts_by_swing = {
        r["swing_id"]: {int(p["frame_index"]): float(p["timestamp_ms"]) for p in read_csv(r["timestamp_path"])}
        for r in manifest
    }

    labels_by_swing: dict[str, list[dict]] = defaultdict(list)
    for g in gt_events:
        if g["event"] in EVENTS_10 and g["status"] in ("visible", "between_frames"):
            labels_by_swing[g["swing_id"]].append(g)

    p7_gt_lookup = {r["swing_id"]: r for r in gt_p7_rows}

    # 1. T1 Dataset Summary
    t1_rows: list[dict] = []
    splits = sorted({r.get("split", "unknown") for r in manifest})
    for sp in splits + ["ALL"]:
        sub = manifest if sp == "ALL" else [r for r in manifest if r.get("split", "unknown") == sp]
        t1_rows.append(
            {
                "split": sp,
                "unique_swings": len(sub),
                "source_groups": len({r["source_group"] for r in sub}),
                "known_golfers": len({r["golfer_id"] for r in sub if r.get("golfer_id") not in ("", "unknown")}),
                "complete_swings": sum(1 for r in sub if str(r.get("complete_swing")).lower() == "true"),
                "partial_swings": sum(1 for r in sub if str(r.get("complete_swing")).lower() == "false"),
                "evaluable_events": sum(len(labels_by_swing[r["swing_id"]]) for r in sub),
                "p7_captured_candidate": sum(1 for r in sub if p7_gt_lookup.get(r["swing_id"], {}).get("gt_p7_status") == "captured_candidate"),
                "p7_between_frames": sum(1 for r in sub if p7_gt_lookup.get(r["swing_id"], {}).get("gt_p7_status") == "between_frames"),
                "p7_unobservable_or_absent": sum(
                    1
                    for r in sub
                    if p7_gt_lookup.get(r["swing_id"], {}).get("gt_p7_status") in ("unobservable", "absent")
                ),
            }
        )

    # 2. Event-level metrics across all 10 events
    ev_rows: list[dict] = []
    impact_rows: list[dict] = []
    comp_by_wf: dict[str, list[bool]] = defaultdict(list)

    for t in tasks:
        sid = t["swing_id"]
        wf = t["workflow_id"]
        sample = man_lookup[sid]
        pts = pts_by_swing[sid]
        comp_by_wf[wf].append(t.get("semantic_status") == "completed")

        positions, native, reason = load_positions(t["output_path"])
        avail = [number(positions.get(ev)) for ev in EVENTS_10]
        ordered = all(v is not None and v.is_integer() and int(v) in pts for v in avail)
        ordered = ordered and all(a < b for a, b in zip(avail, avail[1:]))

        for g in labels_by_swing[sid]:
            frame = number(positions.get(g["event"]))
            if frame is not None and (not frame.is_integer() or int(frame) not in pts):
                frame = None
            lo, hi = float(g["frame_lo"]), float(g["frame_hi"])
            err_f = None if frame is None else max(lo - frame, 0.0, frame - hi)
            canon_ms = None if frame is None else pts[int(frame)]
            lo_ms = number(g.get("time_lo_ms"))
            hi_ms = number(g.get("time_hi_ms"))
            err_ms = _interval_media_error_ms(canon_ms, lo_ms, hi_ms)
            ev_rows.append(
                {
                    "run_id": t["run_id"],
                    "workflow_id": wf,
                    "swing_id": sid,
                    "source_group": sample["source_group"],
                    "event": g["event"],
                    "gt_status": g["status"],
                    "predicted_frame": int(frame) if frame is not None else None,
                    "canonical_time_ms": canon_ms,
                    "native_time_ms": native.get(g["event"]),
                    "error_frames": err_f,
                    "error_media_ms": err_ms,
                    "missing_reason": "missing_prediction" if frame is None else "",
                    "ordered": ordered,
                    "complete_swing": str(sample.get("complete_swing", "")).lower() == "true",
                    "official_tolerance": 2,
                }
            )

        # T6 per-swing record
        if sid in p7_gt_lookup:
            gt_p7 = p7_gt_lookup[sid]
            gt_status = gt_p7["gt_p7_status"]
            gt_supported = gt_status == "captured_candidate"
            run_status = t.get("semantic_status", "")
            payload = _load_impact_payload(Path(t["output_path"]), wf)
            artifact_present = bool(payload.get("artifact_present", False))
            if not payload["t6_supported"]:
                impact_rows.append(
                    {
                        "run_id": t["run_id"],
                        "workflow_id": wf,
                        "swing_id": sid,
                        "gt_status": gt_status,
                        "gt_supported": gt_supported,
                        "t6_supported": False,
                        "run_semantic_status": run_status,
                        "artifact_present": artifact_present,
                        "decision_outcome": "unsupported",
                        "output_status": "NA (unsupported)",
                        "scoring_eligible": "NA",
                        "confirmed": False,
                        "pred_lo": "",
                        "pred_hi": "",
                        "pred_width_ms": "",
                        "gt_lo": gt_p7.get("bracket_lo", ""),
                        "gt_hi": gt_p7.get("bracket_hi", ""),
                        "interval_covered": "",
                    }
                )
            else:
                out_status = payload.get("output_status", "")
                elig = payload.get("scoring_eligible")
                if run_status != "completed":
                    decision_outcome = "runtime_failure"
                    confirmed = False
                elif not artifact_present:
                    decision_outcome = "missing_artifact"
                    confirmed = False
                elif elig is True and out_status == "observed_contact_candidate":
                    decision_outcome = "confirmed"
                    confirmed = True
                elif elig is False or out_status in ("bracketed_between_frames", "unconfirmed", "rejected", "absent"):
                    decision_outcome = "explicit_rejection"
                    confirmed = False
                else:
                    decision_outcome = "missing_impact_assessment"
                    confirmed = False

                between = payload.get("contact_between")
                p_lo = p_hi = width_ms = ""
                covered = ""
                if run_status == "completed" and artifact_present and isinstance(between, (list, tuple)) and len(between) == 2:
                    b0, b1 = number(between[0]), number(between[1])
                    if b0 is not None and b1 is not None and int(b0) in pts and int(b1) in pts:
                        p_lo, p_hi = int(min(b0, b1)), int(max(b0, b1))
                        width_ms = pts[p_hi] - pts[p_lo]
                        if gt_status == "between_frames" and gt_p7.get("bracket_lo") != "" and gt_p7.get("bracket_hi") != "":
                            g_lo, g_hi = int(gt_p7["bracket_lo"]), int(gt_p7["bracket_hi"])
                            covered = bool(p_lo <= g_lo and p_hi >= g_hi)
                impact_rows.append(
                    {
                        "run_id": t["run_id"],
                        "workflow_id": wf,
                        "swing_id": sid,
                        "gt_status": gt_status,
                        "gt_supported": gt_supported,
                        "t6_supported": True,
                        "run_semantic_status": run_status,
                        "artifact_present": artifact_present,
                        "decision_outcome": decision_outcome,
                        "output_status": out_status,
                        "scoring_eligible": elig if elig is not None else "",
                        "confirmed": confirmed,
                        "pred_lo": p_lo,
                        "pred_hi": p_hi,
                        "pred_width_ms": width_ms,
                        "gt_lo": gt_p7.get("bracket_lo", ""),
                        "gt_hi": gt_p7.get("bracket_hi", ""),
                        "interval_covered": covered,
                    }
                )

    # Build T2 summary & T2 paired CIs & T3 per-stage
    workflows = sorted(planned_by_wf.keys())
    impact_by_wf_swing = {(r["workflow_id"], r["swing_id"]): r for r in impact_rows}

    t2_rows: list[dict] = []
    for ev_set_name, ev_tuple in (
        ("all_10_events", EVENTS_10),
        ("without_p7_9_events", tuple(e for e in EVENTS_10 if e != "p7")),
        ("dynamic_9_events", DYNAMIC_EVENTS_9),
    ):
        for wf in workflows:
            sub = [r for r in ev_rows if r["workflow_id"] == wf and r["event"] in ev_tuple]
            for proto, thresh in (("fixed_1", 1), ("fixed_2", 2)):
                stats = _summarize_subset(sub, thresh, ev_tuple) if sub else {}
                # Qualified assessment rate on complete swings with all 10 events & P7 GT
                qual_flags: list[bool] = []
                if ev_set_name == "all_10_events":
                    by_sw = defaultdict(dict)
                    for r in sub:
                        by_sw[r["swing_id"]][r["event"]] = r
                    for sid, ev_map in by_sw.items():
                        if len(ev_map) == 10 and any(x["complete_swing"] for x in ev_map.values()) and (wf, sid) in impact_by_wf_swing:
                            imp = impact_by_wf_swing[(wf, sid)]
                            if not imp["t6_supported"]:
                                continue
                            all_hit = all(x["error_frames"] is not None and x["error_frames"] <= thresh for x in ev_map.values())
                            ordered_10 = all(x["ordered"] for x in ev_map.values())
                            p7_match = imp["decision_outcome"] in ("confirmed", "explicit_rejection") and (
                                (imp["gt_supported"] and imp["scoring_eligible"] is True)
                                or (not imp["gt_supported"] and imp["scoring_eligible"] is False)
                            )
                            qual_flags.append(bool(all_hit and ordered_10 and p7_match))
                t2_rows.append(
                    {
                        "workflow_id": wf,
                        "event_set": ev_set_name,
                        "protocol": proto,
                        **stats,
                        "program_completion_rate": float(np.mean(comp_by_wf[wf])),
                        "qualified_assessment_rate": float(np.mean(qual_flags)) if qual_flags else "NA",
                    }
                )

    ci_rows: list[dict] = []
    for ev_set_name, ev_tuple in (("all_10_events", EVENTS_10), ("dynamic_9_events", DYNAMIC_EVENTS_9)):
        sub = [r for r in ev_rows if r["event"] in ev_tuple]
        for proto, thresh in (("fixed_1", 1), ("fixed_2", 2)):
            for wf, base in PAIRINGS:
                if wf in planned_by_wf and base in planned_by_wf and sub:
                    ci_rows.append({"event_set": ev_set_name, "protocol": proto, **_paired_ci_for(sub, wf, base, thresh)})

    t3_rows: list[dict] = []
    for ev in EVENTS_10:
        for wf in workflows:
            sub = [r for r in ev_rows if r["workflow_id"] == wf and r["event"] == ev]
            if sub:
                s1 = _summarize_subset(sub, 1, (ev,))
                s2 = _summarize_subset(sub, 2, (ev,))
                t3_rows.append(
                    {
                        "workflow_id": wf,
                        "event": ev,
                        "n_swings": s2["n_swings"],
                        "pce1": s1["macro"],
                        "pce2": s2["macro"],
                        "coverage": s2["coverage"],
                        "median_error": s2["median_error"],
                        "p90_error": s2["p90_error"],
                    }
                )

    # T6 Summary Table
    t6_rows: list[dict] = []
    for wf in workflows:
        w_imp = [r for r in impact_rows if r["workflow_id"] == wf]
        if not w_imp:
            continue
        if not w_imp[0]["t6_supported"]:
            t6_rows.append(
                {
                    "workflow_id": wf,
                    "n_swings": len(w_imp),
                    "supported_over_confirmed": "NA (unsupported)",
                    "confirmation_precision": "NA (unsupported)",
                    "confirmation_recall_on_captured": "NA (unsupported)",
                    "unsupported_confirmation_rate": "NA (unsupported)",
                    "confirmation_coverage": "NA (unsupported)",
                    "correct_rejection_on_unobservable_absent": "NA (unsupported)",
                    "unobservable_absent_explicit_rejections": "NA (unsupported)",
                    "unobservable_absent_runtime_failures": "NA (unsupported)",
                    "unobservable_absent_missing_artifacts": "NA (unsupported)",
                    "unobservable_absent_false_confirmations": "NA (unsupported)",
                    "interval_coverage": "NA (unsupported)",
                    "median_interval_width_ms": "NA (unsupported)",
                    "eligible_posture_rate": "NA (unsupported)",
                }
            )
            continue

        confirmed = [r for r in w_imp if r["confirmed"]]
        supported_conf = [r for r in confirmed if r["gt_supported"]]
        unsupported_conf = [r for r in confirmed if not r["gt_supported"]]
        evaluable_gt = [r for r in w_imp if r["gt_status"] in ("captured_candidate", "between_frames")]
        evaluable_confirmed = [r for r in evaluable_gt if r["confirmed"]]
        captured_gt = [r for r in w_imp if r["gt_status"] == "captured_candidate"]
        unobs_absent = [r for r in w_imp if r["gt_status"] in ("unobservable", "absent")]
        between_gt = [r for r in w_imp if r["gt_status"] == "between_frames"]
        widths = [float(r["pred_width_ms"]) for r in between_gt if r["pred_width_ms"] != ""]
        complete_imp = [
            r
            for r in w_imp
            if str(man_lookup[r["swing_id"]].get("complete_swing", "")).lower() == "true"
        ]

        t6_rows.append(
            {
                "workflow_id": wf,
                "n_swings": len(w_imp),
                "supported_over_confirmed": f"{len(supported_conf)}/{len(confirmed)}",
                "confirmation_precision": len(supported_conf) / len(confirmed) if confirmed else "NA",
                "confirmation_recall_on_captured": len(supported_conf) / len(captured_gt) if captured_gt else "NA",
                "unsupported_confirmation_rate": len(unsupported_conf) / len(confirmed) if confirmed else "NA",
                "confirmation_coverage": len(evaluable_confirmed) / len(evaluable_gt) if evaluable_gt else "NA",
                "correct_rejection_on_unobservable_absent": (
                    sum(1 for r in unobs_absent if r["decision_outcome"] == "explicit_rejection") / len(unobs_absent)
                    if unobs_absent
                    else "NA"
                ),
                "unobservable_absent_explicit_rejections": sum(
                    1 for r in unobs_absent if r["decision_outcome"] == "explicit_rejection"
                ),
                "unobservable_absent_runtime_failures": sum(
                    1 for r in unobs_absent if r["decision_outcome"] == "runtime_failure"
                ),
                "unobservable_absent_missing_artifacts": sum(
                    1 for r in unobs_absent if r["decision_outcome"] in ("missing_artifact", "missing_impact_assessment")
                ),
                "unobservable_absent_false_confirmations": sum(
                    1 for r in unobs_absent if r["decision_outcome"] == "confirmed"
                ),
                "interval_coverage": (
                    sum(1 for r in between_gt if r["interval_covered"] is True) / len(between_gt) if between_gt else "NA"
                ),
                "median_interval_width_ms": float(np.median(widths)) if widths else "NA",
                "eligible_posture_rate": (
                    sum(1 for r in complete_imp if r["scoring_eligible"] is True) / len(complete_imp)
                    if complete_imp
                    else "NA"
                ),
            }
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "T1": out_dir / "T1_dataset_summary.csv",
        "event_metrics": out_dir / "event_metrics_p1_p10.csv",
        "T2": out_dir / "T2_p1_p10_events.csv",
        "T2_ci": out_dir / "T2_p1_p10_paired_ci.csv",
        "T3": out_dir / "T3_p1_p10_per_stage.csv",
        "impact_metrics": out_dir / "impact_metrics.csv",
        "T6": out_dir / "T6_impact_eligibility.csv",
    }
    write_csv(paths["T1"], t1_rows)
    write_csv(paths["event_metrics"], ev_rows)
    write_csv(paths["T2"], t2_rows)
    write_csv(
        paths["T2_ci"],
        ci_rows,
        fields=[
            "event_set",
            "protocol",
            "workflow_id",
            "baseline",
            "workflow_pce",
            "baseline_pce",
            "delta_pce",
            "ci95_low",
            "ci95_high",
            "n_swings",
            "n_groups",
            "ci_note",
        ],
    )
    write_csv(paths["T3"], t3_rows)
    write_csv(paths["impact_metrics"], impact_rows)
    write_csv(paths["T6"], t6_rows)
    return paths


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate full P1-P10 events and T6 impact eligibility")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--events-gt", type=Path, required=True)
    parser.add_argument("--p7-gt", type=Path, required=True)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    paths = evaluate_p1_p10_t6(args.manifest, args.events_gt, args.p7_gt, args.runs, args.out)
    for k, p in paths.items():
        print(f"{k}: {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
