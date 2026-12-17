"""Full 10-event (P1-P10) T5 replay ablations & dev_reviewed/unreviewed subgroup analysis for paper_v1."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from golf_workflows.golf_pose_3d import JOINT, RELIABLE_CLUB_CONFIDENCE
from golf_workflows.position_selection import ground_roll, level_poses, select_positions
from golf_workflows.swing_phases import detect_refined_phases

from benchmarks.external_eval.ablate import IMAGE_P7_SOURCES, compute_p7_change_breakdown
from benchmarks.external_eval.evaluate import number
from benchmarks.external_eval.prepare import ROOT, read_csv, write_csv
from benchmarks.external_eval.report_p0 import _paired_ci_for, _summarize_subset
from benchmarks.paper_v1 import DYNAMIC_EVENTS_9, EVENTS_10, WORKFLOWS


def _score_variant_p1_p10(
    variant_name: str,
    predictions_by_swing: dict[str, dict[str, int | None]],
    manifest_lookup: dict[str, dict],
    labels_by_swing: dict[str, list[dict]],
    pts_by_swing: dict[str, dict[int, float]],
    all_swings: list[str],
) -> list[dict]:
    rows: list[dict] = []
    for sid in all_swings:
        sample = manifest_lookup[sid]
        pts = pts_by_swing[sid]
        pos = predictions_by_swing.get(sid, {})
        avail = [number(pos.get(k)) for k in EVENTS_10]
        ordered = all(v is not None and v.is_integer() and int(v) in pts for v in avail)
        ordered = ordered and all(a < b for a, b in zip(avail, avail[1:]))
        for label in labels_by_swing.get(sid, []):
            frame = number(pos.get(label["event"]))
            if frame is not None and (not frame.is_integer() or int(frame) not in pts):
                frame = None
            lo, hi = float(label["frame_lo"]), float(label["frame_hi"])
            err = None if frame is None else max(lo - frame, 0.0, frame - hi)
            rows.append(
                {
                    "workflow_id": variant_name,
                    "swing_id": sid,
                    "source_group": sample["source_group"],
                    "development_exposure": sample.get("development_exposure", ""),
                    "event": label["event"],
                    "predicted_frame": int(frame) if frame is not None else None,
                    "error_frames": err,
                    "ordered": ordered,
                    "complete_swing": str(sample.get("complete_swing", "")).lower() == "true",
                    "official_tolerance": 2,
                }
            )
    return rows


def run_p1_p10_ablations(
    manifest_csv: Path,
    events_gt_csv: Path,
    runs_csv: Path,
    event_metrics_csv: Path,
    out_dir: Path,
) -> dict[str, Path]:
    manifest = read_csv(manifest_csv)
    gt_events = read_csv(events_gt_csv)
    runs = read_csv(runs_csv)

    man_lookup = {r["swing_id"]: r for r in manifest}
    pts_by_swing = {
        r["swing_id"]: {int(p["frame_index"]): float(p["timestamp_ms"]) for p in read_csv(r["timestamp_path"])}
        for r in manifest
    }
    labels_by_swing: dict[str, list[dict]] = defaultdict(list)
    for g in gt_events:
        if g["event"] in EVENTS_10 and g["status"] in ("visible", "between_frames"):
            labels_by_swing[g["swing_id"]].append(g)

    evaluable_swings = [r["swing_id"] for r in manifest if labels_by_swing.get(r["swing_id"])]
    rtmw_runs = [r for r in runs if r["workflow_id"] == "rtmw" and r["semantic_status"] == "completed"]

    variants: dict[str, dict[str, dict[str, int | None]]] = {
        "full": {},
        "full_replay": {},
        "no_club_cues_in_selection": {},
        "independent_selection": {},
        "greedy_rule_based": {},
        "no_image_p7_correction": {},
    }
    replay_diffs: list[dict] = []
    image_p7_swings: set[str] = set()
    p7_changed_count = 0

    for run in rtmw_runs:
        sid = run["swing_id"]
        if sid not in labels_by_swing:
            continue
        out = Path(run["output_path"])
        json_files = list(out.glob("*_3d.json"))
        npz_files = list(out.glob("*_3d.npz"))
        if len(json_files) != 1 or len(npz_files) != 1:
            raise FileNotFoundError(f"Missing *_3d.json/.npz in {out}")
        d3 = json.loads(json_files[0].read_text(encoding="utf-8"))
        npz = np.load(npz_files[0], allow_pickle=False)

        full_pos = {k: d3["positions"].get(k) for k in EVENTS_10}
        variants["full"][sid] = full_pos

        poses = npz["keypoints_3d"]
        points = npz["keypoints_2d"]
        valid = npz["keypoints_2d_valid"]
        filled = npz["keypoints_2d_filled"]
        fps = float(npz["fps"])
        club_conf = npz["club_confidence"] if "club_confidence" in npz else None
        club_landmark_conf = npz["club_landmark_confidence"] if "club_landmark_confidence" in npz else None
        landmark_floor = (
            club_landmark_conf[:, :2].min(axis=1)
            if (club_conf is not None and club_landmark_conf is not None)
            else club_conf
        )
        club_obs = (
            valid[:, JOINT["shaft"]]
            & valid[:, JOINT["hosel"]]
            & (landmark_floor >= RELIABLE_CLUB_CONFIDENCE)
        )
        kp_conf = npz["keypoints_2d_confidence"] if "keypoints_2d_confidence" in npz else None

        view = d3.get("view", "face_on")
        lead = d3.get("lead_side", "left")
        phases = d3["phases"]
        address = phases.get("address")
        top = phases.get("top")
        impact = phases.get("impact")

        roll, _ = ground_roll(points, valid, view)
        leveled = level_poses(poses, roll)
        image_points = None
        if view == "face_on":
            observed_2d = np.where(valid[..., None], points, np.nan).astype(np.float64)
            padded = np.concatenate([observed_2d, np.zeros(observed_2d.shape[:2] + (1,))], axis=2)
            image_points = level_poses(padded, roll)

        pos_replay, _ = select_positions(
            leveled,
            address,
            top,
            impact,
            lead=lead,
            club_observed=club_obs,
            confidence=kp_conf,
            image_points=image_points,
        )
        variants["full_replay"][sid] = {k: pos_replay.get(k) for k in EVENTS_10}
        for ev in EVENTS_10:
            if variants["full_replay"][sid][ev] != full_pos[ev]:
                replay_diffs.append({"swing_id": sid, "event": ev, "full": full_pos[ev], "replay": variants["full_replay"][sid][ev]})

        pos_no_club, _ = select_positions(
            leveled,
            address,
            top,
            impact,
            lead=lead,
            club_observed=club_obs,
            confidence=kp_conf,
            image_points=image_points,
            use_club_cues=False,
        )
        variants["no_club_cues_in_selection"][sid] = {k: pos_no_club.get(k) for k in EVENTS_10}

        pos_indep, _ = select_positions(
            leveled,
            address,
            top,
            impact,
            lead=lead,
            club_observed=club_obs,
            confidence=kp_conf,
            image_points=image_points,
            independent_selection=True,
        )
        variants["independent_selection"][sid] = {k: pos_indep.get(k) for k in EVENTS_10}

        rule_pos = d3.get("checkpoint_selection", {}).get("rule_based_positions", {})
        variants["greedy_rule_based"][sid] = {k: rule_pos.get(k) for k in EVENTS_10}

        impact_src = d3.get("phase_detection", {}).get("impact_source")
        if impact_src in IMAGE_P7_SOURCES:
            image_p7_swings.add(sid)
            ph_no_hint, _ = detect_refined_phases(points, valid, filled, fps, club_conf, impact_hint=None)
            pos_no_p7, _ = select_positions(
                leveled,
                ph_no_hint.address,
                ph_no_hint.top,
                ph_no_hint.impact,
                lead=lead,
                club_observed=club_obs,
                confidence=kp_conf,
                image_points=image_points,
            )
            variants["no_image_p7_correction"][sid] = {k: pos_no_p7.get(k) for k in EVENTS_10}
            if variants["no_image_p7_correction"][sid]["p7"] != full_pos["p7"]:
                p7_changed_count += 1
        else:
            variants["no_image_p7_correction"][sid] = dict(full_pos)

        npz.close()

    if replay_diffs:
        raise AssertionError(f"full_replay differed from full on {len(replay_diffs)} events: {replay_diffs[:5]}")

    all_rows: list[dict] = []
    for name, preds in variants.items():
        all_rows.extend(_score_variant_p1_p10(name, preds, man_lookup, labels_by_swing, pts_by_swing, evaluable_swings))

    summary_rows: list[dict] = []
    per_event_rows: list[dict] = []
    for name in variants:
        v_rows = [r for r in all_rows if r["workflow_id"] == name]
        s10_1 = _summarize_subset(v_rows, 1, EVENTS_10)
        s10_2 = _summarize_subset(v_rows, 2, EVENTS_10)
        ci10 = _paired_ci_for(all_rows, name, "full", 2)

        v_dyn9 = [r for r in v_rows if r["event"] in DYNAMIC_EVENTS_9]
        s9_2 = _summarize_subset(v_dyn9, 2, DYNAMIC_EVENTS_9)
        ci9 = _paired_ci_for([r for r in all_rows if r["event"] in DYNAMIC_EVENTS_9], name, "full", 2)

        p6_2 = _summarize_subset([r for r in v_rows if r["event"] == "p6"], 2, ("p6",))
        p7_2 = _summarize_subset([r for r in v_rows if r["event"] == "p7"], 2, ("p7",))
        p8_2 = _summarize_subset([r for r in v_rows if r["event"] == "p8"], 2, ("p8",))

        summary_rows.append(
            {
                "variant": name,
                "n_swings": len(evaluable_swings),
                "all10_pce1": s10_1["macro"],
                "all10_pce2": s10_2["macro"],
                "all10_delta_pce2_vs_full": ci10["delta_pce"],
                "all10_ci95_low": ci10["ci95_low"],
                "all10_ci95_high": ci10["ci95_high"],
                "all10_valid_seq_rate": s10_2["valid_sequence_rate"],
                "dyn9_pce2": s9_2["macro"],
                "dyn9_delta_pce2_vs_full": ci9["delta_pce"],
                "dyn9_ci95_low": ci9["ci95_low"],
                "dyn9_ci95_high": ci9["ci95_high"],
                "p6_pce2": p6_2["macro"],
                "p7_pce2": p7_2["macro"],
                "p8_pce2": p8_2["macro"],
                "median_error": s10_2["median_error"],
                "p90_error": s10_2["p90_error"],
            }
        )

        for ev in EVENTS_10:
            ev_sub = [r for r in v_rows if r["event"] == ev]
            ev_s1 = _summarize_subset(ev_sub, 1, (ev,))
            ev_s2 = _summarize_subset(ev_sub, 2, (ev,))
            per_event_rows.append(
                {
                    "variant": name,
                    "event": ev,
                    "n_swings": len(evaluable_swings),
                    "pce1": ev_s1["macro"],
                    "pce2": ev_s2["macro"],
                    "median_error": ev_s2["median_error"],
                    "p90_error": ev_s2["p90_error"],
                }
            )

    full_p7_rows = [r for r in all_rows if r["workflow_id"] == "full" and r["event"] == "p7"]
    no_img_p7_rows = [r for r in all_rows if r["workflow_id"] == "no_image_p7_correction" and r["event"] == "p7"]
    p7_brk = compute_p7_change_breakdown(full_p7_rows, no_img_p7_rows, image_p7_swings)

    # Exposure subgroup table (dev_reviewed vs unreviewed) over all 4 workflows
    ev_metrics = read_csv(event_metrics_csv)
    exp_rows: list[dict] = []
    for r in ev_metrics:
        sid = r["swing_id"]
        exp_val = man_lookup[sid].get("development_exposure", "")
        err = None if str(r.get("error_frames", "")).strip() == "" else float(r["error_frames"])
        exp_rows.append(
            {
                "workflow_id": r["workflow_id"],
                "swing_id": sid,
                "source_group": r["source_group"],
                "development_exposure": exp_val,
                "event": r["event"],
                "predicted_frame": None if str(r.get("predicted_frame", "")).strip() == "" else int(float(r["predicted_frame"])),
                "error_frames": err,
                "ordered": str(r.get("ordered", "")).lower() == "true",
                "complete_swing": str(r.get("complete_swing", "")).lower() == "true",
            }
        )

    exposure_summary: list[dict] = []
    for exp_grp in ("dev_reviewed", "unreviewed"):
        for wf in WORKFLOWS:
            sub10 = [r for r in exp_rows if r["workflow_id"] == wf and r["development_exposure"] == exp_grp]
            sub9 = [r for r in sub10 if r["event"] in DYNAMIC_EVENTS_9]
            if not sub10:
                continue
            s10 = _summarize_subset(sub10, 2, EVENTS_10)
            s9 = _summarize_subset(sub9, 2, DYNAMIC_EVENTS_9)
            exposure_summary.append(
                {
                    "development_exposure": exp_grp,
                    "workflow_id": wf,
                    "n_swings": s10["n_swings"],
                    "all10_pce2": s10["macro"],
                    "dyn9_pce2": s9["macro"],
                    "coverage": s10["coverage"],
                    "median_error": s10["median_error"],
                }
            )

    out_dir.mkdir(parents=True, exist_ok=True)
    p_sum = out_dir / "T5_p1_p10_ablations_summary.csv"
    p_ev = out_dir / "T5_p1_p10_per_event.csv"
    p_brk = out_dir / "T5_p1_p10_p7_breakdown.csv"
    p_exp = out_dir / "T2_p1_p10_exposure_subgroup.csv"
    p_cfg = out_dir / "T5_p1_p10_config.json"

    write_csv(p_sum, summary_rows)
    write_csv(p_ev, per_event_rows)
    write_csv(p_brk, p7_brk)
    write_csv(p_exp, exposure_summary)
    p_cfg.write_text(
        json.dumps(
            {
                "n_evaluable_swings": len(evaluable_swings),
                "n_evaluable_events": len(evaluable_swings) * len(EVENTS_10),
                "full_replay_diffs": len(replay_diffs),
                "image_p7_correction_swings": len(image_p7_swings),
                "image_p7_changed_p7_count": p7_changed_count,
                "variants": list(variants.keys()),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return {
        "summary": p_sum,
        "per_event": p_ev,
        "p7_breakdown": p_brk,
        "exposure_subgroup": p_exp,
        "config": p_cfg,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run full 10-event T5 ablations & exposure subgroup check for paper_v1")
    base = ROOT / "benchmarks" / "paper_v1"
    parser.add_argument("--manifest", type=Path, default=base / "manifest.csv")
    parser.add_argument("--events-gt", type=Path, default=base / "events_gt.csv")
    parser.add_argument("--runs", type=Path, default=Path(r"E:\Golf_Posture_runs\paper_v1_cuda_v1\runs.csv"))
    parser.add_argument("--event-metrics", type=Path, default=ROOT / "runs" / "paper_v1_cuda_v1_tables" / "event_metrics_p1_p10.csv")
    parser.add_argument("--out", type=Path, default=ROOT / "runs" / "paper_v1_cuda_v1_tables")
    args = parser.parse_args()

    out = run_p1_p10_ablations(args.manifest, args.events_gt, args.runs, args.event_metrics, args.out)
    for k, v in out.items():
        print(f"{k}: {v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
