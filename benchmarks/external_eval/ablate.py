from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from golf_workflows.golf_pose_3d import JOINT, RELIABLE_CLUB_CONFIDENCE
from golf_workflows.position_selection import ground_roll, level_poses, select_positions
from golf_workflows.swing_phases import detect_refined_phases

from .evaluate import number, summarize
from .prepare import EVENTS, ROOT, read_csv, write_csv
from .report_p0 import DYNAMIC_EVENTS, _paired_ci_for, _summarize_subset

IMAGE_P7_SOURCES = {"clubhead_at_ball", "ball_departure", "tracked_clubhead_at_ball"}


def compute_p7_change_breakdown(
    full_p7_rows: list[dict],
    no_img_p7_rows: list[dict],
    triggered_swings: set[str],
) -> list[dict]:
    """Compute per-swing improve/worsen/unchanged counts for P7 image correction."""
    full_by_sid = {r["swing_id"]: r for r in full_p7_rows if r.get("event") == "p7"}
    no_by_sid = {r["swing_id"]: r for r in no_img_p7_rows if r.get("event") == "p7"}

    def _summarize_group(scope_name: str, sids: list[str]) -> dict:
        changed = unchanged = improved = worsened = same_err_changed = 0
        gained_pce1 = lost_pce1 = gained_pce2 = lost_pce2 = 0
        deltas: list[float] = []
        for sid in sids:
            rf = full_by_sid[sid]
            rn = no_by_sid[sid]
            pf, pn = rf.get("predicted_frame"), rn.get("predicted_frame")
            ef, en = rf.get("error_frames"), rn.get("error_frames")
            if pf != pn:
                changed += 1
            else:
                unchanged += 1
            if ef is not None and en is not None:
                delta = float(ef) - float(en)
                deltas.append(delta)
                if ef < en:
                    improved += 1
                elif ef > en:
                    worsened += 1
                elif pf != pn:
                    same_err_changed += 1
                f_hit1, n_hit1 = ef <= 1, en <= 1
                f_hit2, n_hit2 = ef <= 2, en <= 2
                if f_hit1 and not n_hit1:
                    gained_pce1 += 1
                elif n_hit1 and not f_hit1:
                    lost_pce1 += 1
                if f_hit2 and not n_hit2:
                    gained_pce2 += 1
                elif n_hit2 and not f_hit2:
                    lost_pce2 += 1
        return {
            "scope": scope_name,
            "n_swings": len(sids),
            "n_frame_changed": changed,
            "n_frame_unchanged": unchanged,
            "improved_count": improved,
            "worsened_count": worsened,
            "changed_same_error_count": same_err_changed,
            "gained_pce1": gained_pce1,
            "lost_pce1": lost_pce1,
            "gained_pce2": gained_pce2,
            "lost_pce2": lost_pce2,
            "mean_error_delta": float(np.mean(deltas)) if deltas else "",
            "median_error_delta": float(np.median(deltas)) if deltas else "",
            "max_improvement_frames": float(-min(deltas)) if deltas else "",
            "max_worsening_frames": float(max(deltas)) if deltas else "",
        }

    trig_sorted = sorted(s for s in triggered_swings if s in full_by_sid and s in no_by_sid)
    changed_sorted = [s for s in trig_sorted if full_by_sid[s].get("predicted_frame") != no_by_sid[s].get("predicted_frame")]
    return [
        _summarize_group("triggered_subset", trig_sorted),
        _summarize_group("frame_changed_only", changed_sorted),
    ]


def _score_variant(
    variant_name: str,
    predictions_by_swing: dict[str, dict[str, int | None]],
    manifest_lookup: dict[str, dict],
    gt_by_swing: dict[str, list[dict]],
    pts_by_swing: dict[str, dict[int, float]],
    all_swings: list[str],
) -> list[dict]:
    rows: list[dict] = []
    for swing_id in all_swings:
        sample = manifest_lookup[swing_id]
        pts = pts_by_swing[swing_id]
        pos = predictions_by_swing.get(swing_id, {})
        avail = [number(pos.get(k)) for k in EVENTS]
        ordered = all(v is not None and v.is_integer() and int(v) in pts for v in avail)
        ordered = ordered and all(a < b for a, b in zip(avail, avail[1:]))
        for label in gt_by_swing[swing_id]:
            frame = number(pos.get(label["event"]))
            if frame is not None and (not frame.is_integer() or int(frame) not in pts):
                frame = None
            lo, hi = float(label["frame_lo"]), float(label["frame_hi"])
            error = None if frame is None else max(lo - frame, 0.0, frame - hi)
            rows.append(
                {
                    "workflow_id": variant_name,
                    "swing_id": swing_id,
                    "source_group": sample["source_group"],
                    "event": label["event"],
                    "predicted_frame": int(frame) if frame is not None else None,
                    "error_frames": error,
                    "ordered": ordered,
                    "complete_swing": sample["complete_swing"],
                    "official_tolerance": int(sample["golfdb_tolerance"]),
                }
            )
    return rows


def run_ablations(
    runs_dir: Path,
    manifest_csv: Path,
    gt_csv: Path,
    out_dir: Path,
) -> dict[str, Path]:
    run_rows = read_csv(runs_dir / "runs.csv")
    rtmw_runs = [r for r in run_rows if r["workflow_id"] == "rtmw"]
    rtmw_swing_ids = {r["swing_id"] for r in rtmw_runs}
    completed_runs = [r for r in rtmw_runs if r["semantic_status"] == "completed"]

    manifest = [r for r in read_csv(manifest_csv) if r["swing_id"] in rtmw_swing_ids]
    assert len(manifest) == 350, f"Expected 350 official_1 swings, got {len(manifest)}"
    manifest_lookup = {r["swing_id"]: r for r in manifest}
    all_swings = [r["swing_id"] for r in manifest]

    gt_raw = read_csv(gt_csv)
    gt_by_swing: dict[str, list[dict]] = defaultdict(list)
    for g in gt_raw:
        if g["swing_id"] in manifest_lookup and g["event"] in EVENTS and g["status"] in ("visible", "between_frames", "official_nearest_frame"):
            gt_by_swing[g["swing_id"]].append(g)

    pts_by_swing: dict[str, dict[int, float]] = {}
    for s in all_swings:
        pts_rows = read_csv(manifest_lookup[s]["timestamp_path"])
        pts_by_swing[s] = {int(r["frame_index"]): float(r["timestamp_ms"]) for r in pts_rows}

    variants: dict[str, dict[str, dict[str, int | None]]] = {
        "full": {},
        "full_replay": {},
        "no_club_cues_in_selection": {},
        "independent_selection": {},
        "greedy_rule_based": {},
        "no_image_p7_correction": {},
    }
    image_p7_swings: set[str] = set()
    p7_changed_count = 0
    p7_out_of_finite_bounds = 0
    replay_diffs: list[dict] = []

    for r in completed_runs:
        swing_id = r["swing_id"]
        out = Path(r["output_path"])
        json_files = list(out.glob("*_3d.json"))
        npz_files = list(out.glob("*_3d.npz"))
        assert len(json_files) == 1, f"Expected 1 *_3d.json in {out}, got {json_files}"
        assert len(npz_files) == 1, f"Expected 1 *_3d.npz in {out}, got {npz_files}"
        d3 = json.loads(json_files[0].read_text(encoding="utf-8"))
        npz = np.load(npz_files[0], allow_pickle=False)

        full_pos = {k: d3["positions"].get(k) for k in EVENTS}
        variants["full"][swing_id] = full_pos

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
        variants["full_replay"][swing_id] = {k: pos_replay.get(k) for k in EVENTS}

        for ev in EVENTS:
            if variants["full_replay"][swing_id][ev] != full_pos[ev]:
                replay_diffs.append(
                    {
                        "swing_id": swing_id,
                        "event": ev,
                        "full": full_pos[ev],
                        "replay": variants["full_replay"][swing_id][ev],
                    }
                )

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
        variants["no_club_cues_in_selection"][swing_id] = {k: pos_no_club.get(k) for k in EVENTS}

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
        variants["independent_selection"][swing_id] = {k: pos_indep.get(k) for k in EVENTS}

        rule_pos = d3.get("checkpoint_selection", {}).get("rule_based_positions", {})
        variants["greedy_rule_based"][swing_id] = {k: rule_pos.get(k) for k in EVENTS}

        impact_src = d3.get("phase_detection", {}).get("impact_source")
        if impact_src in IMAGE_P7_SOURCES:
            image_p7_swings.add(swing_id)
            ph_no_hint, _ = detect_refined_phases(
                points, valid, filled, fps, club_conf, impact_hint=None
            )
            finite_mask = np.isfinite(poses).all(axis=(1, 2))
            if ph_no_hint.impact is None or not (0 <= ph_no_hint.impact < len(poses)) or not bool(finite_mask[ph_no_hint.impact]):
                p7_out_of_finite_bounds += 1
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
            variants["no_image_p7_correction"][swing_id] = {k: pos_no_p7.get(k) for k in EVENTS}
            if variants["no_image_p7_correction"][swing_id]["p7"] != full_pos["p7"]:
                p7_changed_count += 1
        else:
            variants["no_image_p7_correction"][swing_id] = dict(full_pos)

        npz.close()

    if replay_diffs:
        raise AssertionError(
            f"full_replay differed from full on {len(replay_diffs)} event predictions: {replay_diffs[:5]}"
        )

    all_rows: list[dict] = []
    for name, preds in variants.items():
        all_rows.extend(_score_variant(name, preds, manifest_lookup, gt_by_swing, pts_by_swing, all_swings))

    summary_rows: list[dict] = []
    for name in variants:
        v_rows = [r for r in all_rows if r["workflow_id"] == name]
        s6_pce2 = summarize(v_rows, 2)
        s6_pce1 = summarize(v_rows, 1)
        s6_off = summarize(v_rows, "official")
        ci6 = _paired_ci_for(all_rows, name, "full", 2)

        v_dyn5 = [r for r in v_rows if r["event"] in DYNAMIC_EVENTS]
        s5_pce2 = _summarize_subset(v_dyn5, 2, DYNAMIC_EVENTS)
        ci5 = _paired_ci_for([r for r in all_rows if r["event"] in DYNAMIC_EVENTS], name, "full", 2)

        p7_rows = [r for r in v_rows if r["event"] == "p7"]
        p7_pce2 = summarize(p7_rows, 2)

        summary_rows.append(
            {
                "variant": name,
                "n_completed_swings": len(completed_runs),
                "n_total_swings": len(all_swings),
                "all6_pce1": s6_pce1["macro"],
                "all6_pce2": s6_pce2["macro"],
                "all6_official": s6_off["macro"],
                "all6_delta_pce2_vs_full": ci6["delta_pce"],
                "all6_ci95_low": ci6["ci95_low"],
                "all6_ci95_high": ci6["ci95_high"],
                "all6_valid_seq_rate": s6_pce2["valid_sequence_rate"],
                "dynamic5_pce2": s5_pce2["macro"],
                "dynamic5_delta_pce2_vs_full": ci5["delta_pce"],
                "dynamic5_ci95_low": ci5["ci95_low"],
                "dynamic5_ci95_high": ci5["ci95_high"],
                "dynamic5_valid_seq_rate": s5_pce2["valid_sequence_rate"],
                "p7_pce2": p7_pce2["macro"],
                "p7_median_error": p7_pce2["median_error"],
                "median_error": s6_pce2["median_error"],
                "p90_error": s6_pce2["p90_error"],
            }
        )

    summary_path = out_dir / "T5_ablations_summary.csv"
    write_csv(summary_path, summary_rows)

    sub_swings = sorted(image_p7_swings)
    sub_all = [r for r in all_rows if r["swing_id"] in image_p7_swings and r["workflow_id"] in ("full", "no_image_p7_correction")]
    sub_p7 = [r for r in sub_all if r["event"] == "p7"]
    subset_rows: list[dict] = []
    for name in ("full", "no_image_p7_correction"):
        r_p7 = [r for r in sub_p7 if r["workflow_id"] == name]
        r_all = [r for r in sub_all if r["workflow_id"] == name]
        s_p7_1 = summarize(r_p7, 1)
        s_p7_2 = summarize(r_p7, 2)
        s_p7_off = summarize(r_p7, "official")
        s_all_2 = summarize(r_all, 2)
        subset_rows.append(
            {
                "variant": name,
                "n_subset_swings": len(sub_swings),
                "p7_pce1": s_p7_1["macro"],
                "p7_pce2": s_p7_2["macro"],
                "p7_official": s_p7_off["macro"],
                "p7_median_error": s_p7_2["median_error"],
                "p7_p90_error": s_p7_2["p90_error"],
                "all6_pce2": s_all_2["macro"],
            }
        )
    subset_path = out_dir / "T5_p7_image_correction_subset.csv"
    write_csv(subset_path, subset_rows)

    for r in all_rows:
        r["p7_image_triggered"] = r["swing_id"] in image_p7_swings
    preds_path = out_dir / "T5_ablation_predictions.csv"
    write_csv(preds_path, all_rows)

    full_p7_rows = [r for r in all_rows if r["workflow_id"] == "full" and r["event"] == "p7"]
    no_img_p7_rows = [r for r in all_rows if r["workflow_id"] == "no_image_p7_correction" and r["event"] == "p7"]
    breakdown_rows = compute_p7_change_breakdown(full_p7_rows, no_img_p7_rows, image_p7_swings)
    breakdown_path = out_dir / "T5_p7_change_breakdown.csv"
    write_csv(breakdown_path, breakdown_rows)

    cfg_path = out_dir / "T5_ablations_config.json"
    cfg_path.write_text(
        json.dumps(
            {
                "runs_dir": str(runs_dir),
                "n_total_swings": len(all_swings),
                "n_completed_swings": len(completed_runs),
                "full_replay_exact_match_events": len(completed_runs) * len(EVENTS),
                "full_replay_diffs": len(replay_diffs),
                "image_p7_correction_swings": len(sub_swings),
                "image_p7_changed_p7_count": p7_changed_count,
                "image_p7_out_of_finite_bounds": p7_out_of_finite_bounds,
                "image_p7_sources": sorted(IMAGE_P7_SOURCES),
                "variants": list(variants.keys()),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    return {
        "summary": summary_path,
        "p7_subset": subset_path,
        "predictions": preds_path,
        "p7_change_breakdown": breakdown_path,
        "config": cfg_path,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run P0-2 T5 ablations over frozen GolfDB official_1 RTMW runs")
    parser.add_argument("--runs", type=Path, default=Path(r"E:\Golf_Posture_runs\golfdb_split1_v2"))
    parser.add_argument("--manifest", type=Path, default=ROOT / "runs" / "external_eval" / "golfdb_split1_v2_tables" / "manifest.frozen.csv")
    parser.add_argument("--gt", type=Path, default=ROOT / "benchmarks" / "external_eval" / "data" / "golfdb" / "events_gt.csv")
    parser.add_argument("--out", type=Path, default=ROOT / "runs" / "external_eval" / "golfdb_split1_v2_tables")
    args = parser.parse_args()
    outputs = run_ablations(args.runs, args.manifest, args.gt, args.out)
    for k, v in outputs.items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()
