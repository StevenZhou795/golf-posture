"""Causal fixed-downstream 2x2 factorial swap (Body x Club) on GolfDB official_1 (n=350)."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from golf_workflows.club_refinement import refine_club_3d
from golf_workflows.golf_pose_3d import (
    BODY_JOINTS,
    JOINT,
    RELIABLE_CLUB_CONFIDENCE,
    SKELETON_MAX_GAP_SECONDS,
    SKELETON_MAX_LOST_FRACTION,
    Swing2D,
    _runs,
    fill_gaps,
    golf_canvas,
    lift_sequence,
    load_lifter,
    skeleton_lost_frames,
    smooth_keypoints,
)
from golf_workflows.position_selection import (
    ground_roll,
    infer_handedness,
    infer_view,
    level_poses,
    select_positions,
)
from golf_workflows.swing_phases import detect_refined_phases

from .evaluate import number
from .prepare import EVENTS, ROOT, read_csv, write_csv
from .report_p0 import DYNAMIC_EVENTS, _paired_ci_for, _summarize_subset

CONDITIONS = (
    ("rtmw_body__rtmw_club", "rtmw", "rtmw"),
    ("rtmw_body__golfpose_club", "rtmw", "golfpose"),
    ("golfpose_body__rtmw_club", "golfpose", "rtmw"),
    ("golfpose_body__golfpose_club", "golfpose", "golfpose"),
    ("yolo_body__golfpose_club", "yolo", "golfpose"),
)

CAUSAL_PAIRINGS = (
    ("rtmw_body__rtmw_club", "golfpose_body__rtmw_club", "Body effect (Club=SwingTrace)"),
    ("rtmw_body__golfpose_club", "golfpose_body__golfpose_club", "Body effect (Club=GolfPose)"),
    ("rtmw_body__golfpose_club", "rtmw_body__rtmw_club", "Club effect (Body=RTMW)"),
    ("golfpose_body__golfpose_club", "golfpose_body__rtmw_club", "Club effect (Body=GolfPose)"),
    ("yolo_body__golfpose_club", "golfpose_body__golfpose_club", "Low-res YOLO body vs GolfPose body (Club=GolfPose)"),
)


def _passes_skeleton_gate(valid: np.ndarray, start: int, stop: int, fps: float) -> bool:
    lost = skeleton_lost_frames(valid)
    start_i = max(0, int(start))
    stop_i = min(len(valid) - 1, int(stop))
    if stop_i < start_i:
        return False
    window = lost[start_i : stop_i + 1]
    gaps = _runs(window)
    longest = max((b - a + 1 for a, b in gaps), default=0)
    max_gap = max(3, int(round(SKELETON_MAX_GAP_SECONDS * fps)))
    fraction = float(window.mean()) if len(window) else 0.0
    return not (longest > max_gap or fraction > SKELETON_MAX_LOST_FRACTION)


def _run_fixed_downstream(body_npz_path: Path, club_npz_path: Path, lifter, expected_len: int) -> tuple[dict[str, int | None], str]:
    """Splice body (0..16) and club (17..18) and run the exact shared downstream pipeline."""
    b_npz = np.load(body_npz_path, allow_pickle=False)
    c_npz = np.load(club_npz_path, allow_pickle=False)
    try:
        n_frames = min(int(b_npz["keypoints_2d"].shape[0]), int(c_npz["keypoints_2d"].shape[0]))
        if n_frames < 5:
            return {}, "too_few_frames"

        fps = float(b_npz["fps"])
        fs = b_npz["frame_size"]
        size = (int(fs[0]), int(fs[1]))

        points = np.zeros((n_frames, 19, 2), dtype=np.float32)
        valid = np.zeros((n_frames, 19), dtype=bool)
        points[:, :BODY_JOINTS, :] = b_npz["keypoints_2d"][:n_frames, :BODY_JOINTS, :]
        valid[:, :BODY_JOINTS] = b_npz["keypoints_2d_valid"][:n_frames, :BODY_JOINTS]
        points[:, BODY_JOINTS:, :] = c_npz["keypoints_2d"][:n_frames, BODY_JOINTS:19, :]
        valid[:, BODY_JOINTS:] = c_npz["keypoints_2d_valid"][:n_frames, BODY_JOINTS:19]

        kp_conf = None
        if "keypoints_2d_confidence" in b_npz:
            kp_conf = np.zeros((n_frames, 19), dtype=np.float32)
            kp_conf[:, :BODY_JOINTS] = b_npz["keypoints_2d_confidence"][:n_frames, :BODY_JOINTS]
            if "keypoints_2d_confidence" in c_npz:
                kp_conf[:, BODY_JOINTS:] = c_npz["keypoints_2d_confidence"][:n_frames, BODY_JOINTS:19]

        c_land_conf = (
            c_npz["club_landmark_confidence"][:n_frames, :5].astype(np.float32)
            if "club_landmark_confidence" in c_npz
            else np.zeros((n_frames, 5), dtype=np.float32)
        )
        c_conf = (
            c_npz["club_confidence"][:n_frames].astype(np.float32)
            if "club_confidence" in c_npz
            else np.mean(c_land_conf[:, :2], axis=1)
        )
    finally:
        b_npz.close()
        c_npz.close()

    filled = fill_gaps(points, valid)
    phase_inputs = filled.copy()
    filled = smooth_keypoints(filled, fps)

    swing = Swing2D(
        frames=n_frames,
        fps=fps,
        size=size,
        points=points,
        valid=valid,
        filled=filled,
        boxes=np.full((n_frames, 4), np.nan, dtype=np.float32),
        samples=[],
        wrist_y=np.full(n_frames, np.nan, dtype=np.float32),
        club_confidence=c_conf,
        keypoint_confidence=kp_conf,
    )

    view, _ = infer_view(swing.points, swing.valid)
    handedness, _ = infer_handedness(swing.points, swing.valid, view)
    lead = "right" if handedness == "left" else "left"

    phases, phase_diag = detect_refined_phases(
        swing.points, swing.valid, phase_inputs, swing.fps, c_conf, impact_hint=None
    )
    if phase_diag.get("clip_starts_after_top"):
        return {}, "clip_starts_at_or_after_top"
    if phases.address is None or phases.top is None or phases.impact is None:
        return {}, "incomplete_p1_p10_indices"

    window_stop = phases.follow_through if phases.follow_through is not None else n_frames - 1
    if not _passes_skeleton_gate(swing.valid, phases.address, window_stop, swing.fps):
        return {}, "golfer_skeleton_lost_in_swing_window"

    normalized, _ = golf_canvas(swing)
    start = max(0, int(phases.address))
    stop = min(max(int(window_stop), start), n_frames - 1)
    lifted = lift_sequence(lifter, normalized[start : stop + 1], blend_windows=True)
    poses = np.full((n_frames, 19, 3), np.nan, dtype=np.float32)
    poses[start : stop + 1] = lifted
    poses, _ = refine_club_3d(poses, normalized, swing.valid, c_conf, None)

    floor = c_land_conf[:, :2].min(axis=1)
    club_obs = swing.valid[:, JOINT["shaft"]] & swing.valid[:, JOINT["hosel"]] & (floor >= RELIABLE_CLUB_CONFIDENCE)

    roll, _ = ground_roll(swing.points, swing.valid, view)
    image_points = None
    if view == "face_on":
        observed_2d = np.where(swing.valid[..., None], swing.points, np.nan).astype(np.float64)
        padded = np.concatenate([observed_2d, np.zeros(observed_2d.shape[:2] + (1,))], axis=2)
        image_points = level_poses(padded, roll)

    selected, sel_meta = select_positions(
        level_poses(poses, roll),
        phases.address,
        phases.top,
        phases.impact,
        lead=lead,
        club_observed=club_obs,
        confidence=kp_conf,
        image_points=image_points,
    )
    if sel_meta.get("method") != "joint_dp":
        return {}, "incomplete_p1_p10_indices"

    pos_10 = [selected.get(f"p{i}") for i in range(1, 11)]
    if not all(isinstance(v, (int, np.integer)) and 0 <= int(v) < expected_len for v in pos_10):
        return {}, "incomplete_p1_p10_indices"
    return {k: int(selected[k]) for k in EVENTS}, "completed"


def run_causal_swap(
    runs_dir: Path,
    manifest_csv: Path,
    gt_csv: Path,
    out_dir: Path,
    device: str = "cuda",
) -> dict[str, Path]:
    manifest = read_csv(manifest_csv)
    assert len(manifest) == 350, f"Expected 350 swings, got {len(manifest)}"
    man_lookup = {r["swing_id"]: r for r in manifest}
    all_swings = [r["swing_id"] for r in manifest]

    run_rows = read_csv(runs_dir / "runs.csv")
    npz_lookup: dict[tuple[str, str], Path] = {}
    for r in run_rows:
        art = Path(r["output_path"])
        if art.is_dir():
            files = list(art.glob("*_3d.npz"))
            if len(files) == 1:
                npz_lookup[(r["workflow_id"], r["swing_id"])] = files[0]

    gt_raw = read_csv(gt_csv)
    gt_by_swing: dict[str, list[dict]] = defaultdict(list)
    for g in gt_raw:
        if g["swing_id"] in man_lookup and g["event"] in EVENTS and g["status"] in ("visible", "between_frames", "official_nearest_frame"):
            gt_by_swing[g["swing_id"]].append(g)

    lifter = load_lifter(ROOT / "golfpose_checkpoints" / "golfpose_17+2_33.6_30.5_59.5.bin", device=device)

    all_event_rows: list[dict] = []
    comp_stats: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))

    for cond_name, body_wf, club_wf in CONDITIONS:
        print(f"Running causal condition: {cond_name} (body={body_wf}, club={club_wf}) ...", flush=True)
        for sid in all_swings:
            sample = man_lookup[sid]
            b_path = npz_lookup.get((body_wf, sid))
            c_path = npz_lookup.get((club_wf, sid))
            if b_path is None or c_path is None:
                pred, status = {}, "missing_upstream_npz"
            else:
                pred, status = _run_fixed_downstream(b_path, c_path, lifter, int(sample["expected_frames"]))
            comp_stats[cond_name][status] += 1

            avail = [number(pred.get(ev)) for ev in EVENTS]
            ordered = all(v is not None for v in avail) and all(a < b for a, b in zip(avail, avail[1:]))
            for label in gt_by_swing[sid]:
                frame = pred.get(label["event"])
                lo, hi = float(label["frame_lo"]), float(label["frame_hi"])
                err = None if frame is None else max(lo - frame, 0.0, frame - hi)
                all_event_rows.append(
                    {
                        "workflow_id": cond_name,
                        "swing_id": sid,
                        "source_group": sample["source_group"],
                        "event": label["event"],
                        "predicted_frame": frame,
                        "error_frames": err,
                        "ordered": ordered,
                        "complete_swing": str(sample["complete_swing"]).lower() == "true",
                        "official_tolerance": int(sample["golfdb_tolerance"]),
                    }
                )

    summary_rows: list[dict] = []
    per_event_rows: list[dict] = []
    for cond_name, body_wf, club_wf in CONDITIONS:
        sub_all = [r for r in all_event_rows if r["workflow_id"] == cond_name]
        sub_dyn = [r for r in sub_all if r["event"] in DYNAMIC_EVENTS]
        s6_1 = _summarize_subset(sub_all, 1, tuple(EVENTS))
        s6_2 = _summarize_subset(sub_all, 2, tuple(EVENTS))
        s6_off = _summarize_subset(sub_all, "official", tuple(EVENTS))
        s5_1 = _summarize_subset(sub_dyn, 1, DYNAMIC_EVENTS)
        s5_2 = _summarize_subset(sub_dyn, 2, DYNAMIC_EVENTS)
        s5_off = _summarize_subset(sub_dyn, "official", DYNAMIC_EVENTS)
        comp_n = comp_stats[cond_name]["completed"]
        summary_rows.append(
            {
                "condition": cond_name,
                "body_backend": body_wf,
                "club_backend": club_wf,
                "n_completed": comp_n,
                "n_total": len(all_swings),
                "completion_rate": comp_n / len(all_swings),
                "all6_pce1": s6_1["macro"],
                "all6_pce2": s6_2["macro"],
                "all6_official": s6_off["macro"],
                "dynamic5_pce1": s5_1["macro"],
                "dynamic5_pce2": s5_2["macro"],
                "dynamic5_official": s5_off["macro"],
                "dynamic5_valid_seq_rate": s5_2["valid_sequence_rate"],
                "dynamic5_median_error": s5_2["median_error"],
                "dynamic5_p90_error": s5_2["p90_error"],
                "failure_breakdown": "; ".join(f"{k}:{v}" for k, v in sorted(comp_stats[cond_name].items()) if k != "completed"),
            }
        )
        for ev in EVENTS:
            ev_sub = [r for r in sub_all if r["event"] == ev]
            e1 = _summarize_subset(ev_sub, 1, (ev,))
            e2 = _summarize_subset(ev_sub, 2, (ev,))
            eoff = _summarize_subset(ev_sub, "official", (ev,))
            per_event_rows.append(
                {
                    "condition": cond_name,
                    "body_backend": body_wf,
                    "club_backend": club_wf,
                    "event": ev,
                    "pce1": e1["macro"],
                    "pce2": e2["macro"],
                    "official": eoff["macro"],
                    "coverage": e2["coverage"],
                    "median_error": e2["median_error"],
                }
            )

    ci_rows: list[dict] = []
    for ev_set_name, ev_tuple in (("all_6_events", tuple(EVENTS)), ("dynamic_5_events", DYNAMIC_EVENTS)):
        sub = [r for r in all_event_rows if r["event"] in ev_tuple]
        for proto, thresh in (("fixed_2", 2), ("golfdb_six_official_tolerance", "official")):
            for cond_a, cond_b, desc in CAUSAL_PAIRINGS:
                res = _paired_ci_for(sub, cond_a, cond_b, thresh)
                ci_rows.append({"comparison_label": desc, "event_set": ev_set_name, "protocol": proto, **res})

    out_dir.mkdir(parents=True, exist_ok=True)
    p_sum = out_dir / "T_causal_2x2_summary.csv"
    p_ci = out_dir / "T_causal_2x2_ci.csv"
    p_ev = out_dir / "T_causal_2x2_per_event.csv"
    write_csv(p_sum, summary_rows)
    write_csv(p_ci, ci_rows)
    write_csv(p_ev, per_event_rows)
    return {"summary": p_sum, "ci": p_ci, "per_event": p_ev}


def main() -> int:
    parser = argparse.ArgumentParser(description="Run causal 2x2 Body x Club backend swap on GolfDB official_1")
    parser.add_argument("--runs", type=Path, default=Path(r"E:\Golf_Posture_runs\golfdb_split1_v2"))
    parser.add_argument("--manifest", type=Path, default=ROOT / "runs" / "external_eval" / "golfdb_split1_v2_tables" / "manifest.frozen.csv")
    parser.add_argument("--gt", type=Path, default=ROOT / "benchmarks" / "external_eval" / "data" / "golfdb" / "events_gt.csv")
    parser.add_argument("--out", type=Path, default=ROOT / "runs" / "external_eval" / "golfdb_split1_v2_tables")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    args = parser.parse_args()

    res = run_causal_swap(args.runs, args.manifest, args.gt, args.out, device=args.device)
    for k, p in res.items():
        print(f"{k}: {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
