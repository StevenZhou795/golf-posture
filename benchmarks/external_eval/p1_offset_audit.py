"""Deterministic 18-video GolfDB P1 offset frame-alignment verification & review sheet generator."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.io import loadmat

from .prepare import EVENTS, ROOT, read_csv, write_csv

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans"],
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    }
)

AUDIT_BINS = (
    ("bin1_early_or_on_time", "offset <= 0", lambda d: d <= 0, -2.0),
    ("bin2_small_late", "1 <= offset <= 8 (Q25=+6)", lambda d: 1 <= d <= 8, 5.0),
    ("bin3_median_late", "9 <= offset <= 19 (median=+14)", lambda d: 9 <= d <= 19, 14.0),
    ("bin4_moderate_late", "20 <= offset <= 40 (Q75=+36)", lambda d: 20 <= d <= 40, 30.0),
    ("bin5_large_late", "41 <= offset <= 80", lambda d: 41 <= d <= 80, 58.0),
    ("bin6_extreme_late", "offset > 80", lambda d: d > 80, 110.0),
)


def _decode_video_frames(video_path: Path) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    frames: list[np.ndarray] = []
    while True:
        ok, bgr = cap.read()
        if not ok or bgr is None:
            break
        frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    cap.release()
    return frames


def _render_blind_sheet(frames: list[np.ndarray], start_f: int, end_f: int, swing_id: str, out_path: Path) -> None:
    indices = list(range(start_f, end_f + 1))
    # If very long (>48 frames), sample at stride=2 while always keeping every frame near start/end
    if len(indices) > 48:
        stride = max(2, int(np.ceil(len(indices) / 48.0)))
        indices = list(range(start_f, end_f + 1, stride))
        if indices[-1] != end_f:
            indices.append(end_f)

    ncols = 6
    nrows = int(np.ceil(len(indices) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 2.3, nrows * 2.45))
    axes_arr = np.atleast_2d(axes)
    for ax in axes_arr.flat:
        ax.axis("off")

    for pos, idx in enumerate(indices):
        r, c = divmod(pos, ncols)
        ax = axes_arr[r, c]
        img = cv2.resize(frames[idx], (320, 320), interpolation=cv2.INTER_NEAREST)
        ax.imshow(img)
        ax.set_title(f"f{idx}", fontsize=10, fontweight="bold", pad=3)

    fig.suptitle(
        f"BLIND REVIEW: {swing_id} (0-based raw frames f{start_f}..f{end_f}, stride={'1' if len(indices)==(end_f-start_f+1) else 'sampled'})",
        fontsize=11,
        fontweight="bold",
        y=0.995,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.975))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _render_diagnostic_sheet(
    frames: list[np.ndarray],
    row: dict,
    motion_energy: np.ndarray,
    out_path: Path,
) -> None:
    n_fr = len(frames)
    gt_p1 = int(row["gt_p1"])
    gt_p2 = int(row["gt_p2"])
    rtmw_p1 = int(row["rtmw_p1"])
    mid = int(round(0.5 * (gt_p1 + rtmw_p1)))

    candidates = [
        (max(0, gt_p1 - 6), "gt_p1-6"),
        (gt_p1, f"GT P1 (f{gt_p1})"),
        (min(n_fr - 1, gt_p1 + 4), "gt_p1+4"),
        (mid, f"Mid (f{mid})"),
        (max(0, rtmw_p1 - 3), "rtmw-3"),
        (rtmw_p1, f"RTMW P1 (f{rtmw_p1})"),
        (min(n_fr - 1, rtmw_p1 + 3), "rtmw+3"),
        (gt_p2, f"GT P2 (f{gt_p2})"),
    ]

    fig = plt.figure(figsize=(15.5, 6.8))
    gs = fig.add_gridspec(3, 4, height_ratios=[1.0, 1.0, 0.85], hspace=0.34, wspace=0.12)
    for idx_pos, (f_idx, label) in enumerate(candidates):
        r, c = divmod(idx_pos, 4)
        ax = fig.add_subplot(gs[r, c])
        img = cv2.resize(frames[f_idx], (240, 240), interpolation=cv2.INTER_NEAREST)
        ax.imshow(img)
        color = "#B91C1C" if "GT P1" in label else ("#0072B2" if "RTMW P1" in label else "#111827")
        ax.set_title(f"{label} [f{f_idx}]", fontsize=9.2, fontweight="bold", color=color, pad=3)
        ax.set_xticks([])
        ax.set_yticks([])

    ax_plot = fig.add_subplot(gs[2, :])
    max_plot_f = min(n_fr - 1, max(gt_p2 + 5, rtmw_p1 + 5))
    xs = np.arange(0, max_plot_f + 1)
    ax_plot.plot(xs, motion_energy[: max_plot_f + 1], color="#374151", linewidth=1.3, label="Frame-to-frame pixel diff")
    ax_plot.axvline(gt_p1, color="#DC2626", linestyle="-", linewidth=1.8, label=f"GT P1={gt_p1}")
    ax_plot.axvline(rtmw_p1, color="#0072B2", linestyle="--", linewidth=1.8, label=f"RTMW P1={rtmw_p1}")
    if row["golfpose_p1"] != "":
        ax_plot.axvline(int(row["golfpose_p1"]), color="#009E73", linestyle=":", linewidth=1.5, label=f"GolfPose P1={row['golfpose_p1']}")
    if row["blazepose_p1"] != "":
        ax_plot.axvline(int(row["blazepose_p1"]), color="#E69F00", linestyle="-.", linewidth=1.5, label=f"BlazePose P1={row['blazepose_p1']}")
    ax_plot.axvline(gt_p2, color="#6B7280", linestyle="--", linewidth=1.2, label=f"GT P2={gt_p2}")
    ax_plot.set_xlim(0, max_plot_f)
    ax_plot.set_xlabel("0-based frame index")
    ax_plot.set_ylabel("Mean |dI|")
    ax_plot.legend(loc="upper left", ncol=6, fontsize=8.0, frameon=True)

    fig.suptitle(
        f"{row['swing_id']} | {row['bin_id']} | view={row['view']} | rtmw-gt={row['rtmw_p1_offset']:+d}f | "
        f"GT(P2-P1)={row['gt_p2_minus_p1']}f | RTMW(P2-P1)={row['rtmw_p2_minus_p1']}f",
        fontsize=11,
        fontweight="bold",
        y=0.985,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def run_p1_audit(
    golfdb_tables: Path,
    mat_path: Path,
    gt_csv: Path,
    videos_dir: Path,
    out_dir: Path,
) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = read_csv(golfdb_tables / "manifest.frozen.csv")
    gt_rows = read_csv(gt_csv)
    ev_rows = read_csv(golfdb_tables / "event_metrics.csv")
    runs_rows = read_csv(golfdb_tables / "runs.csv")

    # 1. Verify frame-index alignment across all 350 official_1 swings against golfDB.mat & MP4 decoded length
    mat_records = loadmat(mat_path, simplify_cells=True)["golfDB"]
    mat_by_clip = {str(int(rec["id"])): rec for rec in mat_records}
    gt_by_key = {(r["swing_id"], r["event"]): int(r["frame_lo"]) for r in gt_rows}

    mismatches: list[dict] = []
    checked = 0
    for m in manifest:
        clip_id = m["clip_id"]
        sid = m["swing_id"]
        rec = mat_by_clip[clip_id]
        ev = np.asarray(rec["events"], dtype=int)
        rel = ev - ev[0]
        expected_len = int(rel[-1]) + 1

        # Verify events_gt.csv matches ev - ev[0]
        for ev_name, idx in EVENTS.items():
            if gt_by_key[(sid, ev_name)] != int(rel[idx]):
                mismatches.append({"swing_id": sid, "reason": f"gt_mismatch_{ev_name}", "gt": gt_by_key[(sid, ev_name)], "mat": int(rel[idx])})

        # Verify actual decoded MP4 frame count
        vid = videos_dir / f"{clip_id}.mp4"
        if not vid.is_file():
            mismatches.append({"swing_id": sid, "reason": "missing_video"})
        else:
            cap = cv2.VideoCapture(str(vid))
            n_dec = 0
            while cap.read()[0]:
                n_dec += 1
            cap.release()
            if n_dec != expected_len or n_dec != int(m["expected_frames"]):
                mismatches.append({"swing_id": sid, "reason": "frame_count_mismatch", "decoded": n_dec, "mat_expected": expected_len, "manifest": int(m["expected_frames"])})
        checked += 1

    align_report = {
        "n_manifest_swings": len(manifest),
        "n_checked": checked,
        "n_mismatches": len(mismatches),
        "all_aligned": len(mismatches) == 0,
        "mismatches": mismatches,
    }
    align_path = out_dir / "frame_alignment_check.json"
    align_path.write_text(json.dumps(align_report, indent=2), encoding="utf-8")

    # 2. Build per-swing P1 offset table for rtmw-completed swings
    completed_rtmw = {r["swing_id"] for r in runs_rows if r["workflow_id"] == "rtmw" and r["semantic_status"] == "completed"}
    pred_by_wf_sid_ev: dict[tuple[str, str, str], int | None] = {}
    for r in ev_rows:
        pf = r.get("predicted_frame", "")
        pred_by_wf_sid_ev[(r["workflow_id"], r["swing_id"], r["event"])] = int(float(pf)) if pf not in ("", "None", None) else None

    pool: list[dict] = []
    for m in manifest:
        sid = m["swing_id"]
        if sid not in completed_rtmw:
            continue
        gt_p1 = gt_by_key[(sid, "p1")]
        gt_p2 = gt_by_key[(sid, "p2")]
        rt_p1 = pred_by_wf_sid_ev[("rtmw", sid, "p1")]
        rt_p2 = pred_by_wf_sid_ev[("rtmw", sid, "p2")]
        gp_p1 = pred_by_wf_sid_ev.get(("golfpose", sid, "p1"))
        bp_p1 = pred_by_wf_sid_ev.get(("blazepose", sid, "p1"))
        if rt_p1 is None or rt_p2 is None:
            continue
        pool.append(
            {
                "swing_id": sid,
                "clip_id": m["clip_id"],
                "source_group": m["source_group"],
                "golfer_id": m["golfer_id"],
                "view": m["view"],
                "n_frames": int(m["expected_frames"]),
                "gt_p1": gt_p1,
                "gt_p2": gt_p2,
                "gt_p2_minus_p1": gt_p2 - gt_p1,
                "rtmw_p1": rt_p1,
                "rtmw_p2": rt_p2,
                "rtmw_p1_offset": rt_p1 - gt_p1,
                "rtmw_p2_minus_p1": rt_p2 - rt_p1,
                "golfpose_p1": "" if gp_p1 is None else gp_p1,
                "golfpose_p1_offset": "" if gp_p1 is None else gp_p1 - gt_p1,
                "blazepose_p1": "" if bp_p1 is None else bp_p1,
                "blazepose_p1_offset": "" if bp_p1 is None else bp_p1 - gt_p1,
            }
        )

    # Deterministic stratified selection: 6 bins x 3 views (targeting 1 DTL, 1 FO, 1 other) with unique source_group
    selected: list[dict] = []
    used_groups: set[str] = set()
    used_sids: set[str] = set()
    for bin_id, bin_desc, pred_fn, target_mid in AUDIT_BINS:
        cands = [r for r in pool if pred_fn(r["rtmw_p1_offset"]) and r["swing_id"] not in used_sids and r["source_group"] not in used_groups]
        chosen_for_bin: list[dict] = []
        for view in ("down-the-line", "face-on", "other"):
            v_cands = [r for r in cands if r["view"] == view and r["source_group"] not in used_groups]
            if v_cands:
                pick = min(v_cands, key=lambda r: (abs(r["rtmw_p1_offset"] - target_mid), int(r["clip_id"])))
                chosen_for_bin.append(pick)
                used_groups.add(pick["source_group"])
                used_sids.add(pick["swing_id"])
        # Fill up to 3 if any view was unavailable in that bin
        while len(chosen_for_bin) < 3:
            rem = [r for r in cands if r["swing_id"] not in used_sids and r["source_group"] not in used_groups]
            if not rem:
                break
            pick = min(rem, key=lambda r: (abs(r["rtmw_p1_offset"] - target_mid), int(r["clip_id"])))
            chosen_for_bin.append(pick)
            used_groups.add(pick["source_group"])
            used_sids.add(pick["swing_id"])

        for pick in chosen_for_bin:
            selected.append({"bin_id": bin_id, "bin_desc": bin_desc, **pick})

    # 3. Render blind & diagnostic sheets + compute raw frame-diff motion energy
    blind_rows: list[dict] = []
    for row in selected:
        vid = videos_dir / f"{row['clip_id']}.mp4"
        frames = _decode_video_frames(vid)
        gray = np.stack([cv2.cvtColor(f, cv2.COLOR_RGB2GRAY).astype(np.float32) for f in frames], axis=0)
        diffs = np.zeros(len(frames), dtype=float)
        if len(frames) > 1:
            diffs[1:] = np.mean(np.abs(gray[1:] - gray[:-1]), axis=(1, 2))

        # First frame where pixel diff exceeds 2.5x baseline quiet floor (or > 3.0) before gt_p2
        quiet_end = max(3, min(len(frames) // 4, row["gt_p1"] + 1))
        base_noise = float(np.median(diffs[1:quiet_end])) if quiet_end > 1 else 1.0
        thresh = max(2.5, base_noise * 2.5)
        onset_cands = [i for i in range(1, min(len(frames), row["gt_p2"] + 1)) if diffs[i] > thresh]
        row["pixel_motion_onset_frame"] = onset_cands[0] if onset_cands else ""
        row["gt_p1_motion_diff"] = round(float(diffs[row["gt_p1"]]), 3)
        row["rtmw_p1_motion_diff"] = round(float(diffs[row["rtmw_p1"]]), 3)

        rev_lo = max(0, min(row["gt_p1"], row["rtmw_p1"]) - 10)
        rev_hi = min(len(frames) - 1, max(row["gt_p2"], row["rtmw_p1"]) + 2)
        row["review_start_frame"] = rev_lo
        row["review_end_frame"] = rev_hi

        blind_path = out_dir / "blind_sheets" / f"{row['swing_id']}_blind.png"
        diag_path = out_dir / "diagnostic_sheets" / f"{row['swing_id']}_diag.png"
        _render_blind_sheet(frames, rev_lo, rev_hi, row["swing_id"], blind_path)
        _render_diagnostic_sheet(frames, row, diffs, diag_path)
        row["blind_sheet_path"] = str(blind_path.relative_to(ROOT))
        row["diagnostic_sheet_path"] = str(diag_path.relative_to(ROOT))

        blind_rows.append(
            {
                "swing_id": row["swing_id"],
                "clip_id": row["clip_id"],
                "view": row["view"],
                "n_frames": row["n_frames"],
                "review_start_frame": rev_lo,
                "review_end_frame": rev_hi,
                "blind_sheet_path": row["blind_sheet_path"],
                "human_p1_frame": "",
                "has_waggle": "",
                "waggle_range": "",
                "suspected_cause": "",
                "notes": "",
            }
        )

    manifest_out = out_dir / "p1_audit_sample_manifest.csv"
    blind_out = out_dir / "p1_blind_audit_template.csv"
    write_csv(manifest_out, selected)
    write_csv(blind_out, blind_rows)

    return {
        "alignment": align_path,
        "manifest": manifest_out,
        "blind_template": blind_out,
    }


def _summarize_signed_errors(vals: list[int]) -> dict:
    if not vals:
        return {
            "n_valid": 0,
            "median": None,
            "q25": None,
            "q75": None,
            "mean": None,
            "abs_median": None,
            "pce2_count": 0,
            "pce2_rate": None,
            "n_late": 0,
            "n_early": 0,
        }
    arr = np.asarray(vals, dtype=float)
    abs_arr = np.abs(arr)
    pce2_count = int(np.sum(abs_arr <= 2.0))
    return {
        "n_valid": int(len(vals)),
        "median": round(float(np.median(arr)), 2),
        "q25": round(float(np.percentile(arr, 25)), 2),
        "q75": round(float(np.percentile(arr, 75)), 2),
        "mean": round(float(np.mean(arr)), 2),
        "abs_median": round(float(np.median(abs_arr)), 2),
        "pce2_count": pce2_count,
        "pce2_rate": round(float(pce2_count / len(vals)), 4),
        "n_late": int(np.sum(arr > 0)),
        "n_early": int(np.sum(arr < 0)),
    }


def analyze_blind_audit(out_dir: Path) -> dict[str, Path]:
    """Join blind human P1 audit with manifest GT/predictions and decompose semantic vs algorithmic offset."""
    blind_path = out_dir / "p1_blind_audit_template.csv"
    manifest_path = out_dir / "p1_audit_sample_manifest.csv"
    blind_rows = read_csv(blind_path)
    manifest_rows = read_csv(manifest_path)

    if len(blind_rows) != len(manifest_rows):
        raise ValueError(f"Row count mismatch: blind={len(blind_rows)}, manifest={len(manifest_rows)}")

    manifest_by_sid = {r["swing_id"]: r for r in manifest_rows}
    reconciled_rows: list[dict] = []

    semantic_gaps: list[int] = []
    rtmw_vs_gt: list[int] = []
    rtmw_vs_human: list[int] = []
    gp_vs_gt: list[int] = []
    gp_vs_human: list[int] = []
    bp_vs_gt: list[int] = []
    bp_vs_human: list[int] = []
    dom_counts: dict[str, int] = defaultdict(int)
    by_bin: dict[str, list[dict]] = defaultdict(list)
    n_waggle_true = 0

    for brow in blind_rows:
        sid = brow["swing_id"]
        if sid not in manifest_by_sid:
            raise KeyError(f"Missing swing_id in manifest: {sid}")
        mrow = manifest_by_sid[sid]

        n_frames = int(mrow["n_frames"])
        raw_hp1 = str(brow.get("human_p1_frame", "")).strip()
        if not raw_hp1:
            raise ValueError(f"Missing human_p1_frame for {sid}")
        try:
            human_p1 = int(raw_hp1)
        except ValueError as exc:
            raise ValueError(f"Invalid integer human_p1_frame for {sid}: {raw_hp1!r}") from exc
        if not (0 <= human_p1 < n_frames):
            raise ValueError(f"human_p1_frame={human_p1} out of [0, {n_frames - 1}] for {sid}")

        gt_p1 = int(mrow["gt_p1"])
        gt_p2 = int(mrow["gt_p2"])
        rt_p1 = int(mrow["rtmw_p1"])
        rt_p2 = int(mrow["rtmw_p2"])

        semantic_gap = human_p1 - gt_p1
        rtmw_algo_err = rt_p1 - human_p1
        rtmw_total_offset = rt_p1 - gt_p1
        assert semantic_gap + rtmw_algo_err == rtmw_total_offset

        gp_p1_raw = str(mrow.get("golfpose_p1", "")).strip()
        gp_p1 = int(gp_p1_raw) if gp_p1_raw else None
        gp_total_off = None if gp_p1 is None else gp_p1 - gt_p1
        gp_algo_err = None if gp_p1 is None else gp_p1 - human_p1

        bp_p1_raw = str(mrow.get("blazepose_p1", "")).strip()
        bp_p1 = int(bp_p1_raw) if bp_p1_raw else None
        bp_total_off = None if bp_p1 is None else bp_p1 - gt_p1
        bp_algo_err = None if bp_p1 is None else bp_p1 - human_p1

        if abs(rtmw_total_offset) <= 2:
            dom = "within_2f_of_gt"
        elif rtmw_total_offset < 0:
            dom = "rtmw_early_vs_human"
        elif semantic_gap >= 0 and rtmw_algo_err <= 2:
            dom = "annotation_gap_dominant"
        elif semantic_gap <= 2 and rtmw_algo_err > 2:
            dom = "algo_late_dominant"
        elif semantic_gap > rtmw_algo_err:
            dom = "mixed_annotation_larger"
        else:
            dom = "mixed_algo_larger"

        has_waggle = str(brow.get("has_waggle", "")).strip().lower() == "true"
        if has_waggle:
            n_waggle_true += 1

        rec = {
            "bin_id": mrow["bin_id"],
            "bin_desc": mrow["bin_desc"],
            "swing_id": sid,
            "clip_id": mrow["clip_id"],
            "view": mrow["view"],
            "n_frames": n_frames,
            "gt_p1": gt_p1,
            "human_p1_frame": human_p1,
            "gt_p2": gt_p2,
            "gt_p2_minus_gt_p1": gt_p2 - gt_p1,
            "gt_p2_minus_human_p1": gt_p2 - human_p1,
            "rtmw_p1": rt_p1,
            "rtmw_p2": rt_p2,
            "rtmw_p2_minus_p1": rt_p2 - rt_p1,
            "semantic_gap": semantic_gap,
            "rtmw_algo_err": rtmw_algo_err,
            "rtmw_total_offset": rtmw_total_offset,
            "golfpose_p1": "" if gp_p1 is None else gp_p1,
            "golfpose_algo_err": "" if gp_algo_err is None else gp_algo_err,
            "golfpose_total_offset": "" if gp_total_off is None else gp_total_off,
            "blazepose_p1": "" if bp_p1 is None else bp_p1,
            "blazepose_algo_err": "" if bp_algo_err is None else bp_algo_err,
            "blazepose_total_offset": "" if bp_total_off is None else bp_total_off,
            "has_waggle": str(brow.get("has_waggle", "")).strip().lower(),
            "waggle_range": brow.get("waggle_range", ""),
            "suspected_cause": brow.get("suspected_cause", ""),
            "dominant_component": dom,
            "notes": brow.get("notes", ""),
        }
        reconciled_rows.append(rec)
        by_bin[mrow["bin_id"]].append(rec)
        dom_counts[dom] += 1

        semantic_gaps.append(semantic_gap)
        rtmw_vs_gt.append(rtmw_total_offset)
        rtmw_vs_human.append(rtmw_algo_err)
        if gp_total_off is not None and gp_algo_err is not None:
            gp_vs_gt.append(gp_total_off)
            gp_vs_human.append(gp_algo_err)
        if bp_total_off is not None and bp_algo_err is not None:
            bp_vs_gt.append(bp_total_off)
            bp_vs_human.append(bp_algo_err)

    pos_rows = [r for r in reconciled_rows if int(r["rtmw_total_offset"]) > 0]
    pos_total_sum = sum(int(r["rtmw_total_offset"]) for r in pos_rows)
    pos_sem_sum = sum(int(r["semantic_gap"]) for r in pos_rows)
    pos_algo_sum = sum(int(r["rtmw_algo_err"]) for r in pos_rows)

    bin_summaries: list[dict] = []
    for bin_id, bin_desc, _pred, _mid in AUDIT_BINS:
        b_rows = by_bin.get(bin_id, [])
        if not b_rows:
            continue
        b_sem = [int(r["semantic_gap"]) for r in b_rows]
        b_algo = [int(r["rtmw_algo_err"]) for r in b_rows]
        b_tot = [int(r["rtmw_total_offset"]) for r in b_rows]
        b_p2_h = [int(r["gt_p2_minus_human_p1"]) for r in b_rows]
        b_tot_sum = sum(b_tot)
        bin_summaries.append(
            {
                "bin_id": bin_id,
                "bin_desc": bin_desc,
                "n": len(b_rows),
                "gt_p2_minus_human_p1_median": round(float(np.median(b_p2_h)), 2),
                "semantic_gap_median": round(float(np.median(b_sem)), 2),
                "rtmw_algo_err_median": round(float(np.median(b_algo)), 2),
                "rtmw_total_offset_median": round(float(np.median(b_tot)), 2),
                "semantic_gap_sum": int(sum(b_sem)),
                "rtmw_algo_err_sum": int(sum(b_algo)),
                "rtmw_total_offset_sum": int(b_tot_sum),
                "semantic_share_pct": round(float(100.0 * sum(b_sem) / b_tot_sum), 2) if b_tot_sum != 0 else None,
                "algo_share_pct": round(float(100.0 * sum(b_algo) / b_tot_sum), 2) if b_tot_sum != 0 else None,
            }
        )

    sem_arr = np.asarray(semantic_gaps, dtype=float)
    summary = {
        "n_cases": len(reconciled_rows),
        "n_waggle_true": n_waggle_true,
        "semantic_gap": {
            "median": round(float(np.median(sem_arr)), 2),
            "q25": round(float(np.percentile(sem_arr, 25)), 2),
            "q75": round(float(np.percentile(sem_arr, 75)), 2),
            "mean": round(float(np.mean(sem_arr)), 2),
            "min": int(np.min(sem_arr)),
            "max": int(np.max(sem_arr)),
            "n_positive": int(np.sum(sem_arr > 0)),
            "pct_positive": round(float(np.mean(sem_arr > 0)), 4),
            "pce2_human_vs_gt": round(float(np.mean(np.abs(sem_arr) <= 2.0)), 4),
        },
        "workflows": {
            "rtmw": {
                "vs_gt_p1": _summarize_signed_errors(rtmw_vs_gt),
                "vs_human_p1": _summarize_signed_errors(rtmw_vs_human),
            },
            "golfpose": {
                "vs_gt_p1": _summarize_signed_errors(gp_vs_gt),
                "vs_human_p1": _summarize_signed_errors(gp_vs_human),
            },
            "blazepose": {
                "vs_gt_p1": _summarize_signed_errors(bp_vs_gt),
                "vs_human_p1": _summarize_signed_errors(bp_vs_human),
            },
        },
        "positive_offset_decomposition": {
            "n_positive_cases": len(pos_rows),
            "total_offset_sum": int(pos_total_sum),
            "semantic_gap_sum": int(pos_sem_sum),
            "rtmw_algo_err_sum": int(pos_algo_sum),
            "semantic_share_pct": round(float(100.0 * pos_sem_sum / pos_total_sum), 2) if pos_total_sum > 0 else None,
            "algo_share_pct": round(float(100.0 * pos_algo_sum / pos_total_sum), 2) if pos_total_sum > 0 else None,
        },
        "bins": bin_summaries,
        "dominant_component_counts": dict(sorted(dom_counts.items())),
    }

    reconciled_out = out_dir / "p1_blind_audit_reconciled.csv"
    summary_out = out_dir / "p1_blind_audit_summary.json"
    write_csv(reconciled_out, reconciled_rows)
    summary_out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return {
        "reconciled": reconciled_out,
        "summary": summary_out,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run 18-video GolfDB P1 offset alignment & review-sheet audit")
    parser.add_argument(
        "--golfdb-tables",
        type=Path,
        default=ROOT / "runs" / "external_eval" / "golfdb_split1_v2_tables",
    )
    parser.add_argument(
        "--mat",
        type=Path,
        default=ROOT / "datasets" / "external" / "golfdb" / "golfDB.mat",
    )
    parser.add_argument(
        "--gt",
        type=Path,
        default=ROOT / "benchmarks" / "external_eval" / "data" / "golfdb" / "events_gt.csv",
    )
    parser.add_argument(
        "--videos",
        type=Path,
        default=ROOT / "datasets" / "external" / "golfdb" / "videos_160",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "runs" / "external_eval" / "golfdb_split1_v2_tables" / "p1_audit",
    )
    parser.add_argument(
        "--analyze-blind",
        action="store_true",
        help="Join filled blind audit CSV with manifest and write reconciled decomposition outputs.",
    )
    args = parser.parse_args()
    if args.analyze_blind:
        res = analyze_blind_audit(args.out)
    else:
        res = run_p1_audit(args.golfdb_tables, args.mat, args.gt, args.videos, args.out)
    for k, p in res.items():
        print(f"{k}: {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
