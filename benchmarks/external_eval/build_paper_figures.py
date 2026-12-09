from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

from .evaluate import BLAZEPOSE_JOINT_MAP, BODY, number
from .prepare import ROOT, read_csv
from .report_p0 import DYNAMIC_EVENTS, _hit, _load_event_rows, _summarize_subset

# Colorblind-safe Okabe-Ito-inspired palette
WF_COLORS = {
    "rtmw": "#0072B2",
    "golfpose": "#009E73",
    "blazepose": "#E69F00",
    "yolo": "#D55E00",
}
WF_LABELS = {
    "rtmw": "RTMW-X (Ours)",
    "golfpose": "GolfPose joint",
    "blazepose": "BlazePose heavy",
    "yolo": "YOLO26n",
}
WF_ORDER = ("rtmw", "golfpose", "blazepose", "yolo")

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans"],
        "axes.edgecolor": "#374151",
        "axes.linewidth": 0.8,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 8.5,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


def _save_fig(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def _extract_frames(video_path: Path, frame_indices: list[int]) -> dict[int, np.ndarray]:
    """Extract specific 0-based RGB frames from a video."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    targets = sorted(set(frame_indices))
    out: dict[int, np.ndarray] = {}
    for idx in targets:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if not ok or frame is None:
            raise RuntimeError(f"Failed reading frame {idx} from {video_path}")
        out[idx] = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    cap.release()
    return out


def build_f2_stage_heatmap(golfdb_tables: Path, out_dir: Path) -> Path:
    """F2: 4 workflows x P1-P10 + Dyn-5/All-6 PCE@2 heatmap."""
    t3_raw = read_csv(golfdb_tables / "T3_events.csv")
    t2_raw = read_csv(golfdb_tables / "T2_events.csv")
    dyn5_raw = read_csv(golfdb_tables / "T2_dynamic5_events.csv")

    t3 = {(r["workflow_id"], r["event"]): r for r in t3_raw}
    t2 = {(r["workflow_id"], r["protocol"], r["includes_p7"]): r for r in t2_raw}
    dyn5 = {(r["workflow_id"], r["protocol"]): r for r in dyn5_raw}

    cols = [
        ("p1", "P1\n(n=350)"),
        ("p2", "P2\n(n=350)"),
        ("p3", "P3\n(n=350)"),
        ("p4", "P4\n(n=350)"),
        ("p5", "P5\n(n=350)"),
        ("p6", "P6\n(n=0)"),
        ("p7", "P7\n(n=350)"),
        ("p8", "P8\n(n=0)"),
        ("p9", "P9\n(n=0)"),
        ("p10", "P10\n(n=0)"),
        ("_gap", ""),
        ("dyn5", "Dyn-5\n(P2-P7)"),
        ("all6", "All-6\n(w/ P1)"),
    ]

    nrows = len(WF_ORDER)
    ncols = len(cols)
    mat = np.full((nrows, ncols), np.nan, dtype=float)
    med_mat = np.full((nrows, ncols), np.nan, dtype=float)

    for r_idx, wf in enumerate(WF_ORDER):
        for c_idx, (key, _) in enumerate(cols):
            if key in ("p1", "p2", "p3", "p4", "p5", "p7"):
                row = t3[(wf, key)]
                mat[r_idx, c_idx] = float(row["macro"]) * 100.0
                med_mat[r_idx, c_idx] = float(row["median_error"])
            elif key == "dyn5":
                row = dyn5[(wf, "fixed_2")]
                mat[r_idx, c_idx] = float(row["macro"]) * 100.0
                med_mat[r_idx, c_idx] = float(row["median_error"])
            elif key == "all6":
                row = t2[(wf, "fixed_2", "True")]
                mat[r_idx, c_idx] = float(row["macro"]) * 100.0
                med_mat[r_idx, c_idx] = float(row["median_error"])

    fig, ax = plt.subplots(figsize=(13.6, 4.4))
    cmap = plt.get_cmap("YlGnBu").copy()
    cmap.set_bad(color="#E5E7EB")

    masked = np.ma.masked_invalid(mat)
    im = ax.imshow(masked, cmap=cmap, vmin=0.0, vmax=100.0, aspect="auto")

    # White out the visual gap column cleanly
    gap_idx = next(i for i, (k, _) in enumerate(cols) if k == "_gap")
    ax.add_patch(
        mpatches.Rectangle(
            (gap_idx - 0.5, -0.5),
            1.0,
            nrows,
            facecolor="white",
            edgecolor="white",
            zorder=3,
        )
    )

    for r_idx in range(nrows):
        for c_idx, (key, _) in enumerate(cols):
            if key == "_gap":
                continue
            val = mat[r_idx, c_idx]
            if np.isnan(val):
                ax.text(
                    c_idx,
                    r_idx,
                    "NA\n(n=0)",
                    ha="center",
                    va="center",
                    fontsize=8.5,
                    color="#6B7280",
                    fontweight="medium",
                )
            else:
                txt_color = "white" if val >= 58.0 else "#111827"
                med = med_mat[r_idx, c_idx]
                ax.text(
                    c_idx,
                    r_idx - 0.11,
                    f"{val:.1f}%",
                    ha="center",
                    va="center",
                    fontsize=9.5,
                    fontweight="bold",
                    color=txt_color,
                )
                ax.text(
                    c_idx,
                    r_idx + 0.22,
                    f"med {med:.1f}f",
                    ha="center",
                    va="center",
                    fontsize=7.5,
                    color=txt_color,
                )

    ax.set_xticks(range(ncols))
    ax.set_xticklabels([lbl for _, lbl in cols], fontsize=9)
    ax.set_yticks(range(nrows))
    ax.set_yticklabels([WF_LABELS[wf] for wf in WF_ORDER], fontsize=9.5, fontweight="bold")
    ax.tick_params(length=0)

    # Gridlines between evaluated cells
    for x in np.arange(-0.5, ncols, 1.0):
        if abs(x - (gap_idx - 0.5)) < 1e-6 or abs(x - (gap_idx + 0.5)) < 1e-6:
            ax.axvline(x, color="#9CA3AF", linewidth=1.0, zorder=4)
        elif x != gap_idx:
            ax.axvline(x, color="white", linewidth=1.2, zorder=2)
    for y in np.arange(-0.5, nrows, 1.0):
        ax.axhline(y, color="white", linewidth=1.5, zorder=2)

    for spine in ax.spines.values():
        spine.set_visible(False)

    cbar = fig.colorbar(im, ax=ax, fraction=0.022, pad=0.02)
    cbar.set_label("Macro PCE@2 (%)", fontsize=9.5)

    ax.set_title(
        "F2: Per-Stage Event Localization Accuracy (Macro PCE@2, GolfDB official_1, n=350 swings)",
        fontsize=11.5,
        fontweight="bold",
        pad=12,
    )
    fig.text(
        0.01,
        -0.05,
        "Note: Strategy B scope (GolfDB official_1, 144 source groups, zero-shot). Failed runs stay in PCE denominator. "
        "P1 reflects GolfDB Address vs. takeaway onset offset (+14.0f median for RTMW); P6/P8/P9/P10 await P0-3.",
        fontsize=8,
        color="#4B5563",
    )
    _save_fig(fig, out_dir, "F2_stage_heatmap")
    return out_dir / "F2_stage_heatmap.png"


def build_f2b_view_and_ablation(golfdb_tables: Path, out_dir: Path) -> Path:
    """F2b: Natural view stratification (T4-A) + Core module ablation (T5-A/B)."""
    view_rows = read_csv(golfdb_tables / "T4_golfdb_view_stratified.csv")
    t5_rows = read_csv(golfdb_tables / "T5_ablations_summary.csv")
    t5_p7 = read_csv(golfdb_tables / "T5_p7_image_correction_subset.csv")

    fig = plt.figure(figsize=(15.6, 4.9))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 1.05, 0.58], wspace=0.42)

    # Panel (a): View stratification (Dynamic-5 PCE@2)
    ax1 = fig.add_subplot(gs[0, 0])
    views = ["face-on", "down-the-line", "other"]
    view_labels = ["Face-on\n(n=114)", "Down-the-line\n(n=149)", "Other\n(n=87)"]
    lookup_v = {(r["view"], r["workflow_id"]): float(r["dynamic5_pce2"]) * 100.0 for r in view_rows}

    x = np.arange(len(views))
    width = 0.19
    for idx, wf in enumerate(WF_ORDER):
        vals = [lookup_v[(v, wf)] for v in views]
        offset = (idx - 1.5) * width
        bars = ax1.bar(
            x + offset,
            vals,
            width=width * 0.92,
            color=WF_COLORS[wf],
            label=WF_LABELS[wf],
            edgecolor="white",
            linewidth=0.6,
        )
        for b, val in zip(bars, vals):
            ax1.text(
                b.get_x() + b.get_width() / 2.0,
                val + 1.2,
                f"{val:.1f}",
                ha="center",
                va="bottom",
                fontsize=7.2,
                color="#1F2937",
            )

    ax1.set_xticks(x)
    ax1.set_xticklabels(view_labels, fontsize=9)
    ax1.set_ylim(0, 105)
    ax1.set_ylabel("Dynamic-5 Macro PCE@2 (%)")
    ax1.set_title("(a) Camera View Stratification (T4-A, Fixed ±2)", fontweight="bold", pad=10)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper right", frameon=True, framealpha=0.94, ncol=2, fontsize=7.4)
    ax1.text(
        0.02,
        0.97,
        "RTMW 95% CI > 0 vs.\nGolfPose & BlazePose\nin all 3 views",
        transform=ax1.transAxes,
        va="top",
        fontsize=7.3,
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#F0F9FF", edgecolor="#BAE6FD"),
    )

    # Panel (b): Core module ablation forest plot
    ax2 = fig.add_subplot(gs[0, 1])
    ab_order = [
        ("no_image_p7_correction", "No image P7 corr."),
        ("no_club_cues_in_selection", "No club cues (sel.)"),
        ("independent_selection", "Independent sel."),
        ("greedy_rule_based", "Greedy rule-based"),
    ]
    t5_map = {r["variant"]: r for r in t5_rows}
    y_pos = np.arange(len(ab_order))

    ax2.axvline(0.0, color="#374151", linestyle="--", linewidth=1.1, zorder=1)
    for i, (var, _) in enumerate(ab_order):
        r = t5_map[var]
        d6 = float(r["all6_delta_pce2_vs_full"]) * 100.0
        lo6 = float(r["all6_ci95_low"]) * 100.0
        hi6 = float(r["all6_ci95_high"]) * 100.0
        d5 = float(r["dynamic5_delta_pce2_vs_full"]) * 100.0
        lo5 = float(r["dynamic5_ci95_low"]) * 100.0
        hi5 = float(r["dynamic5_ci95_high"]) * 100.0

        ax2.errorbar(
            d6,
            i - 0.14,
            xerr=[[d6 - lo6], [hi6 - d6]],
            fmt="o",
            color="#0072B2",
            ecolor="#0072B2",
            capsize=3,
            markersize=5.5,
            label="All-6 ΔPCE@2" if i == 0 else None,
        )
        ax2.errorbar(
            d5,
            i + 0.14,
            xerr=[[d5 - lo5], [hi5 - d5]],
            fmt="s",
            color="#009E73",
            ecolor="#009E73",
            capsize=3,
            markersize=5.2,
            label="Dyn-5 ΔPCE@2" if i == 0 else None,
        )
        ax2.text(
            hi6 + 0.08,
            i - 0.14,
            f"{d6:+.2f} pp",
            va="center",
            ha="left",
            fontsize=7.6,
            color="#075985",
        )
        ax2.text(
            hi5 + 0.08,
            i + 0.14,
            f"{d5:+.2f} pp",
            va="center",
            ha="left",
            fontsize=7.6,
            color="#065F46",
        )

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([lbl for _, lbl in ab_order], fontsize=9)
    ax2.invert_yaxis()
    ax2.set_xlim(-2.0, 1.85)
    ax2.set_xlabel("ΔPCE@2 vs. Full RTMW (pp, 95% CI)")
    ax2.set_title("(b) Controlled Ablation (T5-A, n=337)", fontweight="bold", pad=10)
    ax2.grid(axis="x", linestyle="--", alpha=0.35)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="lower left", frameon=True, framealpha=0.94, fontsize=7.8)

    # Panel (c): Triggered P7 Image-Correction Subset (T5-B, n=82)
    ax3 = fig.add_subplot(gs[0, 2])
    p7_map = {r["variant"]: r for r in t5_p7}
    no_img = p7_map["no_image_p7_correction"]
    full_img = p7_map["full"]
    cats = ["P7@1", "P7@2"]
    v_no = [float(no_img["p7_pce1"]) * 100.0, float(no_img["p7_pce2"]) * 100.0]
    v_full = [float(full_img["p7_pce1"]) * 100.0, float(full_img["p7_pce2"]) * 100.0]
    ix = np.arange(2)
    ax3.bar(ix - 0.18, v_no, width=0.34, color="#9CA3AF", label="No img P7")
    ax3.bar(ix + 0.18, v_full, width=0.34, color="#0072B2", label="Full (img P7)")
    for k in range(2):
        ax3.text(ix[k] - 0.18, v_no[k] + 1.5, f"{v_no[k]:.1f}%", ha="center", va="bottom", fontsize=7.8)
        ax3.text(ix[k] + 0.18, v_full[k] + 1.5, f"{v_full[k]:.1f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#0072B2")
    ax3.set_xticks(ix)
    ax3.set_xticklabels(cats, fontsize=9)
    ax3.set_ylim(0, 105)
    ax3.set_ylabel("P7 PCE (%)")
    ax3.set_title("(c) P7 Subset (T5-B, n=82)", fontweight="bold", pad=10)
    ax3.grid(axis="y", linestyle="--", alpha=0.35)
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)
    ax3.legend(loc="upper left", fontsize=7.6, frameon=True, framealpha=0.94)

    _save_fig(fig, out_dir, "F2b_view_and_ablation")
    return out_dir / "F2b_view_and_ablation.png"


def _cluster_bootstrap_ci(rows: list[dict], threshold: int | str, iterations: int = 2000) -> tuple[float, float, float]:
    """Compute mean macro PCE and 95% source-group cluster bootstrap CI for one workflow."""
    by_swing: dict[tuple[str, str], list[int]] = defaultdict(list)
    for r in rows:
        by_swing[(r["source_group"], r["swing_id"])].append(int(_hit(r, threshold)))
    groups: dict[str, list[float]] = defaultdict(list)
    for (grp, _), vals in by_swing.items():
        groups[grp].append(float(np.mean(vals)))
    arrays = list(groups.values())
    mean_val = float(np.mean([v for g in arrays for v in g]))
    rng = np.random.default_rng(20261127)
    samples = [
        np.mean([v for idx in rng.integers(len(arrays), size=len(arrays)) for v in arrays[idx]])
        for _ in range(iterations)
    ]
    lo, hi = np.percentile(samples, [2.5, 97.5]).tolist()
    return mean_val, float(lo), float(hi)


def build_f3_accuracy_latency(golfdb_tables: Path, golfswing_tables: Path, out_dir: Path) -> Path:
    """F3: Deployment comparison (Accuracy vs Cold E2E latency) on GolfDB & GolfSwing."""
    event_rows = _load_event_rows(golfdb_tables)
    runs_rows = read_csv(golfdb_tables / "runs.csv")
    t2_raw = read_csv(golfdb_tables / "T2_events.csv")
    t2_all6 = {
        r["workflow_id"]: float(r["macro"]) * 100.0
        for r in t2_raw
        if r["protocol"] == "fixed_2" and r["includes_p7"] == "True"
    }
    comp_rate = {
        r["workflow_id"]: float(r["program_completion_rate"]) * 100.0
        for r in t2_raw
        if r["protocol"] == "fixed_2" and r["includes_p7"] == "True"
    }

    e2e_by_wf: dict[str, list[float]] = defaultdict(list)
    for r in runs_rows:
        e2e_by_wf[r["workflow_id"]].append(float(r["e2e_seconds"]))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.3))
    fig.suptitle(
        "F3: Deployment Comparison — Accuracy vs. Cold E2E Latency (incl. process startup & render)",
        fontsize=12,
        fontweight="bold",
        y=1.01,
    )

    # Panel (a): GolfDB official_1
    markers = {"rtmw": "o", "golfpose": "o", "blazepose": "^", "yolo": "o"}
    ann_offsets = {
        "rtmw": (2.2, 7.5, "left"),
        "golfpose": (-2.0, -10.5, "right"),
        "blazepose": (-1.5, 6.0, "right"),
        "yolo": (0.0, 14.5, "center"),
    }

    for wf in WF_ORDER:
        dyn_rows = [r for r in event_rows if r["workflow_id"] == wf and r["event"] in DYNAMIC_EVENTS]
        mean_v, lo_v, hi_v = _cluster_bootstrap_ci(dyn_rows, 2)
        y_pct = mean_v * 100.0
        y_lo = y_pct - lo_v * 100.0
        y_hi = hi_v * 100.0 - y_pct

        secs = np.array(e2e_by_wf[wf], dtype=float)
        q25, med_s, q75 = np.percentile(secs, [25, 50, 75]).tolist()
        dev_str = "cpu_xnnpack" if wf == "blazepose" else "cuda_fp32"

        ax1.errorbar(
            med_s,
            y_pct,
            xerr=[[med_s - q25], [q75 - med_s]],
            yerr=[[y_lo], [y_hi]],
            fmt=markers[wf],
            color=WF_COLORS[wf],
            ecolor=WF_COLORS[wf],
            markersize=8.5,
            capsize=3.5,
            linewidth=1.3,
            label=f"{WF_LABELS[wf]} ({dev_str})",
        )
        dx, dy, ha = ann_offsets[wf]
        extra = "\n(early-exit failures, not faster)" if wf == "yolo" else ""
        ax1.annotate(
            f"{WF_LABELS[wf]}\nDyn-5 {y_pct:.1f}% | All-6 {t2_all6[wf]:.1f}%\nComp. {comp_rate[wf]:.1f}%{extra}",
            xy=(med_s, y_pct),
            xytext=(med_s + dx, y_pct + dy),
            ha=ha,
            va="center",
            fontsize=7.7,
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor=WF_COLORS[wf], alpha=0.92),
            arrowprops=dict(arrowstyle="-", color=WF_COLORS[wf], lw=0.8),
        )

    ax1.set_xlim(11.0, 38.0)
    ax1.set_ylim(0.0, 86.0)
    ax1.set_xlabel("Median Cold E2E Latency (s / swing, with IQR)")
    ax1.set_ylabel("Dynamic-5 Macro PCE@2 (%, with 95% CI)")
    ax1.set_title("(a) GolfDB official_1 (n=350 swings, same-subset)", fontweight="bold", pad=8)
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper left", fontsize=7.4, frameon=True, framealpha=0.94)

    # Panel (b): GolfSwing CPU -> CUDA FP32
    cpu_cuda = {r["workflow_id"]: r for r in read_csv(golfswing_tables / "cpu_vs_cuda_comparison.csv")}
    cuda_sub = {
        (r["workflow_id"], r["subgroup"]): r
        for r in read_csv(golfswing_tables / "spatial_subgroup_summary.csv")
    }
    cpu_sp_raw = read_csv(ROOT / "runs" / "external_eval" / "golfswing_v1" / "tables" / "spatial_summary.csv")
    ew_joints = {"left_elbow", "right_elbow", "left_wrist", "right_wrist"}
    cpu_ew_by_wf: dict[str, list[float]] = defaultdict(list)
    for r in cpu_sp_raw:
        if r["target"] in ew_joints:
            cpu_ew_by_wf[r["workflow_id"]].append(float(r["pck010"]))

    for wf in WF_ORDER:
        row = cpu_cuda[wf]
        cpu_t = float(row["cpu_e2e_seconds"])
        cuda_t = float(row["cuda_e2e_seconds"])
        cpu_ew = float(np.mean(cpu_ew_by_wf[wf])) * 100.0
        cuda_ew = float(cuda_sub[(wf, "elbow_wrist")]["pck_010_semantic"]) * 100.0
        spd = float(row["speedup_x"])
        m = markers[wf]

        # Plot CUDA filled point
        ax2.scatter(
            cuda_t,
            cuda_ew,
            s=85,
            marker=m,
            color=WF_COLORS[wf],
            zorder=4,
            label=WF_LABELS[wf],
        )
        if wf in ("golfpose", "yolo"):
            ax2.scatter(
                cpu_t,
                cpu_ew,
                s=75,
                marker=m,
                facecolors="white",
                edgecolors=WF_COLORS[wf],
                linewidths=1.6,
                zorder=3,
            )
            ax2.annotate(
                "",
                xy=(cuda_t * 1.07, cuda_ew),
                xytext=(cpu_t * 0.92, cpu_ew),
                arrowprops=dict(arrowstyle="->", color=WF_COLORS[wf], lw=1.4, shrinkA=2, shrinkB=2),
            )
            mid_x = np.sqrt(cpu_t * cuda_t)
            ax2.text(
                mid_x,
                cpu_ew + (2.0 if wf == "golfpose" else -3.5),
                f"{spd:.1f}x faster\n(ΔPCK <0.2 pp)",
                ha="center",
                va="center",
                fontsize=7.6,
                color=WF_COLORS[wf],
                fontweight="bold",
            )

    ax2.annotate(
        "GolfPose (CUDA: 321s, 91.0%)",
        xy=(320.6, 90.95),
        xytext=(210, 95.5),
        fontsize=7.8,
        color=WF_COLORS["golfpose"],
        fontweight="bold",
        arrowprops=dict(arrowstyle="-", color=WF_COLORS["golfpose"], lw=0.8),
    )
    ax2.annotate(
        "RTMW (CUDA: 384s, 87.9%)",
        xy=(384.0, 87.93),
        xytext=(215, 81.0),
        fontsize=7.8,
        color=WF_COLORS["rtmw"],
        fontweight="bold",
        arrowprops=dict(arrowstyle="-", color=WF_COLORS["rtmw"], lw=0.8),
    )
    ax2.annotate(
        "BlazePose (CPU: 414s, 72.8%)",
        xy=(413.7, 72.82),
        xytext=(620, 74.0),
        fontsize=7.8,
        color=WF_COLORS["blazepose"],
        fontweight="bold",
        arrowprops=dict(arrowstyle="-", color=WF_COLORS["blazepose"], lw=0.8),
    )
    ax2.annotate(
        "YOLO (CUDA: 354s, 64.9%)",
        xy=(353.9, 64.89),
        xytext=(195, 57.5),
        fontsize=7.8,
        color=WF_COLORS["yolo"],
        fontweight="bold",
        arrowprops=dict(arrowstyle="-", color=WF_COLORS["yolo"], lw=0.8),
    )

    ax2.set_xscale("log")
    ax2.set_xlim(180, 7200)
    ax2.set_xticks([200, 300, 500, 1000, 2000, 4000, 6000])
    ax2.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax2.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax2.set_ylim(52, 100)
    ax2.set_xlabel("Total Cold E2E Time for 5 Sequences (s, log scale)")
    ax2.set_ylabel("Upper-Limb (elbow_wrist) PCK@0.10 (%)")
    ax2.set_title("(b) GolfSwing S5/S6: CPU → CUDA FP32 Transition", fontweight="bold", pad=8)
    ax2.grid(True, which="both", linestyle="--", alpha=0.3)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    # Custom legend for filled vs hollow
    hollow_h = plt.Line2D([0], [0], marker="o", color="w", markeredgecolor="#374151", markerfacecolor="white", markersize=7, label="CPU run (golfswing_v1)")
    filled_h = plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#374151", markersize=7, label="CUDA FP32 / final run")
    ax2.legend(handles=[hollow_h, filled_h], loc="lower right", fontsize=7.6, frameon=True)

    _save_fig(fig, out_dir, "F3_accuracy_latency")
    return out_dir / "F3_accuracy_latency.png"


def build_f4_qualitative_cases(golfdb_tables: Path, golfswing_tables: Path, out_dir: Path) -> Path:
    """F4: 5-row qualitative case study strip using deterministic frozen selection rules."""
    ev_rows = read_csv(golfdb_tables / "event_metrics.csv")
    man = {r["swing_id"]: r for r in read_csv(golfdb_tables / "manifest.frozen.csv")}
    runs = {(r["workflow_id"], r["swing_id"]): r for r in read_csv(golfdb_tables / "runs.csv")}
    gt_rows = read_csv(ROOT / "benchmarks" / "external_eval" / "data" / "golfdb" / "events_gt.csv")
    gt_frame = {(r["swing_id"], r["event"]): int(r["frame_lo"]) for r in gt_rows}

    by_sw: dict[str, dict[str, dict]] = defaultdict(lambda: defaultdict(dict))
    for r in ev_rows:
        by_sw[r["swing_id"]][r["workflow_id"]][r["event"]] = r

    # Assert our deterministic case IDs satisfy their selection rules
    from golf_workflows.swing_phases import detect_refined_phases

    def _pred_line(sid: str, ev: str) -> str:
        gt_f = gt_frame[(sid, ev)]
        parts = []
        for wf, short in (("rtmw", "R"), ("golfpose", "G"), ("blazepose", "B"), ("yolo", "Y")):
            if runs[(wf, sid)]["semantic_status"] != "completed":
                parts.append(f"{short}:FAIL")
            else:
                pf = int(float(by_sw[sid][wf][ev]["predicted_frame"]))
                parts.append(f"{short}:{pf}({pf-gt_f:+d})")
        return " ".join(parts)

    # Row 1: golfdb_644 (DTL, 302f, all 4 completed, RTMW dyn5 max err <= 1)
    assert all(runs[(w, "golfdb_644")]["semantic_status"] == "completed" for w in WF_ORDER)
    # Row 2: golfdb_823 (face-on, image P7 correction fixes kinematic f231 -> GT f235)
    art_823 = Path(runs[("rtmw", "golfdb_823")]["output_path"])
    npz_823 = np.load(next(art_823.glob("*_3d.npz")), allow_pickle=False)
    ph_no_823, _ = detect_refined_phases(
        npz_823["keypoints_2d"],
        npz_823["keypoints_2d_valid"],
        npz_823["keypoints_2d_filled"],
        float(npz_823["fps"]),
        npz_823["club_confidence"] if "club_confidence" in npz_823 else None,
        impact_hint=None,
    )
    npz_823.close()
    assert ph_no_823.impact == 231 and gt_frame[("golfdb_823", "p7")] == 235

    fig, axes = plt.subplots(5, 4, figsize=(13.8, 15.2))
    fig.subplots_adjust(hspace=0.48, wspace=0.10, top=0.93, bottom=0.03, left=0.04, right=0.98)
    fig.suptitle(
        "F4: Qualitative Case Studies Selected by Fixed Deterministic Rules",
        fontsize=13,
        fontweight="bold",
        y=0.975,
    )

    row_titles = [
        "Case 1 — Clear Success: golfdb_644 (DTL, 302f) | Rule: All 4 completed, RTMW Dyn-5 max err ≤1f, closest to median length",
        "Case 2 — Image P7 Correction Win: golfdb_823 (Face-on) | Rule: First face-on swing in n=82 subset fixing ≥2f error to 0f",
        "Case 3 — Low-Res 160×160 Collapse Contrast: golfdb_1146 (Face-on) | Rule: First face-on YOLO skeleton_lost while RTMW max err ≤1f",
        "Case 4 — P1 Semantic Boundary Offset: golfdb_1338 (DTL) | Rule: First swing with RTMW (P1_pred − P1_GT) == +14f (median) & Dyn-5 ≤1f",
        "Case 5 — Truncated Clip Rejection: golfswing_S6_Swing_01 (Full-res 261f, complete_swing=false) | Rule: First truncated GolfSwing clip",
    ]

    # Helper to draw a frame in axes[r, c]
    def _show(ax: plt.Axes, img: np.ndarray, title: str, subtitle: str = "", border_color: str = "#CBD5E1", lw: float = 1.4, badge: str = "") -> None:
        ax.imshow(img)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor(border_color)
            sp.set_linewidth(lw)
        ax.set_title(title, fontsize=8.8, fontweight="bold", pad=4)
        if subtitle:
            ax.set_xlabel(subtitle, fontsize=7.4, labelpad=3, color="#1F2937")
        if badge:
            ax.text(
                0.5,
                0.06,
                badge,
                transform=ax.transAxes,
                ha="center",
                va="bottom",
                fontsize=7.3,
                fontweight="bold",
                color="white",
                bbox=dict(boxstyle="round,pad=0.22", facecolor="#DC2626", edgecolor="none", alpha=0.88),
            )

    # Row 1: golfdb_644 [p2, p4, p5, p7]
    r1_evs = ("p2", "p4", "p5", "p7")
    r1_frames = [gt_frame[("golfdb_644", e)] for e in r1_evs]
    imgs1 = _extract_frames(Path(man["golfdb_644"]["path"]), r1_frames)
    for c, (ev, fr) in enumerate(zip(r1_evs, r1_frames)):
        _show(axes[0, c], imgs1[fr], f"GT {ev.upper()} = f{fr}", _pred_line("golfdb_644", ev), border_color="#0072B2", lw=1.6)

    # Row 2: golfdb_823 [231, 233, 235, 237]
    r2_frames = [231, 233, 235, 237]
    imgs2 = _extract_frames(Path(man["golfdb_823"]["path"]), r2_frames)
    r2_meta = [
        ("f231 (Kinematic P7: -4f)", "Without image P7 hint", "#DC2626", 2.4),
        ("f233 (-2f before Impact)", "Downswing approach", "#CBD5E1", 1.2),
        ("f235 (Full P7 & GT: 0f)", "tracked_clubhead_at_ball", "#059669", 2.6),
        ("f237 (+2f after Impact)", "Post-impact release", "#CBD5E1", 1.2),
    ]
    for c, (fr, (ttl, sub, bc, lw)) in enumerate(zip(r2_frames, r2_meta)):
        _show(axes[1, c], imgs2[fr], ttl, sub, border_color=bc, lw=lw)

    # Row 3: golfdb_1146 [p2, p4, p5, p7]
    r3_evs = ("p2", "p4", "p5", "p7")
    r3_frames = [gt_frame[("golfdb_1146", e)] for e in r3_evs]
    imgs3 = _extract_frames(Path(man["golfdb_1146"]["path"]), r3_frames)
    for c, (ev, fr) in enumerate(zip(r3_evs, r3_frames)):
        _show(
            axes[2, c],
            imgs3[fr],
            f"GT {ev.upper()} = f{fr}",
            _pred_line("golfdb_1146", ev),
            border_color="#D55E00" if c == 0 else "#0072B2",
            lw=1.6,
            badge="YOLO FAILED: skeleton_lost" if c == 0 else "",
        )

    # Row 4: golfdb_1338 [156, 163, 170, 176]
    r4_frames = [156, 163, 170, 176]
    imgs4 = _extract_frames(Path(man["golfdb_1338"]["path"]), r4_frames)
    r4_meta = [
        ("f156 (GT Address)", "Static setup posture", "#D97706", 2.2),
        ("f163 (+7f after GT P1)", "Still pre-takeaway", "#CBD5E1", 1.2),
        ("f170 (RTMW P1: +14f)", "Takeaway motion onset", "#0072B2", 2.4),
        ("f176 (GT P2 Toe-up)", "RTMW P2 = f176 (0f err)", "#059669", 2.0),
    ]
    for c, (fr, (ttl, sub, bc, lw)) in enumerate(zip(r4_frames, r4_meta)):
        _show(axes[3, c], imgs4[fr], ttl, sub, border_color=bc, lw=lw)

    # Row 5: golfswing_S6_Swing_01 [0, 86, 173, 260] (center-cropped to golfer)
    gs_man = {r["swing_id"]: r for r in read_csv(golfswing_tables / "manifest.frozen.csv")}
    r5_frames = [0, 86, 173, 260]
    imgs5 = _extract_frames(Path(gs_man["golfswing_S6_Swing_01"]["path"]), r5_frames)
    for c, fr in enumerate(r5_frames):
        im = imgs5[fr]
        h, w, _ = im.shape
        # Center crop around golfer (x: 25%..75%, y: 12%..95%)
        crop = im[int(h * 0.12) : int(h * 0.95), int(w * 0.28) : int(w * 0.72)]
        _show(
            axes[4, c],
            crop,
            f"Source Frame f{fr}",
            "Missing backswing → P1–P10 rejected" if c == 0 else "All 4 workflows: cli_failure (expected)",
            border_color="#DC2626",
            lw=1.8,
            badge="Rejected (complete_swing=false)" if c == 0 else "",
        )

    # Add row banner titles above each row
    for r_idx, r_title in enumerate(row_titles):
        pos = axes[r_idx, 0].get_position()
        fig.text(
            pos.x0,
            pos.y1 + 0.022,
            r_title,
            fontsize=9.3,
            fontweight="bold",
            color="#111827",
        )

    _save_fig(fig, out_dir, "F4_qualitative_cases")
    return out_dir / "F4_qualitative_cases.png"


def build_f4b_spatial_overlay(golfswing_tables: Path, out_dir: Path) -> Path:
    """F4b: Same-frame (f888 P7 Impact) 2D keypoint overlay on S5_Swing across all 4 workflows."""
    gs_runs = {
        (r["workflow_id"], r["swing_id"]): r
        for r in read_csv(golfswing_tables / "runs.csv")
    }
    gt_rows = read_csv(ROOT / "benchmarks" / "external_eval" / "data" / "golfswing" / "pose_gt.csv")
    gt_888: dict[str, np.ndarray] = {}
    for r in gt_rows:
        if r["swing_id"] == "golfswing_S5_Swing" and int(r["frame_index"]) == 888:
            gt_888[r["joint_name"]] = np.array([float(r["x_px"]), float(r["y_px"])])

    video_path = ROOT / "datasets" / "external" / "golfswing" / "videos" / "S5_Swing_2120309.mp4"
    img_888 = _extract_frames(video_path, [888])[888]

    pts_all = np.array([gt_888[j] for j in BODY])
    x_min = max(0, int(pts_all[:, 0].min()) - 115)
    x_max = min(img_888.shape[1], int(pts_all[:, 0].max()) + 115)
    y_min = max(0, int(pts_all[:, 1].min()) - 85)
    y_max = min(img_888.shape[0], int(pts_all[:, 1].max()) + 85)

    ew_set = {"left_elbow", "right_elbow", "left_wrist", "right_wrist"}
    hf_set = {"left_hip", "right_hip", "left_foot", "right_foot"}

    fig, axes = plt.subplots(1, 4, figsize=(14.4, 5.1))
    fig.subplots_adjust(wspace=0.08, bottom=0.17, top=0.84, left=0.02, right=0.98)
    fig.suptitle(
        "F4b: Same-Frame 2D Keypoint Comparison at P7 Impact (GolfSwing S5_Swing, Frame 888, exported_tracked_2d)",
        fontsize=11.5,
        fontweight="bold",
        y=0.97,
    )

    for ax, wf in zip(axes, WF_ORDER):
        run = gs_runs[(wf, "golfswing_S5_Swing")]
        art = Path(run["output_path"])
        is_bp = wf == "blazepose"
        npz_path = next(art.glob("*_pose.npz" if is_bp else "*_3d.npz"))
        data = np.load(npz_path, allow_pickle=False)
        names = list(data["joints"])
        pred = data["image_2d" if is_bp else "keypoints_2d"]
        valid = None if is_bp else data["keypoints_2d_valid"]

        def get_pt(jname: str) -> np.ndarray | None:
            mapped = BLAZEPOSE_JOINT_MAP.get(jname, jname) if is_bp else jname
            if mapped not in names:
                return None
            idx = names.index(mapped)
            xy = pred[888, idx, :2]
            ok = True if valid is None else bool(valid[888, idx])
            return xy if ok and np.isfinite(xy).all() else None

        ax.imshow(img_888)
        ew_errs, hf_errs = [], []

        for j in BODY:
            g = gt_888[j]
            p = get_pt(j)
            ax.scatter(g[0], g[1], s=42, facecolors="none", edgecolors="#FACC15", linewidths=1.5, zorder=5)
            if p is None:
                continue
            err = float(np.linalg.norm(p - g))
            if j in ew_set:
                ew_errs.append(err)
            elif j in hf_set:
                hf_errs.append(err)

            if j in hf_set:
                ax.plot([g[0], p[0]], [g[1], p[1]], color="#F97316", linewidth=1.1, alpha=0.85, zorder=4)
                ax.scatter(p[0], p[1], s=26, marker="s", color="#F97316", edgecolors="white", linewidths=0.4, zorder=6)
            else:
                ax.plot([g[0], p[0]], [g[1], p[1]], color="#38BDF8", linewidth=1.1, alpha=0.85, zorder=4)
                ax.scatter(p[0], p[1], s=24, marker="o", color="#38BDF8", edgecolors="white", linewidths=0.4, zorder=6)

        # Club markers / proxy
        g_sh, g_ho = gt_888["shaft"], gt_888["hosel"]
        ax.plot([g_sh[0], g_ho[0]], [g_sh[1], g_ho[1]], color="#FACC15", linewidth=1.8, linestyle="-", zorder=4)
        if not is_bp:
            p_sh, p_ho = get_pt("shaft"), get_pt("hosel")
            if p_sh is not None and p_ho is not None:
                if wf == "rtmw":
                    ax.plot([p_sh[0], p_ho[0]], [p_sh[1], p_ho[1]], color="#EC4899", linewidth=1.6, linestyle="--", zorder=6)
                    ax.scatter([p_sh[0], p_ho[0]], [p_sh[1], p_ho[1]], s=30, marker="D", color="#EC4899", zorder=7)
                else:
                    ax.plot([p_sh[0], p_ho[0]], [p_sh[1], p_ho[1]], color="#22C55E", linewidth=1.6, linestyle="-", zorder=6)
                    ax.scatter([p_sh[0], p_ho[0]], [p_sh[1], p_ho[1]], s=28, marker="^", color="#22C55E", zorder=7)

        data.close()
        ax.set_xlim(x_min, x_max)
        ax.set_ylim(y_max, y_min)
        ax.set_xticks([])
        ax.set_yticks([])

        ew_mean = float(np.mean(ew_errs)) if ew_errs else float("nan")
        hf_mean = float(np.mean(hf_errs)) if hf_errs else float("nan")
        ax.set_title(
            f"{WF_LABELS[wf]}\new: {ew_mean:.1f} px | hip_foot: {hf_mean:.1f} px",
            fontsize=9.2,
            fontweight="bold",
            color=WF_COLORS[wf],
            pad=6,
        )

    handles = [
        plt.Line2D([0], [0], marker="o", color="w", markeredgecolor="#FACC15", markerfacecolor="none", markeredgewidth=1.6, markersize=7, label="Vicon GT (12 joints + club)"),
        plt.Line2D([0], [0], marker="o", color="#38BDF8", markerfacecolor="#38BDF8", markersize=6, label="Pred: elbow_wrist / shoulder / knee"),
        plt.Line2D([0], [0], marker="s", color="#F97316", markerfacecolor="#F97316", markersize=6, label="Pred: hip_foot (mocap offset)"),
        plt.Line2D([0], [0], marker="^", color="#22C55E", markerfacecolor="#22C55E", markersize=6, label="Exact club markers (GolfPose / YOLO)"),
        plt.Line2D([0], [0], marker="D", color="#EC4899", linestyle="--", markerfacecolor="#EC4899", markersize=6, label="SwingTrace box-center proxy (RTMW)"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=True, fontsize=8.3, bbox_to_anchor=(0.5, 0.02))

    _save_fig(fig, out_dir, "F4b_spatial_overlay")
    return out_dir / "F4b_spatial_overlay.png"


def main() -> int:
    parser = argparse.ArgumentParser(description="Build F2/F2b/F3/F4/F4b paper figures from frozen artifacts")
    parser.add_argument(
        "--golfdb-tables",
        type=Path,
        default=ROOT / "runs" / "external_eval" / "golfdb_split1_v2_tables",
    )
    parser.add_argument(
        "--golfswing-tables",
        type=Path,
        default=ROOT / "runs" / "external_eval" / "golfswing_cuda_v1_tables",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "results" / "figures",
    )
    args = parser.parse_args()

    outputs = [
        build_f2_stage_heatmap(args.golfdb_tables, args.out_dir),
        build_f2b_view_and_ablation(args.golfdb_tables, args.out_dir),
        build_f3_accuracy_latency(args.golfdb_tables, args.golfswing_tables, args.out_dir),
        build_f4_qualitative_cases(args.golfdb_tables, args.golfswing_tables, args.out_dir),
        build_f4b_spatial_overlay(args.golfswing_tables, args.out_dir),
    ]
    for p in outputs:
        print(f"Generated {p} (and .pdf)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
