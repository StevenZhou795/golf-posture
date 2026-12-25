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


def _resolve_local_path(p: str | Path) -> Path:
    """Resolve a possibly F:-prefixed path against current workspace ROOT."""
    path = Path(p)
    if path.exists():
        return path
    s = str(p).replace("F:\\Golf_Posture", str(ROOT)).replace("F:/Golf_Posture", str(ROOT))
    return Path(s)


def _save_fig(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def _extract_frames(video_path: Path, frame_indices: list[int]) -> dict[int, np.ndarray]:
    """Extract specific 0-based RGB frames sequentially (immune to VFR seek drift)."""
    cap = cv2.VideoCapture(str(video_path), cv2.CAP_FFMPEG)
    if not cap.isOpened():
        cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    targets = sorted(set(frame_indices))
    out: dict[int, np.ndarray] = {}
    cur = 0
    for idx in targets:
        while cur < idx:
            if not cap.grab():
                break
            cur += 1
        if cur != idx:
            cap.release()
            raise RuntimeError(f"Failed seeking sequentially to frame {idx} in {video_path}")
        ok, frame = cap.read()
        cur += 1
        if not ok or frame is None:
            cap.release()
            raise RuntimeError(f"Failed reading frame {idx} from {video_path}")
        out[idx] = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    cap.release()
    return out


def _draw_heatmap_panel(
    ax: plt.Axes,
    mat: np.ndarray,
    med_mat: np.ndarray,
    cols: list[tuple[str, str]],
    cmap: matplotlib.colors.Colormap,
    title: str,
) -> matplotlib.image.AxesImage:
    nrows, ncols = mat.shape
    masked = np.ma.masked_invalid(mat)
    im = ax.imshow(masked, cmap=cmap, vmin=0.0, vmax=100.0, aspect="auto")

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
                    fontsize=8.3,
                    color="#6B7280",
                    fontweight="medium",
                )
            else:
                txt_color = "white" if val >= 58.0 else "#111827"
                med = med_mat[r_idx, c_idx]
                ax.text(
                    c_idx,
                    r_idx - 0.12,
                    f"{val:.1f}%",
                    ha="center",
                    va="center",
                    fontsize=9.2,
                    fontweight="bold",
                    color=txt_color,
                )
                ax.text(
                    c_idx,
                    r_idx + 0.22,
                    f"med {med:.1f}f",
                    ha="center",
                    va="center",
                    fontsize=7.3,
                    color=txt_color,
                )

    ax.set_xticks(range(ncols))
    ax.set_xticklabels([lbl for _, lbl in cols], fontsize=8.8)
    ax.set_yticks(range(nrows))
    ax.set_yticklabels([WF_LABELS[wf] for wf in WF_ORDER], fontsize=9.2, fontweight="bold")
    ax.tick_params(length=0)

    for x in np.arange(-0.5, ncols, 1.0):
        if abs(x - (gap_idx - 0.5)) < 1e-6 or abs(x - (gap_idx + 0.5)) < 1e-6:
            ax.axvline(x, color="#9CA3AF", linewidth=1.0, zorder=4)
        elif x != gap_idx:
            ax.axvline(x, color="white", linewidth=1.2, zorder=2)
    for y in np.arange(-0.5, nrows, 1.0):
        ax.axhline(y, color="white", linewidth=1.5, zorder=2)

    for spine in ax.spines.values():
        spine.set_visible(False)

    ax.set_title(title, fontsize=11.0, fontweight="bold", pad=9)
    return im


def build_f2_stage_heatmap(
    golfdb_tables: Path,
    out_dir: Path,
    paper_v1_tables: Path | None = None,
) -> Path:
    """F2: 4 workflows x P1-P10 heatmap (GolfDB 6-event + Local Full-Res P1-P10)."""
    t3_raw = read_csv(golfdb_tables / "T3_events.csv")
    t2_raw = read_csv(golfdb_tables / "T2_events.csv")
    dyn5_raw = read_csv(golfdb_tables / "T2_dynamic5_events.csv")

    t3 = {(r["workflow_id"], r["event"]): r for r in t3_raw}
    t2 = {(r["workflow_id"], r["protocol"], r["includes_p7"]): r for r in t2_raw}
    dyn5 = {(r["workflow_id"], r["protocol"]): r for r in dyn5_raw}

    cols_a = [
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
        ("dyn5", "Dyn-5\n(P2–P5,P7)"),
        ("all6", "All-6\n(w/ P1)"),
    ]

    nrows = len(WF_ORDER)
    ncols = len(cols_a)
    mat_a = np.full((nrows, ncols), np.nan, dtype=float)
    med_a = np.full((nrows, ncols), np.nan, dtype=float)

    for r_idx, wf in enumerate(WF_ORDER):
        for c_idx, (key, _) in enumerate(cols_a):
            if key in ("p1", "p2", "p3", "p4", "p5", "p7"):
                row = t3[(wf, key)]
                mat_a[r_idx, c_idx] = float(row["macro"]) * 100.0
                med_a[r_idx, c_idx] = float(row["median_error"])
            elif key == "dyn5":
                row = dyn5[(wf, "fixed_2")]
                mat_a[r_idx, c_idx] = float(row["macro"]) * 100.0
                med_a[r_idx, c_idx] = float(row["median_error"])
            elif key == "all6":
                row = t2[(wf, "fixed_2", "True")]
                mat_a[r_idx, c_idx] = float(row["macro"]) * 100.0
                med_a[r_idx, c_idx] = float(row["median_error"])

    cmap = plt.get_cmap("YlGnBu").copy()
    cmap.set_bad(color="#E5E7EB")

    has_pv1 = paper_v1_tables is not None and (paper_v1_tables / "T3_p1_p10_per_stage.csv").is_file()
    if has_pv1:
        pv1_t3 = {(r["workflow_id"], r["event"]): r for r in read_csv(paper_v1_tables / "T3_p1_p10_per_stage.csv")}
        pv1_t2 = {(r["workflow_id"], r["event_set"], r["protocol"]): r for r in read_csv(paper_v1_tables / "T2_p1_p10_events.csv")}
        cols_b = [
            ("p1", "P1\n(n=21)"),
            ("p2", "P2\n(n=21)"),
            ("p3", "P3\n(n=21)"),
            ("p4", "P4\n(n=21)"),
            ("p5", "P5\n(n=21)"),
            ("p6", "P6\n(n=21)"),
            ("p7", "P7\n(n=21)"),
            ("p8", "P8\n(n=21)"),
            ("p9", "P9\n(n=21)"),
            ("p10", "P10\n(n=21)"),
            ("_gap", ""),
            ("dyn9", "Dyn-9\n(P2-P10)"),
            ("all10", "All-10\n(P1-P10)"),
        ]
        mat_b = np.full((nrows, ncols), np.nan, dtype=float)
        med_b = np.full((nrows, ncols), np.nan, dtype=float)
        for r_idx, wf in enumerate(WF_ORDER):
            for c_idx, (key, _) in enumerate(cols_b):
                if key.startswith("p"):
                    row = pv1_t3[(wf, key)]
                    mat_b[r_idx, c_idx] = float(row["pce2"]) * 100.0
                    med_b[r_idx, c_idx] = float(row["median_error"])
                elif key == "dyn9":
                    row = pv1_t2[(wf, "dynamic_9_events", "fixed_2")]
                    mat_b[r_idx, c_idx] = float(row["macro"]) * 100.0
                    med_b[r_idx, c_idx] = float(row["median_error"])
                elif key == "all10":
                    row = pv1_t2[(wf, "all_10_events", "fixed_2")]
                    mat_b[r_idx, c_idx] = float(row["macro"]) * 100.0
                    med_b[r_idx, c_idx] = float(row["median_error"])

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13.8, 8.0), gridspec_kw={"hspace": 0.38})
        fig.subplots_adjust(bottom=0.11, top=0.90)
        im = _draw_heatmap_panel(
            ax1,
            mat_a,
            med_a,
            cols_a,
            cmap,
            "(a) GolfDB official_1 (n=350 swings, 144 source groups, zero-shot; P6/P8–P10 unevaluated)",
        )
        _draw_heatmap_panel(
            ax2,
            mat_b,
            med_b,
            cols_b,
            cmap,
            "(b) FullRes-Golf23 (n=21 complete swings, 21 source groups; full P1–P10 w/ P6/P8–P10)",
        )
        cbar = fig.colorbar(im, ax=[ax1, ax2], fraction=0.020, pad=0.02)
        cbar.set_label("Macro PCE@2 (%)", fontsize=9.5)
        fig.suptitle(
            "Per-Stage Event Localization Accuracy Across GolfDB (6-Event) and FullRes-Golf23 (P1–P10)",
            fontsize=12.2,
            fontweight="bold",
            y=0.975,
        )
        fig.text(
            0.015,
            0.012,
            "Note: Failed runs remain in PCE denominators. GolfDB P1 offset (+14.0f median) reflects both GT early-address selection (51.3%) and RTMW late-trigger (48.7%) in 18-clip blind audit.\n"
            "FullRes-Golf23 panel uses provisional single-annotator blind GT (annotator_B pending) on downloaded retrospective clips (dev_reviewed=8, unreviewed=13; 003/009 excluded as absent).",
            fontsize=8.2,
            color="#4B5563",
        )
    else:
        fig, ax = plt.subplots(figsize=(13.6, 4.4))
        im = _draw_heatmap_panel(
            ax,
            mat_a,
            med_a,
            cols_a,
            cmap,
            "Per-Stage Event Localization Accuracy (Macro PCE@2, GolfDB official_1, n=350 swings)",
        )
        cbar = fig.colorbar(im, ax=ax, fraction=0.022, pad=0.02)
        cbar.set_label("Macro PCE@2 (%)", fontsize=9.5)
        fig.text(
            0.01,
            -0.05,
            "Note: Strategy B scope (GolfDB official_1, 144 source groups, zero-shot). Failed runs stay in PCE denominator. "
            "P1 reflects systematic offset (+14.0f median, 350/350 frame-aligned); All-6 primary, Dyn-5 supplementary.",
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

    fig = plt.figure(figsize=(15.6, 5.1))
    # Explicit axes positions equalize visual whitespace gaps across (a) <-> (b)-labels and (b)-box <-> (c)-ylabel
    ax1 = fig.add_axes([0.048, 0.16, 0.295, 0.72])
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
    ax1.set_ylim(0, 114)
    ax1.set_ylabel("Dynamic-5 Macro PCE@2 (%)")
    ax1.set_title("(a) Camera View Stratification (T4-A, Fixed ±2)", fontweight="bold", pad=10)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper right", frameon=True, framealpha=0.94, ncol=2, fontsize=7.4)
    ax1.text(
        0.015,
        0.97,
        "RTMW higher mean &\nunadjusted CI > 0 vs.\nGolfPose & BlazePose",
        transform=ax1.transAxes,
        va="top",
        fontsize=6.8,
        bbox=dict(boxstyle="round,pad=0.24", facecolor="#F0F9FF", edgecolor="#BAE6FD"),
    )

    # Panel (b): Core module ablation forest plot
    ax2 = fig.add_axes([0.490, 0.16, 0.265, 0.72])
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
        # Place labels on left for negative CIs so none cross x=0 dashed line
        if hi6 <= 0.0:
            ax2.text(lo6 - 0.06, i - 0.14, f"{d6:+.2f} pp", va="center", ha="right", fontsize=7.5, color="#075985")
        else:
            ax2.text(hi6 + 0.06, i - 0.14, f"{d6:+.2f} pp", va="center", ha="left", fontsize=7.5, color="#075985")

        if hi5 <= 0.0:
            ax2.text(lo5 - 0.06, i + 0.14, f"{d5:+.2f} pp", va="center", ha="right", fontsize=7.5, color="#065F46")
        else:
            ax2.text(hi5 + 0.06, i + 0.14, f"{d5:+.2f} pp", va="center", ha="left", fontsize=7.5, color="#065F46")

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([lbl for _, lbl in ab_order], fontsize=9)
    ax2.invert_yaxis()
    ax2.set_xlim(-2.45, 1.85)
    ax2.set_xlabel("ΔPCE@2 vs. Full RTMW (pp, 95% CI)")
    ax2.set_title("(b) Controlled Ablation (T5-A, n=337)", fontweight="bold", pad=10)
    ax2.grid(axis="x", linestyle="--", alpha=0.35)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper right", frameon=True, framealpha=0.94, fontsize=7.8)

    # Panel (c): Triggered P7 Image-Correction Subset (T5-B, n=82)
    ax3 = fig.add_axes([0.845, 0.16, 0.140, 0.72])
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
        "Deployment Comparison — Accuracy vs. Cold E2E Latency (incl. process startup & render)",
        fontsize=12,
        fontweight="bold",
        y=1.01,
    )

    # Panel (a): GolfDB official_1
    markers = {"rtmw": "o", "golfpose": "o", "blazepose": "^", "yolo": "o"}
    ann_boxes = {
        "rtmw": (25.5, 76.5, "left"),
        "golfpose": (16.8, 41.5, "center"),
        "blazepose": (31.2, 36.5, "center"),
        "yolo": (18.2, 22.0, "center"),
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
        tx, ty, ha = ann_boxes[wf]
        extra = "\n(early-exit failures, not faster)" if wf == "yolo" else ""
        ax1.annotate(
            f"{WF_LABELS[wf]}\nDyn-5 {y_pct:.1f}% | All-6 {t2_all6[wf]:.1f}%\nComp. {comp_rate[wf]:.1f}%{extra}",
            xy=(med_s, y_pct),
            xytext=(tx, ty),
            ha=ha,
            va="center",
            fontsize=7.7,
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor=WF_COLORS[wf], alpha=0.92),
            arrowprops=dict(arrowstyle="-", color=WF_COLORS[wf], lw=0.8),
        )

    ax1.set_xlim(9.5, 39.5)
    ax1.set_ylim(0.0, 88.0)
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
            delta_ew = cuda_ew - cpu_ew
            ax2.text(
                mid_x,
                cpu_ew + (2.0 if wf == "golfpose" else -3.5),
                f"{spd:.1f}x faster\n(Δew {delta_ew:+.2f} pp)",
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


def _draw_case_frame(
    ax: plt.Axes,
    img: np.ndarray,
    title: str,
    subtitle: str = "",
    border_color: str = "#CBD5E1",
    lw: float = 1.4,
    badge: str = "",
    badge_color: str = "#DC2626",
) -> None:
    ax.imshow(img)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_edgecolor(border_color)
        sp.set_linewidth(lw)
    ax.set_title(title, fontsize=9.2, fontweight="bold", pad=4)
    if subtitle:
        ax.set_xlabel(subtitle, fontsize=7.8, labelpad=4, color="#1F2937")
    if badge:
        ax.text(
            0.5,
            0.06,
            badge,
            transform=ax.transAxes,
            ha="center",
            va="bottom",
            fontsize=7.6,
            fontweight="bold",
            color="white",
            bbox=dict(boxstyle="round,pad=0.22", facecolor=badge_color, edgecolor="none", alpha=0.90),
        )


def build_f4_qualitative_golfdb(golfdb_tables: Path, out_dir: Path) -> Path:
    """F4a: Qualitative case studies on GolfDB official_1 (Cases 1–4, deterministic selection rules)."""
    ev_rows = read_csv(golfdb_tables / "event_metrics.csv")
    man = {r["swing_id"]: r for r in read_csv(golfdb_tables / "manifest.frozen.csv")}
    runs = {(r["workflow_id"], r["swing_id"]): r for r in read_csv(golfdb_tables / "runs.csv")}
    gt_rows = read_csv(ROOT / "benchmarks" / "external_eval" / "data" / "golfdb" / "events_gt.csv")
    gt_frame = {(r["swing_id"], r["event"]): int(r["frame_lo"]) for r in gt_rows}

    by_sw: dict[str, dict[str, dict]] = defaultdict(lambda: defaultdict(dict))
    for r in ev_rows:
        by_sw[r["swing_id"]][r["workflow_id"]][r["event"]] = r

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

    assert all(runs[(w, "golfdb_644")]["semantic_status"] == "completed" for w in WF_ORDER)

    # Verify golfdb_823 no_image_p7_correction == f231 vs GT f235 from frozen T5_ablation_predictions.csv
    t5_pred_path = golfdb_tables / "T5_ablation_predictions.csv"
    if t5_pred_path.is_file():
        t5_823 = [
            r
            for r in read_csv(t5_pred_path)
            if r["workflow_id"] == "no_image_p7_correction"
            and r["swing_id"] == "golfdb_823"
            and r["event"] == "p7"
        ]
        assert t5_823 and int(float(t5_823[0]["predicted_frame"])) == 231
    assert gt_frame[("golfdb_823", "p7")] == 235

    fig, axes = plt.subplots(4, 4, figsize=(13.8, 12.6))
    fig.subplots_adjust(hspace=0.50, wspace=0.10, top=0.915, bottom=0.035, left=0.04, right=0.98)
    fig.suptitle(
        "Qualitative Case Studies on GolfDB official_1 (Deterministic Selection Rules)",
        fontsize=12.6,
        fontweight="bold",
        y=0.975,
    )

    row_titles = [
        "Case 1 — Clear Success: golfdb_644 (DTL, 302f) | Rule: All 4 completed, RTMW Dyn-5 max err ≤1f, closest to median length",
        "Case 2 — Image P7 Correction Win: golfdb_823 (Face-on) | Rule: First face-on swing in n=82 subset fixing ≥2f error to 0f",
        "Case 3 — Low-Res 160×160 Collapse Contrast: golfdb_1146 (Face-on) | Rule: First face-on YOLO skeleton_lost while RTMW max err ≤1f",
        "Case 4 — P1 Systematic Offset (Dual-Component): golfdb_1338 (DTL) | Rule: First swing with RTMW (P1_pred − P1_GT) == +14f (median) & Dyn-5 ≤1f",
    ]

    # Row 1: golfdb_644 [p2, p4, p5, p7]
    r1_evs = ("p2", "p4", "p5", "p7")
    r1_frames = [gt_frame[("golfdb_644", e)] for e in r1_evs]
    imgs1 = _extract_frames(_resolve_local_path(man["golfdb_644"]["path"]), r1_frames)
    for c, (ev, fr) in enumerate(zip(r1_evs, r1_frames)):
        _draw_case_frame(axes[0, c], imgs1[fr], f"GT {ev.upper()} = f{fr}", _pred_line("golfdb_644", ev), border_color="#0072B2", lw=1.6)

    # Row 2: golfdb_823 [231, 233, 235, 237]
    r2_frames = [231, 233, 235, 237]
    imgs2 = _extract_frames(_resolve_local_path(man["golfdb_823"]["path"]), r2_frames)
    r2_meta = [
        ("f231 (Kinematic P7: -4f)", "Without image P7 hint", "#DC2626", 2.4),
        ("f233 (-2f before Impact)", "Downswing approach", "#CBD5E1", 1.2),
        ("f235 (Full P7 & GT: 0f)", "tracked_clubhead_at_ball", "#059669", 2.6),
        ("f237 (+2f after Impact)", "Post-impact release", "#CBD5E1", 1.2),
    ]
    for c, (fr, (ttl, sub, bc, lw)) in enumerate(zip(r2_frames, r2_meta)):
        _draw_case_frame(axes[1, c], imgs2[fr], ttl, sub, border_color=bc, lw=lw)

    # Row 3: golfdb_1146 [p2, p4, p5, p7]
    r3_evs = ("p2", "p4", "p5", "p7")
    r3_frames = [gt_frame[("golfdb_1146", e)] for e in r3_evs]
    imgs3 = _extract_frames(_resolve_local_path(man["golfdb_1146"]["path"]), r3_frames)
    for c, (ev, fr) in enumerate(zip(r3_evs, r3_frames)):
        _draw_case_frame(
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
    imgs4 = _extract_frames(_resolve_local_path(man["golfdb_1338"]["path"]), r4_frames)
    r4_meta = [
        ("f156 (GT Address)", "Static setup posture", "#D97706", 2.2),
        ("f163 (+7f after GT P1)", "Still pre-takeaway", "#CBD5E1", 1.2),
        ("f170 (RTMW P1: +14f)", "Takeaway motion onset", "#0072B2", 2.4),
        ("f176 (GT P2 Toe-up)", "RTMW P2 = f176 (0f err)", "#059669", 2.0),
    ]
    for c, (fr, (ttl, sub, bc, lw)) in enumerate(zip(r4_frames, r4_meta)):
        _draw_case_frame(axes[3, c], imgs4[fr], ttl, sub, border_color=bc, lw=lw)

    for r_idx, r_title in enumerate(row_titles):
        pos = axes[r_idx, 0].get_position()
        fig.text(pos.x0, pos.y1 + 0.022, r_title, fontsize=9.6, fontweight="bold", color="#111827")

    _save_fig(fig, out_dir, "F4_qualitative_golfdb")
    return out_dir / "F4_qualitative_golfdb.png"


def build_f4_qualitative_fullres(
    golfswing_tables: Path,
    paper_v1_tables: Path,
    out_dir: Path,
) -> Path:
    """F4b_local: Qualitative case studies on full-resolution truncated & T6 gating clips (Cases 5–7)."""
    gs_man = {r["swing_id"]: r for r in read_csv(golfswing_tables / "manifest.frozen.csv")}
    pv1_man = {r["swing_id"]: r for r in read_csv(ROOT / "benchmarks" / "paper_v1" / "manifest.csv")}
    pv1_ev = read_csv(paper_v1_tables / "event_metrics_p1_p10.csv")
    pv1_runs = {(r["workflow_id"], r["swing_id"]): r for r in read_csv(paper_v1_tables / "runs.csv")}
    pv1_gt = {(r["swing_id"], r["event"]): r for r in read_csv(ROOT / "benchmarks" / "paper_v1" / "events_gt.csv")}
    pv1_by_sw: dict[str, dict[str, dict]] = defaultdict(lambda: defaultdict(dict))
    for r in pv1_ev:
        pv1_by_sw[r["swing_id"]][r["workflow_id"]][r["event"]] = r

    def _pv1_pred_line(sid: str, ev: str) -> str:
        g = pv1_gt[(sid, ev)]
        lo, hi = int(g["frame_lo"]), int(g["frame_hi"])
        parts = []
        for wf, short in (("rtmw", "R"), ("golfpose", "G"), ("blazepose", "B"), ("yolo", "Y")):
            if pv1_runs[(wf, sid)]["semantic_status"] != "completed":
                parts.append(f"{short}:FAIL")
            else:
                pf = int(float(pv1_by_sw[sid][wf][ev]["predicted_frame"]))
                err = int(max(lo - pf, 0, pf - hi))
                parts.append(f"{short}:{pf}({err}f)")
        return " ".join(parts)

    def _portrait_crop(im: np.ndarray) -> np.ndarray:
        h, w, _ = im.shape
        return im[int(h * 0.18) : int(h * 0.88), int(w * 0.05) : int(w * 0.95)]

    fig, axes = plt.subplots(3, 4, figsize=(13.8, 10.6))
    fig.subplots_adjust(hspace=0.46, wspace=0.10, top=0.89, bottom=0.04, left=0.04, right=0.98)
    fig.suptitle(
        "Qualitative Case Studies on Full-Resolution Truncated & T6 Gating Clips",
        fontsize=12.6,
        fontweight="bold",
        y=0.97,
    )

    row_titles = [
        "Case 5 — Truncated Clip Rejection: golfswing_S6_Swing_01 (Full-res 261f, complete_swing=false) | Rule: First truncated GolfSwing clip",
        "Case 6 — Full-Res P6–P9 + T6 Confirmed: local_1785648828688618000 (720×1280, unreviewed) | Rule: First unreviewed captured_candidate w/ 0f P6–P8",
        "Case 7 — Full-Res T6 Between-Frames Bracket: local_w06 (448×960, unreviewed) | Rule: First unreviewed between_frames w/ exact [35,36] coverage",
    ]

    # Row 1: golfswing_S6_Swing_01 [0, 86, 173, 260]
    r5_frames = [0, 86, 173, 260]
    imgs5 = _extract_frames(_resolve_local_path(gs_man["golfswing_S6_Swing_01"]["path"]), r5_frames)
    for c, fr in enumerate(r5_frames):
        im = imgs5[fr]
        h, w, _ = im.shape
        crop = im[int(h * 0.12) : int(h * 0.95), int(w * 0.28) : int(w * 0.72)]
        _draw_case_frame(
            axes[0, c],
            crop,
            f"Source Frame f{fr}",
            "Missing backswing → P1–P10 rejected" if c == 0 else "All 4 workflows: cli_failure (expected)",
            border_color="#DC2626",
            lw=1.8,
            badge="Rejected (truncated)" if c == 0 else "",
        )

    # Row 2: local_1785648828688618000_swing [p6=39, p7=41, p8=43, p9=45]
    sid6 = "local_1785648828688618000_swing"
    r6_evs = ("p6", "p7", "p8", "p9")
    r6_frames = [int(pv1_gt[(sid6, e)]["frame_lo"]) for e in r6_evs]
    imgs6 = _extract_frames(_resolve_local_path(pv1_man[sid6]["path"]), r6_frames)
    for c, (ev, fr) in enumerate(zip(r6_evs, r6_frames)):
        _draw_case_frame(
            axes[1, c],
            _portrait_crop(imgs6[fr]),
            f"GT {ev.upper()} = f{fr}",
            _pv1_pred_line(sid6, ev),
            border_color="#059669" if ev == "p7" else "#0072B2",
            lw=2.4 if ev == "p7" else 1.5,
            badge="T6: Confirmed (0f)" if ev == "p7" else "",
            badge_color="#059669",
        )

    # Row 3: local_w06 [f34 (P6), f35 (bf lo), f36 (bf hi), f38 (P8)]
    sid7 = "local_w06"
    r7_frames = [34, 35, 36, 38]
    imgs7 = _extract_frames(_resolve_local_path(pv1_man[sid7]["path"]), r7_frames)
    r7_meta = [
        ("f34 (GT P6 Pre-impact)", _pv1_pred_line(sid7, "p6"), "#0072B2", 1.5, "", "#DC2626"),
        ("f35 (Ball at rest, bf lo)", "RTMW T6: bracket [35,36]", "#D97706", 2.2, "Pre-impact (f35)", "#D97706"),
        ("f36 (Ball departed, bf hi)", "33.3 ms bracket | Covered=True", "#D97706", 2.2, "T6: Bracketed (Rejected)", "#0072B2"),
        ("f38 (GT P8 Release)", _pv1_pred_line(sid7, "p8"), "#0072B2", 1.5, "", "#DC2626"),
    ]
    for c, (fr, (ttl, sub, bc, lw, bdg, bcol)) in enumerate(zip(r7_frames, r7_meta)):
        _draw_case_frame(axes[2, c], _portrait_crop(imgs7[fr]), ttl, sub, border_color=bc, lw=lw, badge=bdg, badge_color=bcol)

    for r_idx, r_title in enumerate(row_titles):
        pos = axes[r_idx, 0].get_position()
        fig.text(pos.x0, pos.y1 + 0.024, r_title, fontsize=9.6, fontweight="bold", color="#111827")

    _save_fig(fig, out_dir, "F4_qualitative_fullres")
    return out_dir / "F4_qualitative_fullres.png"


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
        "Same-Frame 2D Keypoint Comparison at P7 Impact (GolfSwing S5_Swing, Frame 888, exported_tracked_2d)",
        fontsize=11.5,
        fontweight="bold",
        y=0.97,
    )

    v1_runs = {
        (r["workflow_id"], r["swing_id"]): r
        for r in read_csv(ROOT / "runs" / "external_eval" / "golfswing_v1" / "runs.csv")
    }

    for ax, wf in zip(axes, WF_ORDER):
        run = gs_runs[(wf, "golfswing_S5_Swing")]
        art = _resolve_local_path(run["output_path"])
        if not art.exists():
            art = _resolve_local_path(v1_runs[(wf, "golfswing_S5_Swing")]["output_path"])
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
            elif wf == "rtmw":
                ax.text(
                    0.5,
                    0.04,
                    "SwingTrace club: not detected (f888)",
                    transform=ax.transAxes,
                    ha="center",
                    va="bottom",
                    fontsize=7.2,
                    fontweight="bold",
                    color="white",
                    bbox=dict(boxstyle="round,pad=0.22", facecolor="#374151", edgecolor="none", alpha=0.85),
                    zorder=8,
                )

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
        plt.Line2D([0], [0], marker="s", color="#F97316", markerfacecolor="#F97316", markersize=6, label="Pred: hip_foot"),
        plt.Line2D([0], [0], marker="^", color="#22C55E", markerfacecolor="#22C55E", markersize=6, label="Exact club markers (GolfPose / YOLO)"),
        plt.Line2D([0], [0], marker="D", color="#EC4899", linestyle="--", markerfacecolor="#EC4899", markersize=6, label="SwingTrace box-center proxy (RTMW)"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=True, fontsize=8.3, bbox_to_anchor=(0.5, 0.02))

    _save_fig(fig, out_dir, "F4b_spatial_overlay")
    return out_dir / "F4b_spatial_overlay.png"


def build_f_causal_2x2_swap(golfdb_tables: Path, out_dir: Path) -> Path:
    """F-Causal: Fixed-downstream 2x2 Body x Club factorial swap on GolfDB official_1."""
    sum_rows = read_csv(golfdb_tables / "T_causal_2x2_summary.csv")
    ev_rows = read_csv(golfdb_tables / "T_causal_2x2_per_event.csv")
    ev_map = {(r["condition"], r["event"]): float(r["pce2"]) * 100.0 for r in ev_rows}

    cond_labels = {
        "rtmw_body__rtmw_club": "RTMW Body +\nSwingTrace Club",
        "rtmw_body__golfpose_club": "RTMW Body +\nGolfPose Club",
        "golfpose_body__rtmw_club": "GolfPose Body +\nSwingTrace Club",
        "golfpose_body__golfpose_club": "GolfPose Body +\nGolfPose Club",
        "yolo_body__golfpose_club": "YOLO Body +\nGolfPose Club",
    }
    cond_colors = {
        "rtmw_body__rtmw_club": "#0072B2",
        "rtmw_body__golfpose_club": "#56B4E9",
        "golfpose_body__rtmw_club": "#009E73",
        "golfpose_body__golfpose_club": "#66C2A5",
        "yolo_body__golfpose_club": "#D55E00",
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.2), gridspec_kw={"width_ratios": [1.15, 1.0], "wspace": 0.25})

    # Panel (a): Completion, Dyn-5 PCE@2, All-6 PCE@2 across 5 factorial conditions
    conds = [r["condition"] for r in sum_rows]
    x = np.arange(len(conds))
    w = 0.25
    comp = [float(r["completion_rate"]) * 100.0 for r in sum_rows]
    dyn5 = [float(r["dynamic5_pce2"]) * 100.0 for r in sum_rows]
    all6 = [float(r["all6_pce2"]) * 100.0 for r in sum_rows]

    b1 = ax1.bar(x - w, comp, width=w * 0.92, color="#CBD5E1", edgecolor="#64748B", linewidth=0.6, label="Completion Rate (%)")
    b2 = ax1.bar(x, dyn5, width=w * 0.92, color="#0072B2", edgecolor="white", linewidth=0.6, label="Dyn-5 PCE@2 (%)")
    b3 = ax1.bar(x + w, all6, width=w * 0.92, color="#009E73", edgecolor="white", linewidth=0.6, label="All-6 PCE@2 (%)")
    for bars in (b1, b2, b3):
        for b in bars:
            h = b.get_height()
            ax1.text(b.get_x() + b.get_width() / 2.0, h + 1.2, f"{h:.1f}", ha="center", va="bottom", fontsize=7.0, color="#1F2937")

    ax1.set_xticks(x)
    ax1.set_xticklabels([cond_labels[c] for c in conds], fontsize=8.0)
    ax1.set_ylim(0, 112)
    ax1.set_ylabel("Percentage (%)")
    ax1.set_title("(a) Fixed-Downstream 2×2 Swap Summary (n=350)", fontweight="bold", pad=10)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper right", frameon=True, framealpha=0.94, fontsize=7.8)

    # Panel (b): Per-event profile separating Body (P2-P5) vs Club (P7)
    evs = ("p2", "p3", "p4", "p5", "p7")
    ev_x = np.arange(len(evs))
    styles = {
        "rtmw_body__rtmw_club": ("-o", 2.2),
        "rtmw_body__golfpose_club": ("--s", 2.0),
        "golfpose_body__rtmw_club": ("-^", 1.8),
        "golfpose_body__golfpose_club": ("--D", 1.8),
    }
    for c, (fmt, lw) in styles.items():
        vals = [ev_map[(c, e)] for e in evs]
        ax2.plot(ev_x, vals, fmt, color=cond_colors[c], linewidth=lw, markersize=6, label=cond_labels[c].replace("\n", " "))

    ax2.annotate(
        "RTMW body drives P2–P5\n(+10.9 pp Dyn-5 w/ ST)",
        xy=(3.0, ev_map[("rtmw_body__rtmw_club", "p5")]),
        xytext=(3.35, 91.5),
        ha="center",
        fontsize=7.5,
        color="#0072B2",
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#F0F9FF", edgecolor="#BAE6FD"),
        arrowprops=dict(arrowstyle="->", color="#0072B2", lw=1.0),
    )
    ax2.annotate(
        "GolfPose club drives P7\n(80.0% vs 68.0% w/ RTMW body)",
        xy=(4.0, ev_map[("rtmw_body__golfpose_club", "p7")]),
        xytext=(3.05, 41.5),
        ha="center",
        fontsize=7.5,
        color="#0F766E",
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#ECFDF5", edgecolor="#A7F3D0"),
        arrowprops=dict(arrowstyle="->", color="#0F766E", lw=1.0, connectionstyle="arc3,rad=0.35"),
    )

    ax2.set_xticks(ev_x)
    ax2.set_xticklabels(["P2", "P3", "P4", "P5", "P7"], fontsize=9.5)
    ax2.set_xlim(-0.25, 4.60)
    ax2.set_ylim(34, 98)
    ax2.set_ylabel("Per-Event Macro PCE@2 (%)")
    ax2.set_title("(b) Causal Separation: Body (P2–P5) vs. Club (P7)", fontweight="bold", pad=10)
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=7.2)

    _save_fig(fig, out_dir, "F_causal_2x2_swap")
    return out_dir / "F_causal_2x2_swap.png"


def main() -> int:
    parser = argparse.ArgumentParser(description="Build F2/F2b/F3/F4/F4b/F_causal paper figures from frozen artifacts")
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
        "--paper-v1-tables",
        type=Path,
        default=ROOT / "runs" / "paper_v1_cuda_v1_tables",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "results" / "figures",
    )
    args = parser.parse_args()

    outputs = [
        build_f2_stage_heatmap(args.golfdb_tables, args.out_dir, args.paper_v1_tables),
        build_f2b_view_and_ablation(args.golfdb_tables, args.out_dir),
        build_f3_accuracy_latency(args.golfdb_tables, args.golfswing_tables, args.out_dir),
        build_f4_qualitative_golfdb(args.golfdb_tables, args.out_dir),
        build_f4b_spatial_overlay(args.golfswing_tables, args.out_dir),
    ]
    if (args.paper_v1_tables / "event_metrics_p1_p10.csv").is_file():
        outputs.append(build_f4_qualitative_fullres(args.golfswing_tables, args.paper_v1_tables, args.out_dir))
    if (args.golfdb_tables / "T_causal_2x2_summary.csv").is_file():
        outputs.append(build_f_causal_2x2_swap(args.golfdb_tables, args.out_dir))
    for p in outputs:
        print(f"Generated {p} (and .pdf)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
