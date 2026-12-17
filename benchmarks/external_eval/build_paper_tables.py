from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

from .prepare import EVENTS, ROOT, read_csv, write_csv
from .report_p0 import (
    DYNAMIC_EVENTS,
    _hit,
    _load_event_rows,
    _paired_ci_for,
    _summarize_subset,
)

WORKFLOW_ORDER = ("rtmw", "golfpose", "blazepose", "yolo")
VIEW_ORDER = ("down-the-line", "face-on", "other")
EVENT_ORDER = tuple(EVENTS.keys())  # ("p1", "p2", "p3", "p4", "p5", "p7")
EVENT_LABELS = {
    "p1": "P1 (Address)",
    "p2": "P2 (Toe-up)",
    "p3": "P3 (Mid-backswing)",
    "p4": "P4 (Top)",
    "p5": "P5 (Mid-downswing)",
    "p7": "P7 (Impact)",
}


def _pct(val: float | str | None, digits: int = 2) -> str:
    if val is None or val == "":
        return "—"
    return f"{float(val) * 100:.{digits}f}%"


def _pp(val: float | str | None, digits: int = 2, signed: bool = True) -> str:
    if val is None or val == "":
        return "—"
    v = float(val) * 100
    fmt = f"{v:+.{digits}f}" if signed else f"{v:.{digits}f}"
    return f"{fmt} pp"


def _num(val: float | str | None, digits: int = 1) -> str:
    if val is None or val == "":
        return "—"
    return f"{float(val):.{digits}f}"


def _ci_str(lo: float | str | None, hi: float | str | None, digits: int = 2) -> str:
    if lo is None or hi is None or lo == "" or hi == "":
        return "—"
    return f"[{float(lo) * 100:+.{digits}f}, {float(hi) * 100:+.{digits}f}] pp"


def compute_view_stratified_tables(
    golfdb_tables: Path,
    event_rows: list[dict],
) -> tuple[list[dict], list[dict]]:
    """Compute GolfDB view-stratified summary (T4-A) and per-view paired CIs."""
    manifest_rows = read_csv(golfdb_tables / "manifest.frozen.csv")
    view_by_swing = {r["swing_id"]: r["view"] for r in manifest_rows}
    view_counts = Counter(view_by_swing.values())
    assert len(manifest_rows) == 350, f"Expected 350 frozen swings, got {len(manifest_rows)}"
    assert sum(view_counts.values()) == 350
    assert view_counts == {"down-the-line": 149, "face-on": 114, "other": 87}, (
        f"Unexpected view counts: {dict(view_counts)}"
    )

    runs_rows = read_csv(golfdb_tables / "runs.csv")
    completed_map = {
        (r["workflow_id"], r["swing_id"]): (r["semantic_status"] == "completed")
        for r in runs_rows
    }

    rows_by_view: dict[str, list[dict]] = defaultdict(list)
    for r in event_rows:
        rows_by_view[view_by_swing[r["swing_id"]]].append(r)

    view_rows: list[dict] = []
    for view in VIEW_ORDER:
        v_rows = rows_by_view[view]
        v_swings = {r["swing_id"] for r in v_rows}
        v_groups = {r["source_group"] for r in v_rows}
        for wf in WORKFLOW_ORDER:
            wf_all6 = [r for r in v_rows if r["workflow_id"] == wf]
            wf_dyn5 = [r for r in wf_all6 if r["event"] in DYNAMIC_EVENTS]
            n_comp = sum(1 for sid in v_swings if completed_map.get((wf, sid), False))

            s6_p1 = _summarize_subset(wf_all6, 1, EVENT_ORDER)
            s6_p2 = _summarize_subset(wf_all6, 2, EVENT_ORDER)
            s6_off = _summarize_subset(wf_all6, "official", EVENT_ORDER)
            s5_p1 = _summarize_subset(wf_dyn5, 1, DYNAMIC_EVENTS)
            s5_p2 = _summarize_subset(wf_dyn5, 2, DYNAMIC_EVENTS)
            s5_off = _summarize_subset(wf_dyn5, "official", DYNAMIC_EVENTS)

            view_rows.append(
                {
                    "view": view,
                    "workflow_id": wf,
                    "n_swings": len(v_swings),
                    "n_groups": len(v_groups),
                    "completion_rate": n_comp / len(v_swings),
                    "all6_pce1": s6_p1["macro"],
                    "all6_pce2": s6_p2["macro"],
                    "all6_official": s6_off["macro"],
                    "dynamic5_pce1": s5_p1["macro"],
                    "dynamic5_pce2": s5_p2["macro"],
                    "dynamic5_official": s5_off["macro"],
                    "dynamic5_valid_seq_rate_pce2": s5_p2["valid_sequence_rate"],
                    "dynamic5_median_error": s5_p2["median_error"],
                    "dynamic5_p90_error": s5_p2["p90_error"],
                }
            )

    view_ci_rows: list[dict] = []
    for view in VIEW_ORDER:
        v_rows = rows_by_view[view]
        for ev_set_name, ev_tuple in (("all_6_events", EVENT_ORDER), ("dynamic_5_events", DYNAMIC_EVENTS)):
            sub = [r for r in v_rows if r["event"] in ev_tuple]
            for proto, thresh in (("fixed_2", 2), ("golfdb_six_official_tolerance", "official")):
                for wf, base in (("rtmw", "golfpose"), ("rtmw", "blazepose")):
                    res = _paired_ci_for(sub, wf, base, thresh)
                    view_ci_rows.append(
                        {
                            "view": view,
                            "event_set": ev_set_name,
                            "protocol": proto,
                            **res,
                        }
                    )

    write_csv(golfdb_tables / "T4_golfdb_view_stratified.csv", view_rows)
    write_csv(golfdb_tables / "T4_golfdb_view_ci.csv", view_ci_rows)
    return view_rows, view_ci_rows


def compute_full_t3_rows(golfdb_tables: Path, event_rows: list[dict]) -> list[dict]:
    """Compute per-event PCE@1, PCE@2, official PCE, coverage, median/P90 and verify against T3_events.csv."""
    existing_t3 = {
        (r["workflow_id"], r["event"]): float(r["macro"])
        for r in read_csv(golfdb_tables / "T3_events.csv")
    }
    by_wf_ev: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in event_rows:
        by_wf_ev[(r["workflow_id"], r["event"])].append(r)

    out: list[dict] = []
    for wf in WORKFLOW_ORDER:
        for ev in EVENT_ORDER:
            sub = by_wf_ev[(wf, ev)]
            s1 = _summarize_subset(sub, 1, (ev,))
            s2 = _summarize_subset(sub, 2, (ev,))
            soff = _summarize_subset(sub, "official", (ev,))
            assert abs(s2["macro"] - existing_t3[(wf, ev)]) < 1e-9, (
                f"T3 mismatch for {(wf, ev)}: {s2['macro']} vs {existing_t3[(wf, ev)]}"
            )
            out.append(
                {
                    "workflow_id": wf,
                    "event": ev,
                    "n_swings": s2["n_swings"],
                    "pce1": s1["macro"],
                    "pce2": s2["macro"],
                    "official": soff["macro"],
                    "coverage": s2["coverage"],
                    "median_error": s2["median_error"],
                    "p90_error": s2["p90_error"],
                }
            )
    return out


def build_markdown(
    golfdb_tables: Path,
    golfswing_tables: Path,
    out_md: Path,
    view_rows: list[dict],
    view_ci_rows: list[dict],
    t3_rows: list[dict],
) -> None:
    """Render paper_results_tables.md strictly from frozen CSV artifacts."""
    t2_all = read_csv(golfdb_tables / "T2_events.csv")
    t2_ci = read_csv(golfdb_tables / "T2_strong_baselines_ci.csv")
    t2_dyn5 = read_csv(golfdb_tables / "T2_dynamic5_events.csv")
    p1_off = read_csv(golfdb_tables / "P1_semantic_offset_analysis.csv")
    t2_common_path = golfdb_tables / "T2_common_success_subsets.csv"
    t2_common_ci_path = golfdb_tables / "T2_common_success_ci.csv"
    t3_common_path = golfdb_tables / "T3_common_rtmw_golfpose_per_stage.csv"
    t2_common = read_csv(t2_common_path) if t2_common_path.is_file() else []
    t2_common_ci = read_csv(t2_common_ci_path) if t2_common_ci_path.is_file() else []
    t3_common = read_csv(t3_common_path) if t3_common_path.is_file() else []
    fail_rows = read_csv(golfdb_tables / "failure_cause_breakdown.csv")
    t5_rows = read_csv(golfdb_tables / "T5_ablations_summary.csv")
    t5_p7_sub = read_csv(golfdb_tables / "T5_p7_image_correction_subset.csv")
    t5_p7_brk_path = golfdb_tables / "T5_p7_change_breakdown.csv"
    t5_p7_brk = read_csv(t5_p7_brk_path) if t5_p7_brk_path.is_file() else []
    causal_sum_path = golfdb_tables / "T_causal_2x2_summary.csv"
    causal_ci_path = golfdb_tables / "T_causal_2x2_ci.csv"
    causal_ev_path = golfdb_tables / "T_causal_2x2_per_event.csv"
    causal_sum = read_csv(causal_sum_path) if causal_sum_path.is_file() else []
    causal_ci = read_csv(causal_ci_path) if causal_ci_path.is_file() else []
    causal_ev = read_csv(causal_ev_path) if causal_ev_path.is_file() else []
    sw_sum_path = golfdb_tables / "T_swingnet_golfdb_split1.csv"
    sw_ev_path = golfdb_tables / "T_swingnet_per_event.csv"
    sw_ci_path = golfdb_tables / "T_swingnet_vs_rtmw_ci.csv"
    sw_sum = read_csv(sw_sum_path) if sw_sum_path.is_file() else []
    sw_ev = read_csv(sw_ev_path) if sw_ev_path.is_file() else []
    sw_ci = read_csv(sw_ci_path) if sw_ci_path.is_file() else []
    sp_sub = read_csv(golfswing_tables / "spatial_subgroup_summary.csv")
    cpu_cuda = read_csv(golfswing_tables / "cpu_vs_cuda_comparison.csv")
    p1_blind_sum_path = golfdb_tables / "p1_audit" / "p1_blind_audit_summary.json"
    p1_blind_rec_path = golfdb_tables / "p1_audit" / "p1_blind_audit_reconciled.csv"
    p1_blind_summary = (
        json.loads(p1_blind_sum_path.read_text(encoding="utf-8"))
        if p1_blind_sum_path.is_file()
        else None
    )

    now_str = datetime.now().strftime("%Y-%m-%d %H:%M")

    def rel_link(p: Path) -> str:
        try:
            rel = Path("..") / p.resolve().relative_to(ROOT.resolve())
            return f"[{p.name}]({rel.as_posix()})"
        except ValueError:
            return f"[{p.name}]({p.as_posix()})"

    lines: list[str] = [
        "# 论文正式实验结果汇总表（Paper Results Tables）",
        "",
        f"自动生成时间：{now_str}  ",
        "生成脚本：[build_paper_tables.py](../benchmarks/external_eval/build_paper_tables.py)（全部数值直接读取自冻结 CSV，禁止手工改数）  ",
        "上位文档：[paper_outline.md](paper_outline.md) · [dataset description.md](dataset%20description.md) · [Log_2026-12-04.md](Log_2026-12-04.md)",
        "",
        "> [!IMPORTANT] 实验口径声明",
        "> 1. **GolfDB 策略 B 范围**：外部事件基准锁定为 **GolfDB `official_1`（n=350 段挥杆，144 个独立 `source_group`，zero-shot 无调参）**，暂不扩展 `official_2..4`。",
        "> 2. **统一硬件配置**：PyTorch 工作流（`rtmw`、`golfpose`、`yolo`）均运行于本地 **RTX 4080 `cuda_fp32`**；`blazepose`（MediaPipe）运行于 **`cpu_xnnpack`**。所有失败运行均保留在 PCE 分母中（缺失计错）。",
        "> 3. **空间坐标口径**：GolfSwing 空间精度基于各流程清理/跟踪后导出坐标 **`exported_tracked_2d`** 评估；自建全分辨率 **P1–P10 / T6** 待 P0-3 完成后回填。",
        "",
        "---",
        "",
        "## T1 数据集与评估规模总览",
        "",
        "| 数据集 / 资产 | 样本规模 | 独立分组 / 受试者 | 视角分布 | 覆盖事件 / 空间真值 | 当前状态 |",
        "|---|---|---|---|---|---|",
        "| **GolfDB `official_1`** | 350 段（98,956 帧） | 144 `source_group` / 95 球手 | DTL 149 / FO 114 / Other 87 | 6 事件（P1/P2/P3/P4/P5/P7） | **已完成（策略 B 冻结）** |",
        "| **GolfSwing S5/S6** | 5 序列（3,956 帧；完整挥杆 3 序列 + 截断 2 序列） | 2 名测试受试者（S5, S6） | 固定正面单视角 | 12 共同身体关节 + 杆身/颈部投影（47,472 关节样本/工作流） | **已完成（CUDA FP32 冻结）** |",
        "| **本地全分辨率视频池 (`paper_v1`)** | 23 唯一视频（21 完整挥杆 + 2 非典型负样本；`development_retrospective`） | 23 独立 `source_group` | DTL 16 / Oblique 5 / 无效 2 | 完整 **P1–P10** + **P7 可观测性（T6）** | **单人盲标暂冻（`annotator_B` 待补）** |",
        "",
        "---",
        "",
        "## T2-A 外部事件定位主对比（GolfDB `official_1`，全 6 事件 `P1/P2/P3/P4/P5/P7`，n=350 / 2,100 事件）",
        "",
        f"数据来源：{rel_link(golfdb_tables / 'T2_events.csv')}",
        "",
        "| Workflow | 设备 | 完成率 | PCE@1 ↑ | PCE@2 (Macro) ↑ | Official PCE ↑ | Median Error ↓ | P90 Error ↓ | 6-Event Valid Seq@2 ↑ |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]

    t2_by_wf_proto = {(r["workflow_id"], r["protocol"], r["includes_p7"]): r for r in t2_all}
    dev_label = {
        "rtmw": "`cuda_fp32`",
        "golfpose": "`cuda_fp32`",
        "blazepose": "`cpu_xnnpack`",
        "yolo": "`cuda_fp32`",
    }
    for wf in WORKFLOW_ORDER:
        r1 = t2_by_wf_proto[(wf, "fixed_1", "True")]
        r2 = t2_by_wf_proto[(wf, "fixed_2", "True")]
        ro = t2_by_wf_proto[(wf, "golfdb_six_official_tolerance", "True")]
        lines.append(
            f"| **{wf}** | {dev_label[wf]} | {_pct(r2['program_completion_rate'])} | "
            f"{_pct(r1['macro'])} | **{_pct(r2['macro'])}** | {_pct(ro['macro'])} | "
            f"{_num(r2['median_error'])} f | {_num(r2['p90_error'])} f | {_pct(r2['valid_sequence_rate'])} |"
        )

    lines += [
        "",
        "---",
        "",
        "## T2-B 强基线配对差异与未做多重比较校正的描述性 95% 置信区间（144 `source_group` 整群 Bootstrap，2,000 次）",
        "",
        f"数据来源：{rel_link(golfdb_tables / 'T2_strong_baselines_ci.csv')}",
        "",
        "| 事件集合 | 容差协议 | 配对比较 | 方法 PCE ↑ | 基线 PCE ↑ | 配对差值 $\\Delta$ ↑ | 95% CI |",
        "|---|---|---|---:|---:|---:|---|",
    ]

    ci_lookup = {
        (r["event_set"], r["protocol"], r["workflow_id"], r["baseline"]): r
        for r in t2_ci
    }
    for ev_set, ev_label in (("all_6_events", "全 6 事件 (n=2,100)"), ("dynamic_5_events", "5 动态事件 (n=1,750)")):
        for proto, p_label in (("fixed_2", "Fixed ±2"), ("golfdb_six_official_tolerance", "GolfDB Official")):
            for wf, base in (("rtmw", "golfpose"), ("rtmw", "blazepose"), ("rtmw", "yolo"), ("golfpose", "blazepose")):
                r = ci_lookup[(ev_set, proto, wf, base)]
                lines.append(
                    f"| {ev_label} | {p_label} | `{wf}` vs `{base}` | "
                    f"{_pct(r['workflow_pce'])} | {_pct(r['baseline_pce'])} | "
                    f"**{_pp(r['delta_pce'])}** | {_ci_str(r['ci95_low'], r['ci95_high'])} |"
                )

    lines += [
        "",
        "---",
        "",
        "## T2-C 5 动态事件补充分析（`P2/P3/P4/P5/P7`，n=1,750）与 P1 系统性偏移诊断",
        "",
        f"数据来源：{rel_link(golfdb_tables / 'T2_dynamic5_events.csv')} · {rel_link(golfdb_tables / 'P1_semantic_offset_analysis.csv')}",
        "",
        "### 5 动态事件补充对比（剔除存在显著系统性偏移的 P1；All-6 仍为主结果）",
        "",
        "| Workflow | PCE@1 ↑ | PCE@2 ↑ | Official PCE ↑ | Median / P90 Error ↓ | 5-Event Valid Seq@2 ↑ | $\\Delta$PCE@2 vs `golfpose` (95% CI) |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]

    dyn_lookup = {(r["workflow_id"], r["protocol"]): r for r in t2_dyn5}
    for wf in WORKFLOW_ORDER:
        d1 = dyn_lookup[(wf, "fixed_1")]
        d2 = dyn_lookup[(wf, "fixed_2")]
        do = dyn_lookup[(wf, "golfdb_six_official_tolerance")]
        ci_str = (
            "0.00 pp (ref)"
            if wf == "golfpose"
            else f"{_pp(d2['delta_vs_golfpose'])} {_ci_str(d2['ci95_low_vs_golfpose'], d2['ci95_high_vs_golfpose'])}"
        )
        lines.append(
            f"| **{wf}** | {_pct(d1['macro'])} | **{_pct(d2['macro'])}** | {_pct(do['macro'])} | "
            f"{_num(d2['median_error'])} / {_num(d2['p90_error'])} f | **{_pct(d2['valid_sequence_rate'])}** | {ci_str} |"
        )

    p1_heading = (
        "### P1 系统性偏移量化（`predicted_p1 - gt_p1`，已完成 18 例分层盲审归因）"
        if p1_blind_summary
        else "### P1 系统性偏移量化（`predicted_p1 - gt_p1`，成因待抽样盲审原片验证）"
    )
    lines += [
        "",
        p1_heading,
        "",
        "| Workflow | 有效 P1 数 | 有符号偏移中位数 (Q25, Q75) | 晚于 GT 比例 | 预测 `P2-P1` 中位间隔 (GT=23.0f) | 6-Event Valid Seq@2 $\\rightarrow$ 5-Event Valid Seq@2 |",
        "|---|---:|---|---:|---:|---|",
    ]
    p1_lookup = {r["workflow_id"]: r for r in p1_off}
    for wf in WORKFLOW_ORDER:
        r = p1_lookup[wf]
        lines.append(
            f"| **{wf}** | {r['n_valid_p1']} | {_num(r['signed_offset_median_frames'])} f "
            f"({_num(r['signed_offset_q25'])}, {_num(r['signed_offset_q75'])}) | "
            f"{_pct(r['pct_later_than_gt'])} | {_num(r['pred_p2_minus_p1_median_frames'])} f | "
            f"{_pct(r['all6_valid_seq_rate_pce2'])} $\\rightarrow$ **{_pct(r['dynamic5_valid_seq_rate_pce2'])}** |"
        )

    if p1_blind_summary:
        sem = p1_blind_summary["semantic_gap"]
        pos_dec = p1_blind_summary["positive_offset_decomposition"]
        lines += [
            "",
            "### P1 18 例分层盲审解盲双成分拆解（§5.2）",
            "",
            f"数据来源：{rel_link(p1_blind_rec_path)} · {rel_link(p1_blind_sum_path)}",
            "",
            f"- **核心拆解结论（n={p1_blind_summary['n_cases']}）**：**{sem['n_positive']}/{p1_blind_summary['n_cases']}（{_pct(sem['pct_positive'])}）** "
            f"存在正值标注语义差（`human_p1 - gt_p1` 中位数 **{_num(sem['median'], 1)} f**，Q25–Q75 `{_num(sem['q25'], 1)}–{_num(sem['q75'], 2)} f`，范围 `{sem['min']}..{sem['max']} f`，"
            f"人眼 vs GT PCE@2 仅 **{_pct(sem['pce2_human_vs_gt'])}**）；在 `rtmw_total_offset > 0` 的 **{pos_dec['n_positive_cases']} 例**（总偏移 `{pos_dec['total_offset_sum']} f`）中，"
            f"**{pos_dec['semantic_share_pct']:.2f}%**（`{pos_dec['semantic_gap_sum']} f`）来自标注语义差、**{pos_dec['algo_share_pct']:.2f}%**（`{pos_dec['rtmw_algo_err_sum']} f`）"
            f"来自算法晚触发；仅 **{p1_blind_summary['n_waggle_true']}/{p1_blind_summary['n_cases']}** 例存在 waggle。",
            "",
            "| 分层区间 (`rtmw_p1 - gt_p1`) | n | `gt_p2 - human_p1` 中位 ↓ | `semantic_gap` 中位 (`human-gt`) | `rtmw_algo_err` 中位 (`rtmw-human`) | `rtmw_total_offset` 中位 | 语义差 / 算法差合计占比 |",
            "|---|---:|---:|---:|---:|---:|---|",
        ]
        for b in p1_blind_summary["bins"]:
            share_txt = (
                f"{b['semantic_share_pct']:.2f}% / {b['algo_share_pct']:.2f}%"
                if b["semantic_share_pct"] is not None
                else "NA"
            )
            lines.append(
                f"| `{b['bin_desc']}` | {b['n']} | {_num(b['gt_p2_minus_human_p1_median'], 1)} f | "
                f"{_num(b['semantic_gap_median'], 1)} f | {_num(b['rtmw_algo_err_median'], 1)} f | "
                f"{_num(b['rtmw_total_offset_median'], 1)} f | {share_txt} |"
            )

        lines += [
            "",
            "| Workflow | 有效数 | vs `gt_p1` 中位 (Q25, Q75) | vs `gt_p1` PCE@2 | vs `human_p1` 中位 (Q25, Q75) | vs `human_p1` PCE@2 | 晚于 / 早于 `human_p1` |",
            "|---|---:|---|---:|---|---:|---|",
        ]
        for wf in ("rtmw", "golfpose", "blazepose"):
            vg = p1_blind_summary["workflows"][wf]["vs_gt_p1"]
            vh = p1_blind_summary["workflows"][wf]["vs_human_p1"]
            lines.append(
                f"| **{wf}** | {vh['n_valid']} | {_num(vg['median'], 1)} f ({_num(vg['q25'], 1)}, {_num(vg['q75'], 2)}) | "
                f"{_pct(vg['pce2_rate'])} ({vg['pce2_count']}/{vg['n_valid']}) | "
                f"{_num(vh['median'], 1)} f ({_num(vh['q25'], 1)}, {_num(vh['q75'], 2)}) | "
                f"**{_pct(vh['pce2_rate'])}** ({vh['pce2_count']}/{vh['n_valid']}) | {vh['n_late']} / {vh['n_early']} |"
            )

    if t2_common and t2_common_ci:
        lines += [
            "",
            "---",
            "",
            "## T2-D 全样本 vs 共同成功子集对比（区分完成率优势与共同成功段纯定位精度）",
            "",
            f"数据来源：{rel_link(t2_common_path)} · {rel_link(t2_common_ci_path)}"
            + (f" · {rel_link(t3_common_path)}" if t3_common else ""),
            "",
            "| 子集口径 | 样本 / 组数 | 事件集合 | 配对比较 | 方法 PCE@2 ↑ | 基线 PCE@2 ↑ | $\\Delta$PCE@2 (描述性 95% CI) |",
            "|---|---|---|---|---:|---:|---|",
        ]
        for r in t2_common_ci:
            if r["protocol"] != "fixed_2" or r["subset_id"] not in (
                "full_planned",
                "pair_rtmw_golfpose",
                "common_3_strong",
                "common_4_all",
                "pair_rtmw_blazepose",
            ):
                continue
            if r["subset_id"] == "common_3_strong" and r["workflow_id"] == "golfpose":
                continue
            if r["subset_id"] == "common_4_all" and r["workflow_id"] == "golfpose":
                continue
            ev_lbl = "全 6 事件" if r["event_set"] == "all_6_events" else "5 动态事件"
            lines.append(
                f"| `{r['subset_id']}` | {r['n_swings']} / {r['n_groups']} | {ev_lbl} | `{r['workflow_id']}` vs `{r['baseline']}` | "
                f"{_pct(r['workflow_pce'])} | {_pct(r['baseline_pce'])} | "
                f"**{_pp(r['delta_pce'])}** {_ci_str(r['ci95_low'], r['ci95_high'])} |"
            )

        if t3_common:
            lines += [
                "",
                "### `rtmw` vs `golfpose` 共同成功子集逐阶段拆解（`pair_rtmw_golfpose`，n=301 / 137 组）",
                "",
                "| 事件 | `rtmw` PCE@2 ↑ | `golfpose` PCE@2 ↑ | `rtmw` Official ↑ | `golfpose` Official ↑ | $\\Delta$PCE@2 (`rtmw` - `golfpose`) | 描述性 95% CI |",
                "|---|---:|---:|---:|---:|---:|---|",
            ]
            t3c_by_ev = {r["event"]: r for r in t3_common if r["workflow_id"] == "rtmw"}
            t3c_gp = {r["event"]: r for r in t3_common if r["workflow_id"] == "golfpose"}
            for ev in EVENT_ORDER:
                rr = t3c_by_ev[ev]
                rg = t3c_gp[ev]
                lines.append(
                    f"| {EVENT_LABELS[ev]} | {_pct(rr['pce2'])} | {_pct(rg['pce2'])} | "
                    f"{_pct(rr['official_pce'])} | {_pct(rg['official_pce'])} | "
                    f"**{_pp(rr['delta_pce2_rtmw_minus_golfpose'])}** | {_ci_str(rr['ci95_low_pce2'], rr['ci95_high_pce2'])} |"
                )

    lines += [
        "",
        "---",
        "",
        "## T3 分阶段事件定位明细（GolfDB `official_1`，n=350/事件）",
        "",
        f"数据来源：{rel_link(golfdb_tables / 'T3_events.csv')} & `event_metrics.csv` 核对一致",
        "",
        "| 事件 | Workflow | Coverage ↑ | PCE@1 ↑ | PCE@2 ↑ | Official PCE ↑ | Median / P90 Error ↓ |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    t3_lookup = {(r["workflow_id"], r["event"]): r for r in t3_rows}
    for ev in EVENT_ORDER:
        for wf in WORKFLOW_ORDER:
            r = t3_lookup[(wf, ev)]
            lines.append(
                f"| {EVENT_LABELS[ev]} | `{wf}` | {_pct(r['coverage'])} | "
                f"{_pct(r['pce1'])} | **{_pct(r['pce2'])}** | {_pct(r['official'])} | "
                f"{_num(r['median_error'])} / {_num(r['p90_error'])} f |"
            )

    lines += [
        "",
        "---",
        "",
        "## T4-A GolfDB 自然视角分层表现（RQ3）",
        "",
        f"数据来源：{rel_link(golfdb_tables / 'T4_golfdb_view_stratified.csv')} · {rel_link(golfdb_tables / 'T4_golfdb_view_ci.csv')}",
        "",
        "| 视角 | 样本数 / 来源组 | Workflow | 完成率 | 全 6 事件 PCE@2 ↑ | 5 动态事件 PCE@2 ↑ | 5 动态事件 Official ↑ | 5-Event Valid Seq@2 ↑ |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for r in view_rows:
        lines.append(
            f"| `{r['view']}` | {r['n_swings']} / {r['n_groups']} | `{r['workflow_id']}` | "
            f"{_pct(r['completion_rate'])} | {_pct(r['all6_pce2'])} | **{_pct(r['dynamic5_pce2'])}** | "
            f"{_pct(r['dynamic5_official'])} | {_pct(r['dynamic5_valid_seq_rate_pce2'])} |"
        )

    lines += [
        "",
        "### 逐视角强基线配对描述性 95% CI（Fixed ±2，未做多重比较校正）",
        "",
        "| 视角 | 事件集合 | 配对比较 | $\\Delta$PCE@2 | 95% CI |",
        "|---|---|---|---:|---|",
    ]
    for r in view_ci_rows:
        if r["protocol"] != "fixed_2":
            continue
        ev_label = "全 6 事件" if r["event_set"] == "all_6_events" else "5 动态事件"
        lines.append(
            f"| `{r['view']}` | {ev_label} | `{r['workflow_id']}` vs `{r['baseline']}` | "
            f"**{_pp(r['delta_pce'])}** | {_ci_str(r['ci95_low'], r['ci95_high'])} |"
        )

    lines += [
        "",
        "---",
        "",
        "## T4-B 日志实证失败原因分类（RQ3 鲁棒性与低分辨率崩塌分析，n=350/工作流）",
        "",
        f"数据来源：{rel_link(golfdb_tables / 'failure_cause_breakdown.csv')}",
        "",
        "| Workflow | 完成 / 计划 | 失败数 | 失败原因（日志实证） | 次数 | 占计划比例 | 占失败比例 |",
        "|---|---:|---:|---|---:|---:|---:|",
    ]
    for r in fail_rows:
        lines.append(
            f"| `{r['workflow_id']}` | {r['completed']} / {r['total_planned']} | {r['failed']} | "
            f"`{r['failure_cause']}` | {r['count']} | {_pct(r['pct_of_planned'])} | {_pct(r['pct_of_failed'])} |"
        )

    lines += [
        "",
        "---",
        "",
        "## T5 核心模块消融实验（RQ2，RTMW on GolfDB `official_1`，n=337 完成 / 350 总计）",
        "",
        f"数据来源：{rel_link(golfdb_tables / 'T5_ablations_summary.csv')} · {rel_link(golfdb_tables / 'T5_p7_image_correction_subset.csv')}",
        "",
        "### T5-A 全集受控消融对照（`full_replay == full` 零帧差验证）",
        "",
        "| 消融配置 | All-6 PCE@2 ↑ | $\\Delta$All-6 vs Full (95% CI) | Dynamic-5 PCE@2 ↑ | $\\Delta$Dyn-5 vs Full (95% CI) | Dyn-5 Valid Seq ↑ | P7 PCE@2 ↑ | P90 Error ↓ |",
        "|---|---:|---|---:|---|---:|---:|---:|",
    ]
    for r in t5_rows:
        d6 = (
            "0.00 pp (ref)"
            if r["variant"] in ("full", "full_replay")
            else f"{_pp(r['all6_delta_pce2_vs_full'])} {_ci_str(r['all6_ci95_low'], r['all6_ci95_high'])}"
        )
        d5 = (
            "0.00 pp (ref)"
            if r["variant"] in ("full", "full_replay")
            else f"{_pp(r['dynamic5_delta_pce2_vs_full'])} {_ci_str(r['dynamic5_ci95_low'], r['dynamic5_ci95_high'])}"
        )
        lines.append(
            f"| `{r['variant']}` | {_pct(r['all6_pce2'])} | {d6} | {_pct(r['dynamic5_pce2'])} | {d5} | "
            f"{_pct(r['dynamic5_valid_seq_rate'])} | {_pct(r['p7_pce2'])} | {_num(r['p90_error'])} f |"
        )

    lines += [
        "",
        "### T5-B 触发图像级 P7 修正子集专项对比（n=82 触发样本，其中 60 例改变 P7 帧号）",
        "",
        "| 配置 | 子集样本数 | P7 PCE@1 ↑ | P7 PCE@2 ↑ | P7 Official PCE ↑ | P7 Median / P90 Error ↓ | All-6 PCE@2 ↑ |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in t5_p7_sub:
        lines.append(
            f"| `{r['variant']}` | {r['n_subset_swings']} | **{_pct(r['p7_pce1'])}** | **{_pct(r['p7_pce2'])}** | "
            f"{_pct(r['p7_official'])} | {_num(r['p7_median_error'])} / {_num(r['p7_p90_error'])} f | {_pct(r['all6_pce2'])} |"
        )

    if t5_p7_brk:
        lines += [
            "",
            "### T5-C 图像级 P7 修正逐例改善 / 恶化 / 不变拆解",
            "",
            f"数据来源：{rel_link(t5_p7_brk_path)}",
            "",
            "| 统计范围 | 样本数 | 改帧 / 未改帧 | 改善例数 | 恶化例数 | 同误差改帧 | PCE@1 净增 (得/失) | PCE@2 净增 (得/失) | 均值 / 中位误差变化 |",
            "|---|---:|---|---:|---:|---:|---|---|---|",
        ]
        for r in t5_p7_brk:
            net1 = int(r["gained_pce1"]) - int(r["lost_pce1"])
            net2 = int(r["gained_pce2"]) - int(r["lost_pce2"])
            lines.append(
                f"| `{r['scope']}` | {r['n_swings']} | {r['n_frame_changed']} / {r['n_frame_unchanged']} | "
                f"**{r['improved_count']}** | {r['worsened_count']} | {r['changed_same_error_count']} | "
                f"**{net1:+d}** (+{r['gained_pce1']}/-{r['lost_pce1']}) | "
                f"**{net2:+d}** (+{r['gained_pce2']}/-{r['lost_pce2']}) | "
                f"{_num(r['mean_error_delta'], 2)} / {_num(r['median_error_delta'], 1)} f |"
            )

    if causal_sum and causal_ci:
        lines += [
            "",
            "---",
            "",
            "## T-Causal 固定下游 2×2 因果因子替换实验（RQ4，GolfDB `official_1`，n=350）",
            "",
            f"数据来源：{rel_link(causal_sum_path)} · {rel_link(causal_ci_path)} · {rel_link(causal_ev_path)}",
            "",
            "> [!NOTE] 实验设计",
            "> 固定完全相同的下游管道（`smooth_keypoints` + `detect_refined_phases(..., impact_hint=None)` + 骨架质量门控 + CUDA MixSTE 17+2 + `refine_club_3d` + `select_positions`），仅交叉替换保存的 2D 人体（`0..16`）与 2D 球杆（`17..18`）输入，以因果隔离人体与球杆各自贡献。",
            "",
            "| 条件（Body × Club） | 完成 / 350 | 完成率 | All-6 PCE@2 ↑ | All-6 Official ↑ | Dyn-5 PCE@2 ↑ | Dyn-5 Official ↑ | Dyn-5 Valid Seq@2 ↑ | P7 PCE@2 ↑ |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        p7_by_cond = {r["condition"]: r for r in causal_ev if r["event"] == "p7"}
        for r in causal_sum:
            p7r = p7_by_cond.get(r["condition"], {})
            lines.append(
                f"| `{r['condition']}` | {r['n_completed']} / {r['n_total']} | {_pct(r['completion_rate'])} | "
                f"{_pct(r['all6_pce2'])} | {_pct(r['all6_official'])} | **{_pct(r['dynamic5_pce2'])}** | "
                f"{_pct(r['dynamic5_official'])} | {_pct(r['dynamic5_valid_seq_rate'])} | {_pct(p7r.get('pce2'))} |"
            )
        lines += [
            "",
            "### 因果主效应与描述性 95% CI（Fixed ±2，144 来源组整群 Bootstrap）",
            "",
            "| 因果效应对比 | 事件集合 | $\\Delta$PCE@2 | 95% CI |",
            "|---|---|---:|---|",
        ]
        for r in causal_ci:
            if r["protocol"] != "fixed_2":
                continue
            ev_lbl = "全 6 事件" if r["event_set"] == "all_6_events" else "5 动态事件"
            lines.append(
                f"| {r['comparison_label']} | {ev_lbl} | **{_pp(r['delta_pce'])}** | {_ci_str(r['ci95_low'], r['ci95_high'])} |"
            )

    if sw_sum and sw_ci:
        lines += [
            "",
            "---",
            "",
            "## T-SwingNet 任务匹配有监督基线对照（RQ1，GolfDB `official_1`，n=350）",
            "",
            f"数据来源：{rel_link(sw_sum_path)} · {rel_link(sw_ev_path)} · {rel_link(sw_ci_path)}",
            "",
            "> [!NOTE] 训练口径区分",
            "> `swingnet_split1_sup`（官方 `swingnet_1800.pth.tar`）在 GolfDB splits 2–4（n=1,050）上**有监督训练**，在 `official_1` 复现官方 8 事件 PCE = **71.50%（2002/2800）**；其不输出 2D/3D 骨架、P6/P8/P9/P10 与 T6 门控。`rtmw` 为完全 **zero-shot** 骨架融合流程。",
            "",
            "| 事件集合 | 容差协议 | `SwingNet` (In-domain Sup.) | `RTMW` (Zero-shot) | $\\Delta$ (`RTMW` − `SwingNet`) | 描述性 95% CI |",
            "|---|---|---:|---:|---:|---|",
        ]
        sw_map = {(r["event_set"], r["protocol"]): r for r in sw_sum}
        for r in sw_ci:
            ev_lbl = "全 6 事件" if r["event_set"] == "all_6_events" else "5 动态事件"
            p_lbl = {"fixed_1": "Fixed ±1", "fixed_2": "Fixed ±2", "golfdb_six_official_tolerance": "GolfDB Official"}[r["protocol"]]
            lines.append(
                f"| {ev_lbl} | {p_lbl} | {_pct(r['baseline_pce'])} | {_pct(r['workflow_pce'])} | "
                f"**{_pp(r['delta_pce'])}** | {_ci_str(r['ci95_low'], r['ci95_high'])} |"
            )
        lines += [
            "",
            "### `SwingNet` vs `RTMW` 逐事件对比（Fixed ±2 / Official）",
            "",
            "| 事件 | `SwingNet` PCE@2 | `RTMW` PCE@2 | `SwingNet` Official | `RTMW` Official |",
            "|---|---:|---:|---:|---:|",
        ]
        sw_ev_map = {r["event"]: r for r in sw_ev}
        for ev in EVENT_ORDER:
            sr = sw_ev_map[ev]
            rr = t3_lookup[("rtmw", ev)]
            lines.append(
                f"| {EVENT_LABELS[ev]} | {_pct(sr['pce2'])} | {_pct(rr['pce2'])} | {_pct(sr['official'])} | {_pct(rr['official'])} |"
            )

    lines += [
        "",
        "---",
        "",
        "## Spatial 辅助空间定位机制表（GolfSwing S5/S6 CUDA FP32，5 序列 / 3,956 帧，`exported_tracked_2d` 口径）",
        "",
        f"数据来源：{rel_link(golfswing_tables / 'spatial_subgroup_summary.csv')} · {rel_link(golfswing_tables / 'cpu_vs_cuda_comparison.csv')}",
        "",
        "### Spatial-A 分组关节与球杆定位精度（RQ4）",
        "",
        "| Workflow | 关节子集 | 可评价样本 | 预测可用率 | PCK@0.10 ↑ | Median NME ↓ | Median Error (px) ↓ | Shaft Axis Median (°) ↓ |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in sp_sub:
        if r["subgroup"] == "club_shaft_hosel" and r["workflow_id"] == "rtmw":
            # SwingTrace box center proxy vs shaft/hosel endpoints; pck is blank
            pck_s = "—"
        else:
            pck_s = _pct(r["pck_010_semantic"])
        lines.append(
            f"| `{r['workflow_id']}` | `{r['subgroup']}` | {r['n_evaluable']} | {_pct(r['availability'])} | "
            f"{pck_s} | {_num(r['median_nme'], 4)} | {_num(r['median_error_px'], 2)} | {_num(r['median_angle_deg'], 2)} |"
        )

    lines += [
        "",
        "### Spatial-B CPU vs CUDA FP32 数值等价性与端到端加速",
        "",
        "| Workflow | CPU 设备 | CUDA 设备 | CPU E2E (s) | CUDA E2E (s) | 加速比 | CPU→CUDA Body12 PCK@0.10 变化 |",
        "|---|---|---|---:|---:|---:|---|",
    ]
    for r in cpu_cuda:
        lines.append(
            f"| `{r['workflow_id']}` | `{r['cpu_devices']}` | `{r['cuda_devices']}` | "
            f"{_num(r['cpu_e2e_seconds'], 1)} | {_num(r['cuda_e2e_seconds'], 1)} | **{_num(r['speedup_x'], 2)}x** | "
            f"{_pct(r['cpu_body12_pck010'])} $\\rightarrow$ {_pct(r['cuda_body12_pck010'])} ({float(r['delta_pck010_pp']):+.3f} pp) |"
        )

    pv1_dir = ROOT / "runs" / "paper_v1_cuda_v1_tables"
    pv1_t2_path = pv1_dir / "T2_p1_p10_events.csv"
    if pv1_t2_path.is_file():
        pv1_t2 = read_csv(pv1_t2_path)
        pv1_ci = read_csv(pv1_dir / "T2_p1_p10_paired_ci.csv")
        pv1_t3 = read_csv(pv1_dir / "T3_p1_p10_per_stage.csv")
        pv1_t6 = read_csv(pv1_dir / "T6_impact_eligibility.csv")
        pv1_t5_path = pv1_dir / "T5_p1_p10_ablations_summary.csv"
        pv1_exp_path = pv1_dir / "T2_p1_p10_exposure_subgroup.csv"
        pv1_t5 = read_csv(pv1_t5_path) if pv1_t5_path.is_file() else []
        pv1_exp = read_csv(pv1_exp_path) if pv1_exp_path.is_file() else []

        lines += [
            "",
            "---",
            "",
            "## Paper-V1 本地全分辨率 P1–P10 与 T6 评测（`paper_v1_cuda_v1`，n=23 / 21 完整挥杆）",
            "",
            f"数据来源：{rel_link(pv1_t2_path)} · {rel_link(pv1_dir / 'T3_p1_p10_per_stage.csv')} · {rel_link(pv1_dir / 'T6_impact_eligibility.csv')}",
            "",
            "> [!NOTE] 口径说明（单人盲标暂冻）",
            "> 本节基于 `annotator_A` 独立盲标暂冻真值（`adjudicate.py --allow-single-annotator`；`annotator_B` 双盲仲裁待后续补齐）与 `development_retrospective` 回顾性视频池（`dev_reviewed=9`, `unreviewed=14`）。`003` 与 `009` 为非典型无效片段（GT 全事件 `absent`，不计入 PCE 分母，保留在 T6 `unobservable/absent` 拒绝率测试）。",
            "",
            "### Paper-V1 T2 全 10 事件主对比（`P1–P10`，n=21 完整挥杆 / 210 事件）",
            "",
            "| Workflow | 程序完成率 (23) | All-10 PCE@1 ↑ | All-10 PCE@2 ↑ | Dyn-9 PCE@2 ↑ | Median / P90 Error ↓ | 10-Event Valid Seq@2 ↑ | $\\Delta$All-10 PCE@2 vs `rtmw` (95% CI) |",
            "|---|---:|---:|---:|---:|---|---:|---|",
        ]
        pv1_t2_map = {(r["workflow_id"], r["event_set"], r["protocol"]): r for r in pv1_t2}
        pv1_ci_map = {(r["event_set"], r["protocol"], r["workflow_id"], r["baseline"]): r for r in pv1_ci}
        for wf in WORKFLOW_ORDER:
            a1 = pv1_t2_map[(wf, "all_10_events", "fixed_1")]
            a2 = pv1_t2_map[(wf, "all_10_events", "fixed_2")]
            d9 = pv1_t2_map[(wf, "dynamic_9_events", "fixed_2")]
            if wf == "rtmw":
                ci_txt = "0.00 pp (ref)"
            else:
                cr = pv1_ci_map[("all_10_events", "fixed_2", "rtmw", wf)]
                ci_txt = f"rtmw {_pp(cr['delta_pce'])} {_ci_str(cr['ci95_low'], cr['ci95_high'])}"
            lines.append(
                f"| **{wf}** | {_pct(a2['program_completion_rate'])} | {_pct(a1['macro'])} | **{_pct(a2['macro'])}** | "
                f"**{_pct(d9['macro'])}** | {_num(a2['median_error'])} / {_num(a2['p90_error'])} f | "
                f"{_pct(a2['valid_sequence_rate'])} | {ci_txt} |"
            )

        lines += [
            "",
            "### Paper-V1 T3 完整 P1–P10 逐阶段定位精度（PCE@2 / 中位误差，n=21）",
            "",
            "| 阶段 | `rtmw` PCE@2 | `golfpose` PCE@2 | `blazepose` PCE@2 | `yolo` PCE@2 |",
            "|---|---:|---:|---:|---:|",
        ]
        pv1_t3_map = {(r["workflow_id"], r["event"]): r for r in pv1_t3}
        ev10_labels = {
            "p1": "P1 (Address)", "p2": "P2 (Takeaway)", "p3": "P3 (Mid-backswing)", "p4": "P4 (Top)",
            "p5": "P5 (Mid-downswing)", "p6": "P6 (Pre-impact)", "p7": "P7 (Impact)", "p8": "P8 (Release)",
            "p9": "P9 (Mid-follow-through)", "p10": "P10 (Finish)",
        }
        for ev in ("p1", "p2", "p3", "p4", "p5", "p6", "p7", "p8", "p9", "p10"):
            cells = [
                f"{_pct(pv1_t3_map[(wf, ev)]['pce2'])} ({_num(pv1_t3_map[(wf, ev)]['median_error'])}f)"
                for wf in WORKFLOW_ORDER
            ]
            lines.append(f"| {ev10_labels[ev]} | " + " | ".join(cells) + " |")

        lines += [
            "",
            "### Paper-V1 T6 触球证据确认与评分资格门控（n=23：15 `captured` / 6 `between_frames` / 2 `absent`）",
            "",
            "| Workflow | Supported/Confirmed | Confirm Precision ↑ | Confirm Recall ↑ | Unsupported Confirm ↓ | Interval Coverage (6 bf) ↑ | Absent/Unobs 显式拒绝 ↑ | 运行失败 (`003/009`) |",
            "|---|---|---|---|---:|---:|---:|---:|",
        ]
        pv1_t6_map = {r["workflow_id"]: r for r in pv1_t6}
        for wf in WORKFLOW_ORDER:
            r = pv1_t6_map[wf]
            if r["confirmation_precision"] == "NA (unsupported)":
                lines.append(
                    f"| **{wf}** | NA (unsupported) | NA (unsupported) | NA (unsupported) | NA (unsupported) | NA (unsupported) | NA (unsupported) | NA (unsupported) |"
                )
            else:
                prec = "NA" if r["confirmation_precision"] == "NA" else _pct(r["confirmation_precision"])
                unsup = "NA" if r["unsupported_confirmation_rate"] == "NA" else _pct(r["unsupported_confirmation_rate"])
                lines.append(
                    f"| **{wf}** | {r['supported_over_confirmed']} | **{prec}** | {_pct(r['confirmation_recall_on_captured'])} | "
                    f"**{unsup}** | {_pct(r['interval_coverage'])} | {_pct(r['correct_rejection_on_unobservable_absent'])} | "
                    f"{r['unobservable_absent_runtime_failures']} |"
                )

        if pv1_t5:
            lines += [
                "",
                "### Paper-V1 T5 全 10 事件（含 P6/P8/P9/P10）RTMW 回放消融（n=21）",
                "",
                f"数据来源：{rel_link(pv1_t5_path)}",
                "",
                "| 消融变体 | All-10 PCE@2 ↑ | $\\Delta$All-10 vs `full` (95% CI) | Dyn-9 PCE@2 ↑ | P6 PCE@2 | P7 PCE@2 | P8 PCE@2 |",
                "|---|---:|---|---:|---:|---:|---:|",
            ]
            for r in pv1_t5:
                vname = r["variant"]
                ci_txt = "0.00 pp (ref)" if vname in ("full", "full_replay") else f"{_pp(r['all10_delta_pce2_vs_full'])} {_ci_str(r['all10_ci95_low'], r['all10_ci95_high'])}"
                lines.append(
                    f"| `{vname}` | {_pct(r['all10_pce2'])} | {ci_txt} | {_pct(r['dyn9_pce2'])} | "
                    f"{_pct(r['p6_pce2'])} | {_pct(r['p7_pce2'])} | {_pct(r['p8_pce2'])} |"
                )

        if pv1_exp:
            lines += [
                "",
                "### 开发暴露子组对照（`dev_reviewed` n=8 vs `unreviewed` n=13）",
                "",
                f"数据来源：{rel_link(pv1_exp_path)}",
                "",
                "| 开发暴露分组 | Workflow | n | All-10 PCE@2 ↑ | Dyn-9 PCE@2 ↑ | 覆盖率 | Median Error ↓ |",
                "|---|---|---:|---:|---:|---:|---:|",
            ]
            for r in pv1_exp:
                lines.append(
                    f"| `{r['development_exposure']}` | `{r['workflow_id']}` | {r['n_swings']} | "
                    f"{_pct(r['all10_pce2'])} | {_pct(r['dyn9_pce2'])} | {_pct(r['coverage'])} | {_num(r['median_error'])} f |"
                )

    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Build GolfDB T4 view tables and formal paper_results_tables.md")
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
        "--out-md",
        type=Path,
        default=ROOT / "results" / "paper_results_tables.md",
    )
    args = parser.parse_args()

    event_rows = _load_event_rows(args.golfdb_tables)
    view_rows, view_ci_rows = compute_view_stratified_tables(args.golfdb_tables, event_rows)
    t3_rows = compute_full_t3_rows(args.golfdb_tables, event_rows)
    build_markdown(args.golfdb_tables, args.golfswing_tables, args.out_md, view_rows, view_ci_rows, t3_rows)
    print(f"Wrote {args.golfdb_tables / 'T4_golfdb_view_stratified.csv'}")
    print(f"Wrote {args.golfdb_tables / 'T4_golfdb_view_ci.csv'}")
    print(f"Wrote {args.out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
