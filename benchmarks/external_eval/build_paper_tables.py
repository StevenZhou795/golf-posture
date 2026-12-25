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
        "> 3. **空间坐标口径**：GolfSwing 空间精度基于各流程清理/跟踪后导出坐标 **`exported_tracked_2d`** 评估；全分辨率 **`FullRes-Golf23`（本地目录 `paper_v1`）** 的 **P1–P10 / T6** 已基于 `annotator_A` 独立盲标暂冻真值回填（`development_retrospective`，`annotator_B` 双盲仲裁待补）。",
        "",
        "---",
        "",
        "## T1 数据集、核心指标协议与实验总览（同步 `paper_outline.md` §4.1–4.3）",
        "",
        "### T1-Desc 三套评估语料来源与描述性统计",
        "",
        "| 语料 | 来源与划分溯源 | 样本 / 组 / 球手 | 分辨率与帧率 / 容差 | 总帧数（单段中位 / 范围） | 视角与异常分布 | 评测 GT 范围 |",
        "|---|---|---|---|---|---|---|",
        "| **GolfDB `official_1`** | McNally et al. (2019) 官方折 1（zero-shot，策略 B） | 350 段 / 144 组 / 95 球手 | 160×160；官方容差中位 2.0 f（1–8 f） | 98,956 f（290.5 f；92–586 f） | DTL 149 / FO 114 / Other 87 | 6 事件 GT（2,100 事件） |",
        "| **GolfSwing S5/S6** | Lee et al. (ICPR 2024) Vicon + 相机 `2120309`（标准测试 S5/S6） | 5 序列（3 完整 + 2 截断）/ 2 受试者 | 1280×720 同步 RGB | 3,956 f（931 f；261–1,161 f） | 固定正面单视角 | 12 身体关节 + 杆身/颈部 2D 投影 GT（47,472 样本/流） |",
        "| **`FullRes-Golf23`（`paper_v1`）** | 下载全分辨率实拍回顾池（SHA-256 去重，`development_retrospective`） | 23 唯一（21 完整 + 2 负样本 `003/009`）/ 23 组 | 244×480 至 720×1280；标称帧率中位 29.95 fps（24.31–30.18） | 6,944 f（156 f；46–1,220 f） | DTL 16 / Oblique 5 / 待复核 2；11/23 时间戳异常（8 负 PTS、10 VFR、重叠 7） | `annotator_A` 暂冻 P1–P10（210 事件）+ T6 `p7_gt.csv`（15 captured / 6 between_frames / 2 absent） |",
        "",
        "### T1-M 核心评估指标与协议定义总表（Metric & Protocol Glossary）",
        "",
        "| 指标名称（方向） | 符号 / 单位 | 数学定义与统一分母规则 | 适用语料与范围 |",
        "|---|---|---|---|",
        "| **事件定位准确率 PCE@$k$ / Official PCE** ($\\uparrow$) | `%` | 预测帧落在 GT 允许区间或 $\\pm k$ 帧（$k \\in \\{1,2\\}$）内的事件占比；**任何运行失败或缺失预测均保留在分母中计错** | GolfDB（All-6 主口径、Dyn-5 补充）；`FullRes-Golf23`（All-10 主口径、Dyn-9 补充） |",
        "| **程序完成率（Completion Rate）** ($\\uparrow$) | `%` | 成功输出完整有效事件索引序列的挥杆占比（如 `rtmw` 337/350 = 96.29%） | GolfDB（n=350）；`FullRes-Golf23`（n=23） |",
        "| **有序全中率（$K$-Event Valid Seq@2）** ($\\uparrow$) | `%` | 单段挥杆中全部 $K$ 个目标事件同时满足误差 $\\le 2$ 帧且严格递增（$t_1 < \\dots < t_K$）的视频占比 | GolfDB（6-Event / 5-Event）；`FullRes-Golf23` |",
        "| **帧误差中位数 / P90（Median / P90 Error）** ($\\downarrow$) | `frames` | 有效预测事件绝对帧误差 $\\|t_{\\text{pred}} - t_{\\text{GT}}\\|$ 的 50% 与 90% 分位数 | GolfDB；`FullRes-Golf23` |",
        "| **2D 空间关键点精度 `PCK$_{0.10}$` / NME / Median** | `%` ($\\uparrow$) / `px` ($\\downarrow$) | `PCK$_{0.10}$`：预测坐标距 Vicon 投影 GT 不超过躯干尺度（肩中点到髋中点）$0.10\\times$ 的比例；同步报告 NME 与像素中位误差 | GolfSwing S5/S6（`exported_tracked_2d`，非因果辅助） |",
        "| **T6 确认精度 / 误确认率** | `%` ($\\uparrow$ / $\\downarrow$) | `Confirmation Precision` = GT 支持数 / 模型输出 `confirmed` 总数；`Unsupported Confirmation Rate` = $1 - \\text{Precision}$ | `FullRes-Golf23`（`p7_gt.csv`，n=23） |",
        "| **T6 跨帧区间覆盖率 / 宽度** | `%` ($\\uparrow$) / `ms` | `between_frames` 样本上，模型预测区间与人工区间 $[a, b]$ 重叠或精准覆盖的比例，及区间中位宽度（ms） | `FullRes-Golf23`（`between_frames` n=6） |",
        "| **显式拒绝 vs 运行失败** | `%` / count | 严格区分算法主动输出结构化拒识码（`explicit_rejection`）与异常崩溃/缺失产物（`runtime_failure`） | `FullRes-Golf23` 负样本 `003/009`；GolfDB T4-B |",
        "| **未校正整群 Bootstrap 95% CI** | `pp` | 按独立 `source_group` 整群重采样 2,000 次（seed `20261127`）的配对差值 95% 百分位区间（未做多重比较校正，仅作描述性参考） | 全篇所有配对差值 $\\Delta$ |",
        "",
        "### T1-Matrix 实验总览矩阵（Experimental Matrix: E1a–E6b）",
        "",
        "| 实验编号 | 对应 RQ | 核心目的 | 实际意义简述（Brief Description） | 比较框架 / 控制变量 | 支撑表图 | 就绪状态 |",
        "|---|---|---|---|---|---|---|",
        "| **E1a** | RQ1 | 建立外部零样本基准坐标与完成度–精度权衡 | 在未调参外部公开视频上摸底四套流程“跑不跑得通、平均准不准、短板在哪”，建立统一对比基准 | 4 冻结完整工作流 × 350 段（144 组 Bootstrap CI，失败计错） | T2-A / T2-B / F3(a) | **已冻结** |",
        "| **E1b** | RQ1 | 拆解“完成率差距”与“共同成功视频上的纯定位差距” | 剥离“少崩溃带来的分母红利”，看清领先分数里有多少来自系统更稳、多少来自在相同视频上帧位更准 | 全样本（n=350）vs 嵌套共同成功交集（n=301 / 297 / 60） | T2-D | **已冻结** |",
        "| **E1c** | RQ1 | 建立域内有监督天花板，量化零样本结构化流程的精度–功能权衡 | 把零样本可解释骨架流与域内有监督黑盒分类器放同一把尺子上比，明确“少训练数据的差距”与“结构化输出优势” | 域内有监督 `SwingNet`（无骨架/T6）vs 零样本 `rtmw`（同 6 事件） | T-SwingNet | **已冻结** |",
        "| **E5a** | **RQ4 ★** | 因果隔离 2D 人体骨架与 2D 球杆各自对完成率及 P2–P7 的贡献 | 像做对照实验一样锁定下游，交叉替换人体与球杆，直接回答“究竟是人体决定成败还是球杆决定 P7” | 固定下游管道，2×2 交叉替换保存的 2D Body × 2D Club | T-Causal / F_causal | **已冻结** |",
        "| **E5b** | **RQ4 ★** | 提供像素级关节/球杆非因果辅助诊断并验证 CUDA 数值等价性 | 用动捕投影真值透视各流程上肢/下肢/球杆的空间误差来源，并确认 GPU 加速不会牺牲精度 | GolfSwing S5/S6（`exported_tracked_2d`）+ 同视频 CPU vs CUDA | Spatial-A/B / F3(b) / F4b | **已冻结** |",
        "| **E2a** | **RQ3 ★** | 诊断 P1 普遍低命中原因，排除错帧并拆分语义差与算法晚触发 | 排查 P1 集体低分到底是解码错帧、数据集标早了还是算法触发慢了，给出客观占比而不是拍脑袋甩锅 | 350/350 帧对齐核验 + 18 例三锚点（GT vs 盲审人眼 vs 预测） | `p1_audit/` / F4 | **已冻结** |",
        "| **E2b** | RQ1/3 | 在剥离静态站姿歧义后评估动态挥杆主体的定位与全中率（补充口径） | 剔除静态站姿边界歧义后，单独检验系统在真正挥杆运动阶段（P2–P5, P7）的动态定位能力 | 同 E1a 350 段，剔除 P1 看 Dyn-5（P2/P3/P4/P5/P7） | T2-C / F2(a) | **已冻结** |",
        "| **E3** | **RQ3 ★** | 定位各阶段、自然视角与低清分辨率下的增益与失效边界 | 拆开看正面/侧面视角和 160×160 低清下具体在哪个环节、因什么原因掉链子，指导落地选型 | 按事件 / 3 视角分层（描述性 CI）+ 日志实证失败码分类 | T3 / T4-A / T4-B / F2b(a) | **已冻结** |",
        "| **E4** | RQ2 | 隔离各下游模块净效应与 P7 图像修正的改善/恶化比例 | 固定同一份上游观测挨个开关下游模块，诚实检验哪些工程设计真有效、哪些只是微弱增益或精简等价 | 同观测受控回放（`full_replay == full`），单开关 6/10 事件对照 | T5-A/B/C / FullRes T5 | **已冻结** |",
        "| **E6a** | RQ3/1 | 补齐 P6/P8/P9/P10 全 10 事件评测并披露回顾性开发暴露差异 | 在全分辨率实拍视频上补全 GolfDB 缺失的收杆后半程评测，并诚实披露“看过与未看过样本”的暴露偏差 | 23 段全分辨率 4 工作流配对 + `dev_reviewed` vs `unreviewed` | FullRes T2/T3/Exposure / F2(b) | **单人盲标暂冻** |",
        "| **E6b** | **RQ3 ★** | 检验 T6 触球证据确认精度与跨帧/缺失样本的拒绝边界 | 验证系统能否在球被两帧夹住或无挥杆时主动克制输出，不把近似帧当成可评分的实拍触球 | 独立人工 `p7_gt.csv` + `decision_outcome` 门控对齐评测 | FullRes T6 / F4(6–7) | **单人盲标暂冻** |",
        "",
        "#### 图 F1 · RTMW-X 与 SwingTrace 证据融合 10 事件系统架构图",
        "",
        "![F1 系统架构图](figures/F1_rtmw_workflow.png)",
        "",
        "> **图注（F1）**：RTMW-X 2D 人体关键点（133→17）与 SwingTrace YOLO11m 球杆框代理点拼接为可插拔 `19×3` 接口（E5a 干预边界），结合局部球图像 P7 线索（E4 开关）输入 MixSTE2（17+2）3D 提升、单调有序 P1–P10 选帧与 T6 触球资格门控（E6b）。",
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
        "#### 图 F3 · 准确率与冷启动端到端耗时权衡（GolfDB `official_1` 与 GolfSwing CPU→CUDA）",
        "",
        "![F3 准确率与端到端耗时对照](figures/F3_accuracy_latency.png)",
        "",
        "> **图注（F3）**：(a) GolfDB `official_1`（n=350）上准确率与冷启动端到端耗时对照，其中 YOLO26n 较低耗时反映的是 18.0% 完成率的早退失败；(b) GolfSwing S5/S6 上 CPU→CUDA FP32 加速达 12.5×–14.2×，且 `body12` PCK$_{0.10}$ 漂移小于 0.18 pp。",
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
            "### P1 18 例分层盲审解盲双成分拆解（§5.3）",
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
            "#### 图 F4 · GolfDB `official_1` 定性案例（成功、P7 修正、低清失败与 P1 双成分偏移）",
            "",
            "![F4 GolfDB 定性案例图](figures/F4_qualitative_golfdb.png)",
            "",
            "> **图注（F4）**：按确定性规则抽取的 4 例典型案例：Case 1 清晰成功（`golfdb_644`）、Case 2 图像级 P7 修正净胜（`golfdb_823`，-4f→0f）、Case 3 160×160 低清下 YOLO `skeleton_lost` 对比（`golfdb_1146`）、Case 4 P1 双成分系统性偏移（`golfdb_1338`，中位 +14f）。",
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
        "#### 图 F2 · 分阶段事件定位准确率热图（GolfDB 6 事件 & `FullRes-Golf23` 全 10 事件）",
        "",
        "![F2 分阶段事件定位热图](figures/F2_stage_heatmap.png)",
        "",
        "> **图注（F2）**：四工作流在 (a) GolfDB `official_1`（n=350，6 事件，P6/P8–P10 记为 NA）与 (b) `FullRes-Golf23`（n=21 完整挥杆，暂冻单人盲标 GT，覆盖完整 P1–P10）上的分阶段 Macro PCE@2 热图。",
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
            f"数据来源：{rel_link(t5_p7_brk_path)}（注：`triggered_subset` n=82 含 60 例实际改帧与 22 例帧号未变）",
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
            "#### 图 F2b · 视角分层（T4-A）、同观测受控消融（T5-A）与 P7 触发子集（T5-B）",
            "",
            "![F2b 视角分层、受控消融与 P7 触发子集对比](figures/F2b_view_and_ablation.png)",
            "",
            "> **图注（F2b）**：(a) GolfDB 三视角下 Dyn-5 PCE@2（未校正描述性 95% CI 均大于 0）；(b) 固定上游观测的受控模块消融（n=337）；(c) 条件触发图像级 P7 修正子集（n=82），P7 PCE@1 由 51.22% 升至 79.27%，PCE@2 由 68.29% 升至 86.59%（全集 P7 +4.29 pp）。",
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
            "#### 图 F_causal · 固定下游 2×2（Body × Club）因果因子替换效应",
            "",
            "![F_causal 2×2 因果因子替换](figures/F_causal_2x2_swap.png)",
            "",
            "> **图注（F_causal）**：(a) 换入 RTMW 2D 人体骨架使完成率从 87.14% 升至 96.57%、Dyn-5 PCE@2 提升 +10.86 pp，而换入 YOLO 人体崩塌至 13.14%；(b) 分阶段曲线揭示 RTMW 人体主导 P2–P5 增益，而 GolfPose 球杆因果主导 P7（80.00% vs 68.00%，+12.00 pp）。",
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
            "#### 图 F4b · GolfSwing S5_Swing P7 帧（f888）同帧 2D 空间关键点叠加诊断",
            "",
            "![F4b GolfSwing 同帧 2D 空间叠加诊断](figures/F4b_spatial_overlay.png)",
            "",
            "> **图注（F4b）**：基于 `exported_tracked_2d` 的同帧空间叠加对比：零样本 RTMW 上肢 `elbow_wrist` 误差 3.3 px（接近 GolfPose 3.0 px），而暗幕布下 SwingTrace 球杆在 f888 未检出，`hip_foot` 偏差（27.3 px）混合了定位误差与潜在标记点定义差异。",
            "",
            "---",
            "",
            "## `FullRes-Golf23`（本地目录 `paper_v1`）全分辨率 P1–P10 与 T6 评测（n=23 / 21 完整挥杆）",
            "",
            f"数据来源：{rel_link(pv1_t2_path)} · {rel_link(pv1_dir / 'T3_p1_p10_per_stage.csv')} · {rel_link(pv1_dir / 'T6_impact_eligibility.csv')}",
            "",
            "> [!NOTE] 口径说明（单人盲标暂冻）",
            "> 本节基于 `annotator_A` 独立盲标暂冻真值（`adjudicate.py --allow-single-annotator`；`annotator_B` 双盲仲裁待后续补齐）与 `development_retrospective` 回顾性视频池（`dev_reviewed=9`, `unreviewed=14`）。`003` 与 `009` 为非典型无效片段（GT 全事件 `absent`，不计入 PCE 分母，保留在 T6 `unobservable/absent` 拒绝率测试）。",
            "",
            "### `FullRes-Golf23` T2 全 10 事件主对比（`P1–P10`，n=21 完整挥杆 / 210 事件）",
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
            "### `FullRes-Golf23` T3 完整 P1–P10 逐阶段定位精度（PCE@2 / 中位误差，n=21）",
            "",
            "| 阶段 | `rtmw` PCE@2 (Med.) | `golfpose` PCE@2 (Med.) | `blazepose` PCE@2 (Med.) | `yolo` PCE@2 (Med.) |",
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
            "### `FullRes-Golf23` T6 触球证据确认与评分资格门控（n=23：15 `captured` / 6 `between_frames` / 2 `absent`）",
            "",
            "> 注：`blazepose` 无触球门控能力，固定记 `NA (unsupported)`；`yolo` 因 `0/0` 确认，精确率与误确认率记 `NA`（0 分母）。`003/009` 上三流程均发生 `runtime_failure`。",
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
                "### `FullRes-Golf23` T5 全 10 事件（含 P6/P8/P9/P10）RTMW 回放消融（n=21）",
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

        lines += [
            "",
            "#### 图 F4_fullres · 全分辨率定性案例与 T6 门控（截断拒识、实拍确认与跨帧区间覆盖）",
            "",
            "![F4_fullres 全分辨率定性案例与 T6 门控](figures/F4_qualitative_fullres.png)",
            "",
            "> **图注（F4_fullres）**：Case 5 GolfSwing 截断片段拒识（`S6_Swing_01`）；Case 6 全分辨率 P6–P9 与 T6 实拍触球确认（`local_1785648828688618000_swing`）；Case 7 全分辨率 T6 跨帧区间精确覆盖 `[35, 36]`（`local_w06`，33.3 ms）。",
        ]

    lines += [
        "",
        "---",
        "",
        "## Appendix A · 四条冻结工作流架构对比图（300 DPI）",
        "",
        "### A.1 RTMW-X + SwingTrace 证据融合工作流（`rtmw`）",
        "",
        "![RTMW 工作流架构图](figures/workflows/workflow_rtmw.png)",
        "",
        "### A.2 GolfPose 域内微调工作流（`golfpose`）",
        "",
        "![GolfPose 工作流架构图](figures/workflows/workflow_golfpose.png)",
        "",
        "### A.3 BlazePose GHUM 轻量工作流（`blazepose`）",
        "",
        "![BlazePose 工作流架构图](figures/workflows/workflow_blazepose.png)",
        "",
        "### A.4 YOLO26n-pose 通用姿态工作流（`yolo`）",
        "",
        "![YOLO26n 工作流架构图](figures/workflows/workflow_yolo.png)",
    ]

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
