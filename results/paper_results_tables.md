# 论文正式实验结果汇总表（Paper Results Tables）

自动生成时间：2026-12-16 15:26  
生成脚本：[build_paper_tables.py](../benchmarks/external_eval/build_paper_tables.py)（全部数值直接读取自冻结 CSV，禁止手工改数）  
上位文档：[paper_outline.md](paper_outline.md) · [dataset description.md](dataset%20description.md) · [Log_2026-12-04.md](Log_2026-12-04.md)

> [!IMPORTANT] 实验口径声明
> 1. **GolfDB 策略 B 范围**：外部事件基准锁定为 **GolfDB `official_1`（n=350 段挥杆，144 个独立 `source_group`，zero-shot 无调参）**，暂不扩展 `official_2..4`。
> 2. **统一硬件配置**：PyTorch 工作流（`rtmw`、`golfpose`、`yolo`）均运行于本地 **RTX 4080 `cuda_fp32`**；`blazepose`（MediaPipe）运行于 **`cpu_xnnpack`**。所有失败运行均保留在 PCE 分母中（缺失计错）。
> 3. **空间坐标口径**：GolfSwing 空间精度基于各流程清理/跟踪后导出坐标 **`exported_tracked_2d`** 评估；自建全分辨率 **P1–P10 / T6** 待 P0-3 完成后回填。

---

## T1 数据集与评估规模总览

| 数据集 / 资产 | 样本规模 | 独立分组 / 受试者 | 视角分布 | 覆盖事件 / 空间真值 | 当前状态 |
|---|---|---|---|---|---|
| **GolfDB `official_1`** | 350 段（98,956 帧） | 144 `source_group` / 95 球手 | DTL 149 / FO 114 / Other 87 | 6 事件（P1/P2/P3/P4/P5/P7） | **已完成（策略 B 冻结）** |
| **GolfSwing S5/S6** | 5 序列（3,956 帧；完整挥杆 3 序列 + 截断 2 序列） | 2 名测试受试者（S5, S6） | 固定正面单视角 | 12 共同身体关节 + 杆身/颈部投影（47,472 关节样本/工作流） | **已完成（CUDA FP32 冻结）** |
| **本地全分辨率视频池 (`paper_v1`)** | 23 唯一视频（21 完整挥杆 + 2 非典型负样本；`development_retrospective`） | 23 独立 `source_group` | DTL 16 / Oblique 5 / 无效 2 | 完整 **P1–P10** + **P7 可观测性（T6）** | **单人盲标暂冻（`annotator_B` 待补）** |

---

## T2-A 外部事件定位主对比（GolfDB `official_1`，全 6 事件 `P1/P2/P3/P4/P5/P7`，n=350 / 2,100 事件）

数据来源：[T2_events.csv](../runs/external_eval/golfdb_split1_v2_tables/T2_events.csv)

| Workflow | 设备 | 完成率 | PCE@1 ↑ | PCE@2 (Macro) ↑ | Official PCE ↑ | Median Error ↓ | P90 Error ↓ | 6-Event Valid Seq@2 ↑ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **rtmw** | `cuda_fp32` | 96.29% | 43.29% | **56.33%** | 61.95% | 2.0 f | 24.0 f | 0.57% |
| **golfpose** | `cuda_fp32` | 87.43% | 36.29% | **49.00%** | 49.24% | 2.0 f | 18.0 f | 3.71% |
| **blazepose** | `cpu_xnnpack` | 98.57% | 33.10% | **44.48%** | 46.57% | 3.0 f | 24.1 f | 1.14% |
| **yolo** | `cuda_fp32` | 18.00% | 4.33% | **6.67%** | 6.43% | 4.0 f | 106.6 f | 0.00% |

---

## T2-B 强基线配对差异与未做多重比较校正的描述性 95% 置信区间（144 `source_group` 整群 Bootstrap，2,000 次）

数据来源：[T2_strong_baselines_ci.csv](../runs/external_eval/golfdb_split1_v2_tables/T2_strong_baselines_ci.csv)

| 事件集合 | 容差协议 | 配对比较 | 方法 PCE ↑ | 基线 PCE ↑ | 配对差值 $\Delta$ ↑ | 95% CI |
|---|---|---|---:|---:|---:|---|
| 全 6 事件 (n=2,100) | Fixed ±2 | `rtmw` vs `golfpose` | 56.33% | 49.00% | **+7.33 pp** | [+4.00, +10.62] pp |
| 全 6 事件 (n=2,100) | Fixed ±2 | `rtmw` vs `blazepose` | 56.33% | 44.48% | **+11.86 pp** | [+9.09, +14.57] pp |
| 全 6 事件 (n=2,100) | Fixed ±2 | `rtmw` vs `yolo` | 56.33% | 6.67% | **+49.67 pp** | [+46.60, +52.67] pp |
| 全 6 事件 (n=2,100) | Fixed ±2 | `golfpose` vs `blazepose` | 49.00% | 44.48% | **+4.52 pp** | [+1.18, +8.11] pp |
| 全 6 事件 (n=2,100) | GolfDB Official | `rtmw` vs `golfpose` | 61.95% | 49.24% | **+12.71 pp** | [+9.65, +15.68] pp |
| 全 6 事件 (n=2,100) | GolfDB Official | `rtmw` vs `blazepose` | 61.95% | 46.57% | **+15.38 pp** | [+12.53, +18.28] pp |
| 全 6 事件 (n=2,100) | GolfDB Official | `rtmw` vs `yolo` | 61.95% | 6.43% | **+55.52 pp** | [+51.92, +59.14] pp |
| 全 6 事件 (n=2,100) | GolfDB Official | `golfpose` vs `blazepose` | 49.24% | 46.57% | **+2.67 pp** | [-0.74, +5.92] pp |
| 5 动态事件 (n=1,750) | Fixed ±2 | `rtmw` vs `golfpose` | 67.31% | 57.71% | **+9.60 pp** | [+5.66, +13.47] pp |
| 5 动态事件 (n=1,750) | Fixed ±2 | `rtmw` vs `blazepose` | 67.31% | 51.43% | **+15.89 pp** | [+12.61, +19.20] pp |
| 5 动态事件 (n=1,750) | Fixed ±2 | `rtmw` vs `yolo` | 67.31% | 8.00% | **+59.31 pp** | [+55.61, +62.95] pp |
| 5 动态事件 (n=1,750) | Fixed ±2 | `golfpose` vs `blazepose` | 57.71% | 51.43% | **+6.29 pp** | [+2.24, +10.60] pp |
| 5 动态事件 (n=1,750) | GolfDB Official | `rtmw` vs `golfpose` | 74.23% | 58.57% | **+15.66 pp** | [+12.02, +19.17] pp |
| 5 动态事件 (n=1,750) | GolfDB Official | `rtmw` vs `blazepose` | 74.23% | 54.06% | **+20.17 pp** | [+16.68, +23.63] pp |
| 5 动态事件 (n=1,750) | GolfDB Official | `rtmw` vs `yolo` | 74.23% | 7.71% | **+66.51 pp** | [+62.19, +70.89] pp |
| 5 动态事件 (n=1,750) | GolfDB Official | `golfpose` vs `blazepose` | 58.57% | 54.06% | **+4.51 pp** | [+0.50, +8.36] pp |

---

## T2-C 5 动态事件补充分析（`P2/P3/P4/P5/P7`，n=1,750）与 P1 系统性偏移诊断

数据来源：[T2_dynamic5_events.csv](../runs/external_eval/golfdb_split1_v2_tables/T2_dynamic5_events.csv) · [P1_semantic_offset_analysis.csv](../runs/external_eval/golfdb_split1_v2_tables/P1_semantic_offset_analysis.csv)

### 5 动态事件补充对比（剔除存在显著系统性偏移的 P1；All-6 仍为主结果）

| Workflow | PCE@1 ↑ | PCE@2 ↑ | Official PCE ↑ | Median / P90 Error ↓ | 5-Event Valid Seq@2 ↑ | $\Delta$PCE@2 vs `golfpose` (95% CI) |
|---|---:|---:|---:|---:|---:|---|
| **rtmw** | 51.83% | **67.31%** | 74.23% | 1.0 / 6.0 f | **36.29%** | +9.60 pp [+5.66, +13.47] pp |
| **golfpose** | 43.09% | **57.71%** | 58.57% | 2.0 / 8.0 f | **25.14%** | 0.00 pp (ref) |
| **blazepose** | 38.40% | **51.43%** | 54.06% | 2.0 / 14.0 f | **8.57%** | -6.29 pp [-10.60, -2.24] pp |
| **yolo** | 5.20% | **8.00%** | 7.71% | 3.0 / 94.8 f | **2.00%** | -49.71 pp [-53.65, -45.50] pp |

### P1 系统性偏移量化（`predicted_p1 - gt_p1`，已完成 18 例分层盲审归因）

| Workflow | 有效 P1 数 | 有符号偏移中位数 (Q25, Q75) | 晚于 GT 比例 | 预测 `P2-P1` 中位间隔 (GT=23.0f) | 6-Event Valid Seq@2 $\rightarrow$ 5-Event Valid Seq@2 |
|---|---:|---|---:|---:|---|
| **rtmw** | 337 | 14.0 f (6.0, 36.0) | 83.09% | 9.0 f | 0.57% $\rightarrow$ **36.29%** |
| **golfpose** | 306 | 11.0 f (5.0, 27.8) | 90.52% | 13.0 f | 3.71% $\rightarrow$ **25.14%** |
| **blazepose** | 345 | 5.0 f (-8.0, 25.0) | 60.87% | 25.0 f | 1.14% $\rightarrow$ **8.57%** |
| **yolo** | 63 | 12.0 f (-20.0, 30.0) | 71.43% | 8.0 f | 0.00% $\rightarrow$ **2.00%** |

### P1 18 例分层盲审解盲双成分拆解（§5.2）

数据来源：[p1_blind_audit_reconciled.csv](../runs/external_eval/golfdb_split1_v2_tables/p1_audit/p1_blind_audit_reconciled.csv) · [p1_blind_audit_summary.json](../runs/external_eval/golfdb_split1_v2_tables/p1_audit/p1_blind_audit_summary.json)

- **核心拆解结论（n=18）**：**18/18（100.00%）** 存在正值标注语义差（`human_p1 - gt_p1` 中位数 **7.5 f**，Q25–Q75 `3.0–21.75 f`，范围 `1..92 f`，人眼 vs GT PCE@2 仅 **16.67%**）；在 `rtmw_total_offset > 0` 的 **15 例**（总偏移 `651 f`）中，**51.31%**（`334 f`）来自标注语义差、**48.69%**（`317 f`）来自算法晚触发；仅 **1/18** 例存在 waggle。

| 分层区间 (`rtmw_p1 - gt_p1`) | n | `gt_p2 - human_p1` 中位 ↓ | `semantic_gap` 中位 (`human-gt`) | `rtmw_algo_err` 中位 (`rtmw-human`) | `rtmw_total_offset` 中位 | 语义差 / 算法差合计占比 |
|---|---:|---:|---:|---:|---:|---|
| `offset <= 0` | 3 | 7.0 f | 3.0 f | -8.0 f | -5.0 f | -66.67% / 166.67% |
| `1 <= offset <= 8 (Q25=+6)` | 3 | 9.0 f | 2.0 f | 3.0 f | 5.0 f | 40.00% / 60.00% |
| `9 <= offset <= 19 (median=+14)` | 3 | 10.0 f | 5.0 f | 8.0 f | 14.0 f | 53.66% / 46.34% |
| `20 <= offset <= 40 (Q75=+36)` | 3 | 31.0 f | 10.0 f | 20.0 f | 30.0 f | 36.67% / 63.33% |
| `41 <= offset <= 80` | 3 | 65.0 f | 23.0 f | 36.0 f | 59.0 f | 39.20% / 60.80% |
| `offset > 80` | 3 | 41.0 f | 86.0 f | 30.0 f | 109.0 f | 62.01% / 37.99% |

| Workflow | 有效数 | vs `gt_p1` 中位 (Q25, Q75) | vs `gt_p1` PCE@2 | vs `human_p1` 中位 (Q25, Q75) | vs `human_p1` PCE@2 | 晚于 / 早于 `human_p1` |
|---|---:|---|---:|---|---:|---|
| **rtmw** | 18 | 22.0 f (5.0, 58.75) | 5.56% (1/18) | 10.5 f (2.2, 25.75) | **11.11%** (2/18) | 15 / 3 |
| **golfpose** | 16 | 18.5 f (4.8, 45.50) | 12.50% (2/16) | 5.0 f (1.2, 19.00) | **31.25%** (5/16) | 12 / 4 |
| **blazepose** | 17 | 2.0 f (-15.0, 26.00) | 23.53% (4/17) | -1.0 f (-31.0, 13.00) | **23.53%** (4/17) | 7 / 9 |

---

## T2-D 全样本 vs 共同成功子集对比（区分完成率优势与共同成功段纯定位精度）

数据来源：[T2_common_success_subsets.csv](../runs/external_eval/golfdb_split1_v2_tables/T2_common_success_subsets.csv) · [T2_common_success_ci.csv](../runs/external_eval/golfdb_split1_v2_tables/T2_common_success_ci.csv) · [T3_common_rtmw_golfpose_per_stage.csv](../runs/external_eval/golfdb_split1_v2_tables/T3_common_rtmw_golfpose_per_stage.csv)

| 子集口径 | 样本 / 组数 | 事件集合 | 配对比较 | 方法 PCE@2 ↑ | 基线 PCE@2 ↑ | $\Delta$PCE@2 (描述性 95% CI) |
|---|---|---|---|---:|---:|---|
| `full_planned` | 350 / 144 | 全 6 事件 | `rtmw` vs `golfpose` | 56.33% | 49.00% | **+7.33 pp** [+4.00, +10.62] pp |
| `full_planned` | 350 / 144 | 全 6 事件 | `rtmw` vs `blazepose` | 56.33% | 44.48% | **+11.86 pp** [+9.09, +14.57] pp |
| `full_planned` | 350 / 144 | 全 6 事件 | `rtmw` vs `yolo` | 56.33% | 6.67% | **+49.67 pp** [+46.60, +52.67] pp |
| `full_planned` | 350 / 144 | 全 6 事件 | `golfpose` vs `blazepose` | 49.00% | 44.48% | **+4.52 pp** [+1.18, +8.11] pp |
| `full_planned` | 350 / 144 | 5 动态事件 | `rtmw` vs `golfpose` | 67.31% | 57.71% | **+9.60 pp** [+5.66, +13.47] pp |
| `full_planned` | 350 / 144 | 5 动态事件 | `rtmw` vs `blazepose` | 67.31% | 51.43% | **+15.89 pp** [+12.61, +19.20] pp |
| `full_planned` | 350 / 144 | 5 动态事件 | `rtmw` vs `yolo` | 67.31% | 8.00% | **+59.31 pp** [+55.61, +62.95] pp |
| `full_planned` | 350 / 144 | 5 动态事件 | `golfpose` vs `blazepose` | 57.71% | 51.43% | **+6.29 pp** [+2.24, +10.60] pp |
| `common_3_strong` | 297 / 136 | 全 6 事件 | `rtmw` vs `golfpose` | 58.31% | 55.95% | **+2.36 pp** [+0.06, +4.74] pp |
| `common_3_strong` | 297 / 136 | 全 6 事件 | `rtmw` vs `blazepose` | 58.31% | 45.29% | **+13.02 pp** [+10.46, +15.58] pp |
| `common_3_strong` | 297 / 136 | 5 动态事件 | `rtmw` vs `golfpose` | 69.70% | 65.86% | **+3.84 pp** [+1.25, +6.58] pp |
| `common_3_strong` | 297 / 136 | 5 动态事件 | `rtmw` vs `blazepose` | 69.70% | 52.32% | **+17.37 pp** [+14.25, +20.61] pp |
| `common_4_all` | 60 / 41 | 全 6 事件 | `rtmw` vs `golfpose` | 58.89% | 58.33% | **+0.56 pp** [-2.87, +4.10] pp |
| `common_4_all` | 60 / 41 | 全 6 事件 | `rtmw` vs `blazepose` | 58.89% | 50.83% | **+8.06 pp** [+3.59, +12.44] pp |
| `common_4_all` | 60 / 41 | 全 6 事件 | `rtmw` vs `yolo` | 58.89% | 35.00% | **+23.89 pp** [+17.49, +30.79] pp |
| `common_4_all` | 60 / 41 | 5 动态事件 | `rtmw` vs `golfpose` | 70.33% | 67.67% | **+2.67 pp** [-1.33, +6.91] pp |
| `common_4_all` | 60 / 41 | 5 动态事件 | `rtmw` vs `blazepose` | 70.33% | 58.67% | **+11.67 pp** [+6.90, +16.45] pp |
| `common_4_all` | 60 / 41 | 5 动态事件 | `rtmw` vs `yolo` | 70.33% | 42.00% | **+28.33 pp** [+20.91, +36.33] pp |
| `pair_rtmw_golfpose` | 301 / 137 | 全 6 事件 | `rtmw` vs `golfpose` | 58.36% | 55.98% | **+2.38 pp** [+0.11, +4.59] pp |
| `pair_rtmw_golfpose` | 301 / 137 | 5 动态事件 | `rtmw` vs `golfpose` | 69.77% | 65.91% | **+3.85 pp** [+1.23, +6.45] pp |
| `pair_rtmw_blazepose` | 333 / 143 | 全 6 事件 | `rtmw` vs `blazepose` | 58.46% | 45.30% | **+13.16 pp** [+10.77, +15.61] pp |
| `pair_rtmw_blazepose` | 333 / 143 | 5 动态事件 | `rtmw` vs `blazepose` | 69.85% | 52.31% | **+17.54 pp** [+14.73, +20.55] pp |

### `rtmw` vs `golfpose` 共同成功子集逐阶段拆解（`pair_rtmw_golfpose`，n=301 / 137 组）

| 事件 | `rtmw` PCE@2 ↑ | `golfpose` PCE@2 ↑ | `rtmw` Official ↑ | `golfpose` Official ↑ | $\Delta$PCE@2 (`rtmw` - `golfpose`) | 描述性 95% CI |
|---|---:|---:|---:|---:|---:|---|
| P1 (Address) | 1.33% | 6.31% | 0.33% | 2.99% | **-4.98 pp** | [-7.78, -2.28] pp |
| P2 (Toe-up) | 62.46% | 58.47% | 66.45% | 59.47% | **+3.99 pp** | [-1.78, +9.60] pp |
| P3 (Mid-backswing) | 52.82% | 45.18% | 58.80% | 38.87% | **+7.64 pp** | [+3.47, +11.88] pp |
| P4 (Top) | 75.42% | 68.44% | 84.39% | 72.09% | **+6.98 pp** | [+2.11, +11.71] pp |
| P5 (Mid-downswing) | 83.39% | 69.10% | 88.70% | 75.08% | **+14.29 pp** | [+10.18, +18.84] pp |
| P7 (Impact) | 74.75% | 88.37% | 89.04% | 91.03% | **-13.62 pp** | [-19.47, -7.92] pp |

---

## T3 分阶段事件定位明细（GolfDB `official_1`，n=350/事件）

数据来源：[T3_events.csv](../runs/external_eval/golfdb_split1_v2_tables/T3_events.csv) & `event_metrics.csv` 核对一致

| 事件 | Workflow | Coverage ↑ | PCE@1 ↑ | PCE@2 ↑ | Official PCE ↑ | Median / P90 Error ↓ |
|---|---|---:|---:|---:|---:|---:|
| P1 (Address) | `rtmw` | 96.29% | 0.57% | **1.43%** | 0.57% | 29.0 / 128.4 f |
| P1 (Address) | `golfpose` | 87.43% | 2.29% | **5.43%** | 2.57% | 16.0 / 58.0 f |
| P1 (Address) | `blazepose` | 98.57% | 6.57% | **9.71%** | 9.14% | 15.0 / 56.2 f |
| P1 (Address) | `yolo` | 18.00% | 0.00% | **0.00%** | 0.00% | 29.0 / 146.6 f |
| P2 (Toe-up) | `rtmw` | 96.29% | 43.14% | **60.00%** | 62.86% | 2.0 / 10.0 f |
| P2 (Toe-up) | `golfpose` | 87.43% | 36.86% | **51.43%** | 52.00% | 2.0 / 11.0 f |
| P2 (Toe-up) | `blazepose` | 98.57% | 12.29% | **21.43%** | 19.71% | 5.0 / 19.0 f |
| P2 (Toe-up) | `yolo` | 18.00% | 4.57% | **7.14%** | 7.43% | 3.0 / 120.4 f |
| P3 (Mid-backswing) | `rtmw` | 96.29% | 35.71% | **51.71%** | 56.86% | 2.0 / 8.0 f |
| P3 (Mid-backswing) | `golfpose` | 87.43% | 21.71% | **39.71%** | 33.71% | 3.0 / 11.0 f |
| P3 (Mid-backswing) | `blazepose` | 98.57% | 20.86% | **42.57%** | 39.71% | 3.0 / 12.0 f |
| P3 (Mid-backswing) | `yolo` | 18.00% | 2.57% | **5.43%** | 3.43% | 5.0 / 105.8 f |
| P4 (Top) | `rtmw` | 96.29% | 57.71% | **72.86%** | 81.43% | 1.0 / 4.4 f |
| P4 (Top) | `golfpose` | 87.43% | 44.86% | **59.71%** | 62.86% | 1.0 / 6.0 f |
| P4 (Top) | `blazepose` | 98.57% | 42.57% | **56.00%** | 62.00% | 2.0 / 11.0 f |
| P4 (Top) | `yolo` | 18.00% | 6.86% | **9.14%** | 9.71% | 2.0 / 94.0 f |
| P5 (Mid-downswing) | `rtmw` | 96.29% | 58.29% | **80.00%** | 84.57% | 1.0 / 3.0 f |
| P5 (Mid-downswing) | `golfpose` | 87.43% | 40.00% | **60.57%** | 64.86% | 2.0 / 5.0 f |
| P5 (Mid-downswing) | `blazepose` | 98.57% | 55.71% | **66.57%** | 68.86% | 1.0 / 13.6 f |
| P5 (Mid-downswing) | `yolo` | 18.00% | 4.57% | **9.14%** | 8.29% | 2.0 / 93.2 f |
| P7 (Impact) | `rtmw` | 96.29% | 64.29% | **72.00%** | 85.43% | 1.0 / 4.0 f |
| P7 (Impact) | `golfpose` | 87.43% | 72.00% | **77.14%** | 79.43% | 0.0 / 3.0 f |
| P7 (Impact) | `blazepose` | 98.57% | 60.57% | **70.57%** | 80.00% | 1.0 / 7.0 f |
| P7 (Impact) | `yolo` | 18.00% | 7.43% | **9.14%** | 9.71% | 2.0 / 61.4 f |

---

## T4-A GolfDB 自然视角分层表现（RQ3）

数据来源：[T4_golfdb_view_stratified.csv](../runs/external_eval/golfdb_split1_v2_tables/T4_golfdb_view_stratified.csv) · [T4_golfdb_view_ci.csv](../runs/external_eval/golfdb_split1_v2_tables/T4_golfdb_view_ci.csv)

| 视角 | 样本数 / 来源组 | Workflow | 完成率 | 全 6 事件 PCE@2 ↑ | 5 动态事件 PCE@2 ↑ | 5 动态事件 Official ↑ | 5-Event Valid Seq@2 ↑ |
|---|---|---|---:|---:|---:|---:|---:|
| `down-the-line` | 149 / 68 | `rtmw` | 96.64% | 57.72% | **69.26%** | 78.93% | 43.62% |
| `down-the-line` | 149 / 68 | `golfpose` | 93.29% | 53.02% | **63.09%** | 63.36% | 30.20% |
| `down-the-line` | 149 / 68 | `blazepose` | 100.00% | 48.32% | **55.97%** | 59.73% | 8.72% |
| `down-the-line` | 149 / 68 | `yolo` | 27.52% | 11.30% | **13.56%** | 12.75% | 4.03% |
| `face-on` | 114 / 53 | `rtmw` | 97.37% | 62.13% | **73.86%** | 80.53% | 37.72% |
| `face-on` | 114 / 53 | `golfpose` | 81.58% | 50.15% | **58.42%** | 64.56% | 25.44% |
| `face-on` | 114 / 53 | `blazepose` | 97.37% | 44.30% | **51.58%** | 52.98% | 10.53% |
| `face-on` | 114 / 53 | `yolo` | 5.26% | 1.75% | **2.11%** | 2.46% | 0.00% |
| `other` | 87 / 41 | `rtmw` | 94.25% | 46.36% | **55.40%** | 57.93% | 21.84% |
| `other` | 87 / 41 | `golfpose` | 85.06% | 40.61% | **47.59%** | 42.53% | 16.09% |
| `other` | 87 / 41 | `blazepose` | 97.70% | 38.12% | **43.45%** | 45.75% | 5.75% |
| `other` | 87 / 41 | `yolo` | 18.39% | 5.17% | **6.21%** | 5.98% | 1.15% |

### 逐视角强基线配对描述性 95% CI（Fixed ±2，未做多重比较校正）

| 视角 | 事件集合 | 配对比较 | $\Delta$PCE@2 | 95% CI |
|---|---|---|---:|---|
| `down-the-line` | 全 6 事件 | `rtmw` vs `golfpose` | **+4.70 pp** | [+0.31, +9.29] pp |
| `down-the-line` | 全 6 事件 | `rtmw` vs `blazepose` | **+9.40 pp** | [+6.01, +13.17] pp |
| `down-the-line` | 5 动态事件 | `rtmw` vs `golfpose` | **+6.17 pp** | [+0.81, +11.57] pp |
| `down-the-line` | 5 动态事件 | `rtmw` vs `blazepose` | **+13.29 pp** | [+9.14, +17.97] pp |
| `face-on` | 全 6 事件 | `rtmw` vs `golfpose` | **+11.99 pp** | [+6.34, +18.28] pp |
| `face-on` | 全 6 事件 | `rtmw` vs `blazepose` | **+17.84 pp** | [+11.75, +23.97] pp |
| `face-on` | 5 动态事件 | `rtmw` vs `golfpose` | **+15.44 pp** | [+8.81, +22.93] pp |
| `face-on` | 5 动态事件 | `rtmw` vs `blazepose` | **+22.28 pp** | [+15.00, +29.81] pp |
| `other` | 全 6 事件 | `rtmw` vs `golfpose` | **+5.75 pp** | [+0.21, +11.38] pp |
| `other` | 全 6 事件 | `rtmw` vs `blazepose` | **+8.24 pp** | [+4.06, +12.81] pp |
| `other` | 5 动态事件 | `rtmw` vs `golfpose` | **+7.82 pp** | [+1.43, +14.02] pp |
| `other` | 5 动态事件 | `rtmw` vs `blazepose` | **+11.95 pp** | [+6.95, +17.53] pp |

---

## T4-B 日志实证失败原因分类（RQ3 鲁棒性与低分辨率崩塌分析，n=350/工作流）

数据来源：[failure_cause_breakdown.csv](../runs/external_eval/golfdb_split1_v2_tables/failure_cause_breakdown.csv)

| Workflow | 完成 / 计划 | 失败数 | 失败原因（日志实证） | 次数 | 占计划比例 | 占失败比例 |
|---|---:|---:|---|---:|---:|---:|
| `blazepose` | 345 / 350 | 5 | `no_backswing_found` | 3 | 0.86% | 60.00% |
| `blazepose` | 345 / 350 | 5 | `clip_ends_before_follow_through` | 2 | 0.57% | 40.00% |
| `golfpose` | 306 / 350 | 44 | `incomplete_p1_p10_indices` | 41 | 11.71% | 93.18% |
| `golfpose` | 306 / 350 | 44 | `golfer_skeleton_lost_in_swing_window` | 2 | 0.57% | 4.55% |
| `golfpose` | 306 / 350 | 44 | `clip_starts_at_or_after_top` | 1 | 0.29% | 2.27% |
| `rtmw` | 337 / 350 | 13 | `incomplete_p1_p10_indices` | 8 | 2.29% | 61.54% |
| `rtmw` | 337 / 350 | 13 | `untrusted_p1_p10_no_corroborated_wrist_rise_and_return` | 5 | 1.43% | 38.46% |
| `yolo` | 63 / 350 | 287 | `incomplete_p1_p10_indices` | 203 | 58.00% | 70.73% |
| `yolo` | 63 / 350 | 287 | `golfer_skeleton_lost_in_swing_window` | 83 | 23.71% | 28.92% |
| `yolo` | 63 / 350 | 287 | `clip_starts_at_or_after_top` | 1 | 0.29% | 0.35% |

---

## T5 核心模块消融实验（RQ2，RTMW on GolfDB `official_1`，n=337 完成 / 350 总计）

数据来源：[T5_ablations_summary.csv](../runs/external_eval/golfdb_split1_v2_tables/T5_ablations_summary.csv) · [T5_p7_image_correction_subset.csv](../runs/external_eval/golfdb_split1_v2_tables/T5_p7_image_correction_subset.csv)

### T5-A 全集受控消融对照（`full_replay == full` 零帧差验证）

| 消融配置 | All-6 PCE@2 ↑ | $\Delta$All-6 vs Full (95% CI) | Dynamic-5 PCE@2 ↑ | $\Delta$Dyn-5 vs Full (95% CI) | Dyn-5 Valid Seq ↑ | P7 PCE@2 ↑ | P90 Error ↓ |
|---|---:|---|---:|---|---:|---:|---:|
| `full` | 56.33% | 0.00 pp (ref) | 67.31% | 0.00 pp (ref) | 36.29% | 72.00% | 24.0 f |
| `full_replay` | 56.33% | 0.00 pp (ref) | 67.31% | 0.00 pp (ref) | 36.29% | 72.00% | 24.0 f |
| `no_club_cues_in_selection` | 55.76% | -0.57 pp [-1.01, -0.20] pp | 66.63% | -0.69 pp [-1.22, -0.23] pp | 36.00% | 72.00% | 24.0 f |
| `independent_selection` | 55.76% | -0.57 pp [-0.90, -0.25] pp | 66.63% | -0.69 pp [-1.07, -0.30] pp | 34.57% | 72.00% | 27.0 f |
| `greedy_rule_based` | 56.48% | +0.14 pp [-0.57, +0.81] pp | 67.49% | +0.17 pp [-0.69, +0.97] pp | 36.00% | 72.00% | 24.0 f |
| `no_image_p7_correction` | 55.57% | -0.76 pp [-1.37, -0.15] pp | 66.40% | -0.91 pp [-1.64, -0.17] pp | 36.57% | 67.71% | 24.0 f |

### T5-B 触发图像级 P7 修正子集专项对比（n=82 触发样本，其中 60 例改变 P7 帧号）

| 配置 | 子集样本数 | P7 PCE@1 ↑ | P7 PCE@2 ↑ | P7 Official PCE ↑ | P7 Median / P90 Error ↓ | All-6 PCE@2 ↑ |
|---|---:|---:|---:|---:|---:|---:|
| `full` | 82 | **79.27%** | **86.59%** | 92.68% | 0.0 / 3.0 f | 60.57% |
| `no_image_p7_correction` | 82 | **51.22%** | **68.29%** | 91.46% | 1.0 / 4.0 f | 57.32% |

### T5-C 图像级 P7 修正逐例改善 / 恶化 / 不变拆解

数据来源：[T5_p7_change_breakdown.csv](../runs/external_eval/golfdb_split1_v2_tables/T5_p7_change_breakdown.csv)

| 统计范围 | 样本数 | 改帧 / 未改帧 | 改善例数 | 恶化例数 | 同误差改帧 | PCE@1 净增 (得/失) | PCE@2 净增 (得/失) | 均值 / 中位误差变化 |
|---|---:|---|---:|---:|---:|---|---|---|
| `triggered_subset` | 82 | 60 / 22 | **41** | 18 | 1 | **+23** (+28/-5) | **+15** (+23/-8) | -0.79 / -0.5 f |
| `frame_changed_only` | 60 | 60 / 0 | **41** | 18 | 1 | **+23** (+28/-5) | **+15** (+23/-8) | -1.08 / -1.0 f |

---

## T-Causal 固定下游 2×2 因果因子替换实验（RQ4，GolfDB `official_1`，n=350）

数据来源：[T_causal_2x2_summary.csv](../runs/external_eval/golfdb_split1_v2_tables/T_causal_2x2_summary.csv) · [T_causal_2x2_ci.csv](../runs/external_eval/golfdb_split1_v2_tables/T_causal_2x2_ci.csv) · [T_causal_2x2_per_event.csv](../runs/external_eval/golfdb_split1_v2_tables/T_causal_2x2_per_event.csv)

> [!NOTE] 实验设计
> 固定完全相同的下游管道（`smooth_keypoints` + `detect_refined_phases(..., impact_hint=None)` + 骨架质量门控 + CUDA MixSTE 17+2 + `refine_club_3d` + `select_positions`），仅交叉替换保存的 2D 人体（`0..16`）与 2D 球杆（`17..18`）输入，以因果隔离人体与球杆各自贡献。

| 条件（Body × Club） | 完成 / 350 | 完成率 | All-6 PCE@2 ↑ | All-6 Official ↑ | Dyn-5 PCE@2 ↑ | Dyn-5 Official ↑ | Dyn-5 Valid Seq@2 ↑ | P7 PCE@2 ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `rtmw_body__rtmw_club` | 338 / 350 | 96.57% | 57.62% | 63.71% | **68.86%** | 76.34% | 38.29% | 68.00% |
| `rtmw_body__golfpose_club` | 299 / 350 | 85.43% | 53.81% | 56.81% | **63.54%** | 67.66% | 29.14% | 80.00% |
| `golfpose_body__rtmw_club` | 305 / 350 | 87.14% | 48.57% | 52.19% | **58.00%** | 62.46% | 31.71% | 63.43% |
| `golfpose_body__golfpose_club` | 307 / 350 | 87.71% | 50.67% | 52.48% | **59.66%** | 62.46% | 24.29% | 78.57% |
| `yolo_body__golfpose_club` | 46 / 350 | 13.14% | 6.52% | 6.86% | **7.66%** | 8.17% | 2.86% | 12.29% |

### 因果主效应与描述性 95% CI（Fixed ±2，144 来源组整群 Bootstrap）

| 因果效应对比 | 事件集合 | $\Delta$PCE@2 | 95% CI |
|---|---|---:|---|
| Body effect (Club=SwingTrace) | 全 6 事件 | **+9.05 pp** | [+5.99, +12.09] pp |
| Body effect (Club=GolfPose) | 全 6 事件 | **+3.14 pp** | [+1.39, +4.77] pp |
| Club effect (Body=RTMW) | 全 6 事件 | **-3.81 pp** | [-6.69, -0.85] pp |
| Club effect (Body=GolfPose) | 全 6 事件 | **+2.10 pp** | [+0.35, +4.01] pp |
| Low-res YOLO body vs GolfPose body (Club=GolfPose) | 全 6 事件 | **-44.14 pp** | [-47.61, -40.76] pp |
| Body effect (Club=SwingTrace) | 5 动态事件 | **+10.86 pp** | [+7.24, +14.43] pp |
| Body effect (Club=GolfPose) | 5 动态事件 | **+3.89 pp** | [+1.89, +5.85] pp |
| Club effect (Body=RTMW) | 5 动态事件 | **-5.31 pp** | [-8.66, -1.83] pp |
| Club effect (Body=GolfPose) | 5 动态事件 | **+1.66 pp** | [-0.35, +3.87] pp |
| Low-res YOLO body vs GolfPose body (Club=GolfPose) | 5 动态事件 | **-52.00 pp** | [-55.98, -47.96] pp |

---

## T-SwingNet 任务匹配有监督基线对照（RQ1，GolfDB `official_1`，n=350）

数据来源：[T_swingnet_golfdb_split1.csv](../runs/external_eval/golfdb_split1_v2_tables/T_swingnet_golfdb_split1.csv) · [T_swingnet_per_event.csv](../runs/external_eval/golfdb_split1_v2_tables/T_swingnet_per_event.csv) · [T_swingnet_vs_rtmw_ci.csv](../runs/external_eval/golfdb_split1_v2_tables/T_swingnet_vs_rtmw_ci.csv)

> [!NOTE] 训练口径区分
> `swingnet_split1_sup`（官方 `swingnet_1800.pth.tar`）在 GolfDB splits 2–4（n=1,050）上**有监督训练**，在 `official_1` 复现官方 8 事件 PCE = **71.50%（2002/2800）**；其不输出 2D/3D 骨架、P6/P8/P9/P10 与 T6 门控。`rtmw` 为完全 **zero-shot** 骨架融合流程。

| 事件集合 | 容差协议 | `SwingNet` (In-domain Sup.) | `RTMW` (Zero-shot) | $\Delta$ (`RTMW` − `SwingNet`) | 描述性 95% CI |
|---|---|---:|---:|---:|---|
| 全 6 事件 | Fixed ±1 | 60.81% | 43.29% | **-17.52 pp** | [-20.17, -14.95] pp |
| 全 6 事件 | Fixed ±2 | 72.00% | 56.33% | **-15.67 pp** | [-18.18, -13.19] pp |
| 全 6 事件 | GolfDB Official | 76.00% | 61.95% | **-14.05 pp** | [-16.77, -11.50] pp |
| 5 动态事件 | Fixed ±1 | 70.00% | 51.83% | **-18.17 pp** | [-21.35, -15.10] pp |
| 5 动态事件 | Fixed ±2 | 81.43% | 67.31% | **-14.11 pp** | [-17.15, -11.10] pp |
| 5 动态事件 | GolfDB Official | 87.03% | 74.23% | **-12.80 pp** | [-16.13, -9.76] pp |

### `SwingNet` vs `RTMW` 逐事件对比（Fixed ±2 / Official）

| 事件 | `SwingNet` PCE@2 | `RTMW` PCE@2 | `SwingNet` Official | `RTMW` Official |
|---|---:|---:|---:|---:|
| P1 (Address) | 24.86% | 1.43% | 20.86% | 0.57% |
| P2 (Toe-up) | 78.00% | 60.00% | 84.86% | 62.86% |
| P3 (Mid-backswing) | 77.71% | 51.71% | 86.86% | 56.86% |
| P4 (Top) | 61.71% | 72.86% | 67.14% | 81.43% |
| P5 (Mid-downswing) | 96.00% | 80.00% | 98.00% | 84.57% |
| P7 (Impact) | 93.71% | 72.00% | 98.29% | 85.43% |

---

## Spatial 辅助空间定位机制表（GolfSwing S5/S6 CUDA FP32，5 序列 / 3,956 帧，`exported_tracked_2d` 口径）

数据来源：[spatial_subgroup_summary.csv](../runs/external_eval/golfswing_cuda_v1_tables/spatial_subgroup_summary.csv) · [cpu_vs_cuda_comparison.csv](../runs/external_eval/golfswing_cuda_v1_tables/cpu_vs_cuda_comparison.csv)

### Spatial-A 分组关节与球杆定位精度（RQ4）

| Workflow | 关节子集 | 可评价样本 | 预测可用率 | PCK@0.10 ↑ | Median NME ↓ | Median Error (px) ↓ | Shaft Axis Median (°) ↓ |
|---|---|---:|---:|---:|---:|---:|---:|
| `blazepose` | `body12` | 47472 | 100.00% | 44.86% | 0.1173 | 12.38 | — |
| `blazepose` | `elbow_wrist` | 15824 | 100.00% | 72.82% | 0.0634 | 6.87 | — |
| `blazepose` | `elbow_wrist_knee` | 23736 | 100.00% | 78.61% | 0.0651 | 7.07 | — |
| `blazepose` | `hip_foot` | 15824 | 100.00% | 0.00% | 0.2449 | 25.41 | — |
| `golfpose` | `body12` | 47472 | 100.00% | 96.25% | 0.0373 | 4.05 | — |
| `golfpose` | `elbow_wrist` | 15824 | 100.00% | 90.95% | 0.0317 | 3.46 | — |
| `golfpose` | `elbow_wrist_knee` | 23736 | 100.00% | 93.91% | 0.0308 | 3.36 | — |
| `golfpose` | `hip_foot` | 15824 | 100.00% | 99.29% | 0.0399 | 4.27 | — |
| `golfpose` | `club_shaft_hosel` | 7912 | 100.00% | 89.74% | 0.0250 | 2.70 | — |
| `golfpose` | `shaft_axis` | 3956 | 100.00% | — | — | — | 0.66 |
| `rtmw` | `body12` | 47472 | 99.99% | 47.27% | 0.1085 | 11.52 | — |
| `rtmw` | `elbow_wrist` | 15824 | 99.98% | 87.93% | 0.0355 | 3.88 | — |
| `rtmw` | `elbow_wrist_knee` | 23736 | 99.99% | 84.72% | 0.0555 | 6.06 | — |
| `rtmw` | `hip_foot` | 15824 | 100.00% | 0.00% | 0.2747 | 25.71 | — |
| `rtmw` | `club_shaft_hosel` | 7912 | 32.66% | — | 0.7090 | 77.17 | — |
| `rtmw` | `shaft_axis` | 3956 | 13.85% | — | — | — | 4.63 |
| `yolo` | `body12` | 47472 | 99.98% | 43.41% | 0.1196 | 12.92 | — |
| `yolo` | `elbow_wrist` | 15824 | 99.95% | 64.89% | 0.0663 | 7.17 | — |
| `yolo` | `elbow_wrist_knee` | 23736 | 99.97% | 70.97% | 0.0704 | 7.59 | — |
| `yolo` | `hip_foot` | 15824 | 100.00% | 0.57% | 0.2699 | 26.45 | — |
| `yolo` | `club_shaft_hosel` | 7912 | 100.00% | 93.60% | 0.0089 | 0.96 | — |
| `yolo` | `shaft_axis` | 3956 | 100.00% | — | — | — | 0.27 |

### Spatial-B CPU vs CUDA FP32 数值等价性与端到端加速

| Workflow | CPU 设备 | CUDA 设备 | CPU E2E (s) | CUDA E2E (s) | 加速比 | CPU→CUDA Body12 PCK@0.10 变化 |
|---|---|---|---:|---:|---:|---|
| `blazepose` | `cpu_xnnpack:5` | `cpu_xnnpack:5` | 419.4 | 413.7 | **1.01x** | 44.86% $\rightarrow$ 44.86% (+0.000 pp) |
| `golfpose` | `cpu_torch_only:5` | `cuda_fp32:5` | 4019.7 | 320.6 | **12.54x** | 96.26% $\rightarrow$ 96.25% (-0.008 pp) |
| `rtmw` | `cuda_fp32:5` | `cuda_fp32:5` | 387.6 | 384.0 | **1.01x** | 47.27% $\rightarrow$ 47.27% (+0.000 pp) |
| `yolo` | `cpu_torch_only:5` | `cuda_fp32:5` | 5035.4 | 353.9 | **14.23x** | 43.59% $\rightarrow$ 43.41% (-0.177 pp) |

---

## Paper-V1 本地全分辨率 P1–P10 与 T6 评测（`paper_v1_cuda_v1`，n=23 / 21 完整挥杆）

数据来源：[T2_p1_p10_events.csv](../runs/paper_v1_cuda_v1_tables/T2_p1_p10_events.csv) · [T3_p1_p10_per_stage.csv](../runs/paper_v1_cuda_v1_tables/T3_p1_p10_per_stage.csv) · [T6_impact_eligibility.csv](../runs/paper_v1_cuda_v1_tables/T6_impact_eligibility.csv)

> [!NOTE] 口径说明（单人盲标暂冻）
> 本节基于 `annotator_A` 独立盲标暂冻真值（`adjudicate.py --allow-single-annotator`；`annotator_B` 双盲仲裁待后续补齐）与 `development_retrospective` 回顾性视频池（`dev_reviewed=9`, `unreviewed=14`）。`003` 与 `009` 为非典型无效片段（GT 全事件 `absent`，不计入 PCE 分母，保留在 T6 `unobservable/absent` 拒绝率测试）。

### Paper-V1 T2 全 10 事件主对比（`P1–P10`，n=21 完整挥杆 / 210 事件）

| Workflow | 程序完成率 (23) | All-10 PCE@1 ↑ | All-10 PCE@2 ↑ | Dyn-9 PCE@2 ↑ | Median / P90 Error ↓ | 10-Event Valid Seq@2 ↑ | $\Delta$All-10 PCE@2 vs `rtmw` (95% CI) |
|---|---:|---:|---:|---:|---|---:|---|
| **rtmw** | 91.30% | 41.90% | **56.19%** | **60.85%** | 2.0 / 13.1 f | 4.76% | 0.00 pp (ref) |
| **golfpose** | 52.17% | 26.19% | **37.14%** | **38.62%** | 2.0 / 7.2 f | 0.00% | rtmw +19.05 pp [+4.76, +33.82] pp |
| **blazepose** | 95.65% | 38.57% | **50.48%** | **51.85%** | 2.0 / 19.1 f | 0.00% | rtmw +5.71 pp [-0.95, +11.90] pp |
| **yolo** | 47.83% | 20.48% | **32.38%** | **33.86%** | 2.0 / 6.0 f | 0.00% | rtmw +23.81 pp [+12.38, +36.19] pp |

### Paper-V1 T3 完整 P1–P10 逐阶段定位精度（PCE@2 / 中位误差，n=21）

| 阶段 | `rtmw` PCE@2 | `golfpose` PCE@2 | `blazepose` PCE@2 | `yolo` PCE@2 |
|---|---:|---:|---:|---:|
| P1 (Address) | 14.29% (8.0f) | 23.81% (5.0f) | 38.10% (7.0f) | 19.05% (5.0f) |
| P2 (Takeaway) | 71.43% (1.0f) | 52.38% (1.0f) | 14.29% (5.0f) | 28.57% (2.0f) |
| P3 (Mid-backswing) | 71.43% (1.0f) | 47.62% (1.0f) | 76.19% (1.0f) | 23.81% (3.0f) |
| P4 (Top) | 57.14% (2.0f) | 23.81% (3.0f) | 42.86% (3.0f) | 33.33% (2.0f) |
| P5 (Mid-downswing) | 61.90% (2.0f) | 47.62% (2.0f) | 66.67% (1.0f) | 38.10% (2.0f) |
| P6 (Pre-impact) | 66.67% (2.0f) | 47.62% (2.0f) | 71.43% (1.0f) | 42.86% (1.0f) |
| P7 (Impact) | 76.19% (0.0f) | 52.38% (0.0f) | 66.67% (1.0f) | 47.62% (0.0f) |
| P8 (Release) | 76.19% (0.0f) | 47.62% (1.0f) | 76.19% (1.0f) | 42.86% (1.0f) |
| P9 (Mid-follow-through) | 47.62% (3.0f) | 28.57% (2.5f) | 47.62% (3.0f) | 19.05% (3.0f) |
| P10 (Finish) | 19.05% (6.0f) | 0.00% (8.0f) | 4.76% (6.0f) | 28.57% (2.0f) |

### Paper-V1 T6 触球证据确认与评分资格门控（n=23：15 `captured` / 6 `between_frames` / 2 `absent`）

| Workflow | Supported/Confirmed | Confirm Precision ↑ | Confirm Recall ↑ | Unsupported Confirm ↓ | Interval Coverage (6 bf) ↑ | Absent/Unobs 显式拒绝 ↑ | 运行失败 (`003/009`) |
|---|---|---|---|---:|---:|---:|---:|
| **rtmw** | 5/5 | **100.00%** | 33.33% | **0.00%** | 50.00% | 0.00% | 2 |
| **golfpose** | 1/2 | **50.00%** | 6.67% | **50.00%** | 50.00% | 0.00% | 2 |
| **blazepose** | NA (unsupported) | NA (unsupported) | NA (unsupported) | NA (unsupported) | NA (unsupported) | NA (unsupported) | NA (unsupported) |
| **yolo** | 0/0 | **NA** | 0.00% | **NA** | 16.67% | 0.00% | 2 |

### Paper-V1 T5 全 10 事件（含 P6/P8/P9/P10）RTMW 回放消融（n=21）

数据来源：[T5_p1_p10_ablations_summary.csv](../runs/paper_v1_cuda_v1_tables/T5_p1_p10_ablations_summary.csv)

| 消融变体 | All-10 PCE@2 ↑ | $\Delta$All-10 vs `full` (95% CI) | Dyn-9 PCE@2 ↑ | P6 PCE@2 | P7 PCE@2 | P8 PCE@2 |
|---|---:|---|---:|---:|---:|---:|
| `full` | 56.19% | 0.00 pp (ref) | 60.85% | 66.67% | 76.19% | 76.19% |
| `full_replay` | 56.19% | 0.00 pp (ref) | 60.85% | 66.67% | 76.19% | 76.19% |
| `no_club_cues_in_selection` | 56.19% | +0.00 pp [-1.43, +1.43] pp | 60.85% | 66.67% | 76.19% | 76.19% |
| `independent_selection` | 54.29% | -1.90 pp [-3.81, -0.48] pp | 58.73% | 66.67% | 76.19% | 76.19% |
| `greedy_rule_based` | 56.19% | +0.00 pp [-2.38, +2.38] pp | 60.85% | 71.43% | 76.19% | 71.43% |
| `no_image_p7_correction` | 55.71% | -0.48 pp [-3.33, +2.39] pp | 60.32% | 76.19% | 66.67% | 80.95% |

### 开发暴露子组对照（`dev_reviewed` n=8 vs `unreviewed` n=13）

数据来源：[T2_p1_p10_exposure_subgroup.csv](../runs/paper_v1_cuda_v1_tables/T2_p1_p10_exposure_subgroup.csv)

| 开发暴露分组 | Workflow | n | All-10 PCE@2 ↑ | Dyn-9 PCE@2 ↑ | 覆盖率 | Median Error ↓ |
|---|---|---:|---:|---:|---:|---:|
| `dev_reviewed` | `yolo` | 8 | 45.00% | 48.61% | 75.00% | 2.0 f |
| `dev_reviewed` | `golfpose` | 8 | 45.00% | 47.22% | 62.50% | 2.0 f |
| `dev_reviewed` | `blazepose` | 8 | 48.75% | 51.39% | 100.00% | 3.0 f |
| `dev_reviewed` | `rtmw` | 8 | 61.25% | 65.28% | 100.00% | 2.0 f |
| `unreviewed` | `yolo` | 13 | 24.62% | 24.79% | 38.46% | 2.0 f |
| `unreviewed` | `golfpose` | 13 | 32.31% | 33.33% | 53.85% | 2.0 f |
| `unreviewed` | `blazepose` | 13 | 51.54% | 52.14% | 100.00% | 2.0 f |
| `unreviewed` | `rtmw` | 13 | 53.08% | 58.12% | 100.00% | 2.0 f |
