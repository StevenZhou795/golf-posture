# 论文正式实验结果汇总表（Paper Results Tables）

自动生成时间：2026-12-09 15:53  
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
| **本地全分辨率视频池** | 23 字节级唯一文件（20 参考 + 3 用户；待补独立测试集） | 待人工分组复核 | FO + DTL | 完整 **P1–P10** + **P7 可观测性（T6）** | **待 P0-3 完成** |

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

### P1 系统性偏移量化（`predicted_p1 - gt_p1`，成因待抽样盲审原片验证）

| Workflow | 有效 P1 数 | 有符号偏移中位数 (Q25, Q75) | 晚于 GT 比例 | 预测 `P2-P1` 中位间隔 (GT=23.0f) | 6-Event Valid Seq@2 $\rightarrow$ 5-Event Valid Seq@2 |
|---|---:|---|---:|---:|---|
| **rtmw** | 337 | 14.0 f (6.0, 36.0) | 83.09% | 9.0 f | 0.57% $\rightarrow$ **36.29%** |
| **golfpose** | 306 | 11.0 f (5.0, 27.8) | 90.52% | 13.0 f | 3.71% $\rightarrow$ **25.14%** |
| **blazepose** | 345 | 5.0 f (-8.0, 25.0) | 60.87% | 25.0 f | 1.14% $\rightarrow$ **8.57%** |
| **yolo** | 63 | 12.0 f (-20.0, 30.0) | 71.43% | 8.0 f | 0.00% $\rightarrow$ **2.00%** |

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
