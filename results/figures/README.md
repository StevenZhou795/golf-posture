# 论文可视化图表目录（Paper Figures）

生成时间：2026-12-16  
生成脚本：[build_paper_figures.py](../../benchmarks/external_eval/build_paper_figures.py)  
复现命令：`.\.venv\Scripts\python.exe -m benchmarks.external_eval.build_paper_figures`

所有图表均提供 **300 DPI `.png`** 与 **矢量 `.pdf`** 双格式，全部数值直接从冻结 CSV/NPZ/原片导出，未做任何手工改数。

---

## 图表清单与中英文图注（Captions）

### 1. F2 — 分阶段事件定位热图（GolfDB 6 事件 + 本地全分辨率 P1–P10）
- 文件：[F2_stage_heatmap.png](F2_stage_heatmap.png) · [F2_stage_heatmap.pdf](F2_stage_heatmap.pdf)
- **中文图注**：(a) 四条工作流在 GolfDB `official_1`（n=350 段，144 个独立来源组，zero-shot 无调参）上的分阶段 Macro PCE@2 热图（P6/P8/P9/P10 置灰为 `NA (n=0)`，汇总 `Dyn-5` 与主结果 `All-6`）；(b) 四条工作流在本地全分辨率 `paper_v1`（n=21 完整挥杆，21 独立来源组，单人盲标暂冻 `annotator_A`）上的完整 **P1–P10**（含 P6/P8/P9/P10）分阶段 Macro PCE@2 热图（汇总 `Dyn-9` 与 `All-10`）。所有失败运行均保留在分母中。
- **English Caption**: *Per-stage event localization accuracy (Macro PCE@2, %) across four workflows on (a) GolfDB `official_1` (n=350 swings, 144 disjoint source groups, zero-shot; P6/P8–P10 masked as `NA (n=0)`) and (b) local full-resolution `paper_v1` (n=21 complete swings, 21 source groups, provisional single-annotator blind GT; covering all 10 stages P1–P10).*

### 2. F2b — 视角分层与核心模块消融
- 文件：[F2b_view_and_ablation.png](F2b_view_and_ablation.png) · [F2b_view_and_ablation.pdf](F2b_view_and_ablation.pdf)
- **中文图注**：(a) 按 GolfDB 自然视角（`face-on` n=114、`down-the-line` n=149、`other` n=87）分层的 Dynamic-5 PCE@2；RTMW 在三个视角上相对 GolfPose 与 BlazePose 的未做多重比较校正描述性 95% CI 均大于零。(b) RTMW 受控模块消融森林图（n=337 完成挥杆，2,000 次整群 Bootstrap 描述性 95% CI）。(c) 触发图像级 P7 修正的 82 例条件子集对比（P7 PCE@1 从 51.2% 提升至 79.3%，PCE@2 从 68.3% 提升至 86.6%；全集 P7 PCE@2 增益为 +4.29 pp）。
- **English Caption**: *(a) Camera-view stratification (Dynamic-5 PCE@2) on GolfDB `official_1`, where RTMW achieves higher means than both GolfPose and BlazePose with unadjusted descriptive 95% CIs above zero across all three views. (b) Controlled module ablation relative to Full RTMW (n=337 completed swings). (c) Conditionally triggered image-based P7 correction subset (n=82), improving P7 PCE@1 from 51.2% to 79.3% and PCE@2 from 68.3% to 86.6% (full-set P7 PCE@2 gain: +4.29 pp).*

### 3. F3 — 部署成本与精度对比
- 文件：[F3_accuracy_latency.png](F3_accuracy_latency.png) · [F3_accuracy_latency.pdf](F3_accuracy_latency.pdf)
- **中文图注**：部署口径下的准确率与冷启动端到端耗时（含进程启动、解码与渲染）对比。(a) GolfDB `official_1` 同子集对比（RTX 4080 `cuda_fp32` vs BlazePose `cpu_xnnpack`），标注了 `YOLO26n` 较低耗时源于 18.0% 完成率的早退失败而非更快的推理。(b) GolfSwing S5/S6（5 序列 3,956 帧）上从 CPU 切换至 CUDA FP32 后的加速（`golfpose` 12.5x、`yolo` 14.2x，全身 `body12` PCK@0.10 漂移 `<0.18 pp`：YOLO `body12` `-0.177 pp`、上肢 `elbow_wrist` `-0.246 pp`）。
- **English Caption**: *Deployment comparison of accuracy vs. cold end-to-end latency (including process startup and rendering). (a) GolfDB `official_1` (n=350 swings), noting that YOLO26n's lower latency reflects 18.0% completion early-exit failures. (b) GolfSwing S5/S6 CPU-to-CUDA FP32 transition achieving 12.5x–14.2x speedup with `<0.18 pp` `body12` PCK@0.10 drift (YOLO: `-0.177 pp` `body12`, `-0.246 pp` `elbow_wrist`).*

### 4. F4 — 固定规则定性案例集（7 类案例）
- 文件：[F4_qualitative_cases.png](F4_qualitative_cases.png) · [F4_qualitative_cases.pdf](F4_qualitative_cases.pdf)
- **固定选例规则（禁止人工挑图）**：
  1. **清晰成功**：`golfdb_644`（DTL, 302 帧）——四工作流均完成、RTMW Dyn-5 最大误差 ≤1 帧且最接近 GolfDB 中位长度（283 帧）。
  2. **图像级 P7 修正增益**：`golfdb_823`（Face-on）——n=82 触发子集中首个 `face-on` 将 ≥2 帧误差（运动学 `f231`, -4f）修正至 0 帧（`f235`, `tracked_clubhead_at_ball`）的样本。
  3. **160×160 低清崩塌对照**：`golfdb_1146`（Face-on）——首个 YOLO 因 `golfer_skeleton_lost_in_swing_window` 失败而 RTMW Dyn-5 最大误差 ≤1 帧的样本。
  4. **P1 系统性偏移样本**：`golfdb_1338`（DTL）——首个 RTMW `predicted_p1 - gt_p1 == +14` 帧（严格等于全集样本中位数）且 Dyn-5 最大误差 ≤1 帧的样本。
  5. **截断视频正确拒绝**：`golfswing_S6_Swing_01`（全分辨率 261 帧，`complete_swing=false`）——首个缺少上杆的半程片段，四工作流均按预期拒绝 P1–P10 导出。
  6. **全分辨率 P6–P9 与 T6 正确确认**：`local_1785648828688618000_swing`（DTL 720×1280，`unreviewed`）——首个未暴露于调参的全分辨率 `captured_candidate` 样本，RTMW 在 P6/P7/P8 均 0 帧误差且正确确认 T6 `observed_contact_candidate`，而 GolfPose 运行失败。
  7. **全分辨率 T6 跨帧区间覆盖**：`local_w06`（DTL 448×960，`unreviewed`）——首个未暴露于调参的 `between_frames` 样本，RTMW 精确覆盖真实跨帧区间 `[35, 36]`（`33.3 ms`）并正确拒绝单帧触球姿态评分。

### 5. F4b — 同帧 2D 空间关键点叠加对比
- 文件：[F4b_spatial_overlay.png](F4b_spatial_overlay.png) · [F4b_spatial_overlay.pdf](F4b_spatial_overlay.pdf)
- **中文图注**：GolfSwing `S5_Swing` 第 888 帧（P7 触球瞬间）四工作流 `exported_tracked_2d` 预测与 Vicon 动捕投影真值同帧对比。零样本 `rtmw` 在上肢 `elbow_wrist` 平均误差仅 `3.3 px`（接近 `golfpose` `3.0 px`），而 `hip_foot` 误差（`27.3 px`）直观呈现了髋/踝处的较大偏差（可能混合了动捕标记点解剖定义差异与定位误差）。
- **English Caption**: *Same-frame 2D spatial overlay at P7 Impact (frame 888 of GolfSwing `S5_Swing`, `exported_tracked_2d`). Zero-shot `rtmw` achieves 3.3 px upper-limb (`elbow_wrist`) error comparable to `golfpose` (3.0 px), while `hip_foot` discrepancies (27.3 px) illustrate large hip/ankle deviations likely combining mocap marker definition differences with localization error.*

### 6. F_causal — 固定下游 2×2 因果因子替换（RQ4）
- 文件：[F_causal_2x2_swap.png](F_causal_2x2_swap.png) · [F_causal_2x2_swap.pdf](F_causal_2x2_swap.pdf)
- **中文图注**：固定完全相同的下游管道（平滑、阶段检测、骨架门控、CUDA MixSTE 17+2 提升、球杆优化与联合选帧）下的 2×2（Body × Club）交叉替换实验（GolfDB `official_1`, n=350）。(a) `rtmw` 人体骨架稳定将完成率从 87.1% 提至 96.6%、Dyn-5 PCE@2 提升 `+10.86 pp`；而替换 `yolo` 人体导致完成率崩塌至 13.1%。(b) 因果分离显示：`rtmw` 人体主导 **P2–P5** 提升，而 `golfpose` 球杆主导 **P7**（`80.0%` vs `68.0%`），解释了完整基准上的 P7 反超现象。
- **English Caption**: *Fixed-downstream 2×2 (Body × Club) causal swap on GolfDB `official_1` (n=350). (a) Swapping in RTMW 2D body keypoints raises completion (87.1% → 96.6%) and Dyn-5 PCE@2 (+10.86 pp), while YOLO body collapses to 13.1%. (b) Per-event separation shows RTMW body drives P2–P5 gains whereas GolfPose club drives P7 (80.0% vs. 68.0%).*

---

## 6. 补充诊断与盲审图像位置说明（`runs/` 本地归档，未入 git）

与上述正文图表（`results/figures/`，已纳入 git）分开存放，2026-12-14 生成的 GolfDB P1 偏移 18 段抽样核查资产位于 `../../runs/external_eval/golfdb_split1_v2_tables/p1_audit/`（由 [p1_offset_audit.py](../../benchmarks/external_eval/p1_offset_audit.py) 生成）：

- **对齐校验、抽样清单与解盲归因**：[frame_alignment_check.json](../../runs/external_eval/golfdb_split1_v2_tables/p1_audit/frame_alignment_check.json)（350/350 零失配）、[p1_audit_sample_manifest.csv](../../runs/external_eval/golfdb_split1_v2_tables/p1_audit/p1_audit_sample_manifest.csv)、[p1_blind_audit_template.csv](../../runs/external_eval/golfdb_split1_v2_tables/p1_audit/p1_blind_audit_template.csv)（18/18 已填）、[p1_blind_audit_reconciled.csv](../../runs/external_eval/golfdb_split1_v2_tables/p1_audit/p1_blind_audit_reconciled.csv)、[p1_blind_audit_summary.json](../../runs/external_eval/golfdb_split1_v2_tables/p1_audit/p1_blind_audit_summary.json)
- **6 档代表诊断图**（共 18 张置于 `diagnostic_sheets/`，含 8 个关键时刻原片 + 帧差曲线与 4 工作流 P1 竖线）：
  - Bin 1（`<=0f`）：[golfdb_1258_diag.png](../../runs/external_eval/golfdb_split1_v2_tables/p1_audit/diagnostic_sheets/golfdb_1258_diag.png)
  - Bin 2（`+1..8f`）：[golfdb_239_diag.png](../../runs/external_eval/golfdb_split1_v2_tables/p1_audit/diagnostic_sheets/golfdb_239_diag.png)
  - Bin 3（`+9..19f`）：[golfdb_452_diag.png](../../runs/external_eval/golfdb_split1_v2_tables/p1_audit/diagnostic_sheets/golfdb_452_diag.png)
  - Bin 4（`+20..40f`）：[golfdb_1232_diag.png](../../runs/external_eval/golfdb_split1_v2_tables/p1_audit/diagnostic_sheets/golfdb_1232_diag.png)
  - Bin 5（`+41..80f`）：[golfdb_1161_diag.png](../../runs/external_eval/golfdb_split1_v2_tables/p1_audit/diagnostic_sheets/golfdb_1161_diag.png)
  - Bin 6（`>80f`）：[golfdb_1224_diag.png](../../runs/external_eval/golfdb_split1_v2_tables/p1_audit/diagnostic_sheets/golfdb_1224_diag.png)
- **纯原片盲审抽帧表**（共 18 张置于 `blind_sheets/`，仅标 0-based `f###` 帧号，如 [golfdb_418_blind.png](../../runs/external_eval/golfdb_split1_v2_tables/p1_audit/blind_sheets/golfdb_418_blind.png)）。
