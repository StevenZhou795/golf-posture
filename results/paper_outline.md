# 论文写作总纲与证据蓝图（Paper Outline & Evidence Blueprint）

更新日期：2026-12-16  
定位：**Applied Research（工程方法流与实证评估）**  
配套表图数据：[paper_results_tables.md](paper_results_tables.md) · [dataset description.md](dataset%20description.md) · [paper planning.md](paper%20planning.md) · [Log_2026-12-04.md](Log_2026-12-04.md)

---

## 1. 论文定位、题目备选与研究问题（RQ1–RQ4）

### 1.1 投稿定位与范围边界
- **核心定位**：面向普通单目高尔夫视频的 **2D 动作捕捉与 P1–P10 挥杆关键事件自动定位方法流**（RTMW-X 2D 全身关键点 + SwingTrace 球杆检测代理 + 证据融合与跟踪 + 独立球图像 P7 修正 + MixSTE 提升与时序联合选择 + 显式质量门控）。
- **Applied Research 四大核心论点（2026-12-09 审计收紧版）**：围绕“平均定位提升与完成度权衡、P1 系统性偏移诊断、P7 局部图像修正与待验证门控、非因果辅助空间诊断与小幅模块增益”展开，详见 [第 4 节：Applied Research 四大核心论点与数据证据支撑映射](#4-applied-research-四大核心论点与数据证据支撑映射2026-12-09-固化)。
- **明确不宣称的内容**：
  1. 不宣称“提出了新的通用姿态估计骨干网络”——RTMW-X、SwingTrace、MixSTE 均明确归属原作者，本工作贡献在于面向真实单目高尔夫视频的系统级证据融合、锚点修正与可拒绝事件定位流程。
  2. 不宣称“3D 运动学重建精度提升”——当前未做 3D 动捕真值（MPJPE / PA-MPJPE）评测，全文将精度主张严格限定在 **2D 关键点定位与时间事件定位**。
  3. 不把 GolfDB `official_1` 写成完整 1,400 段——统一采用 **策略 B** 声明（*GolfDB official split 1, 350 swings, 144 disjoint source groups, zero-shot without tuning*）。

### 1.2 备选题目
- **中文题目**：《融合人体姿态、球杆证据与时序约束的单目高尔夫挥杆关键事件自动定位方法》
- **英文题目**：*Evidence-Aware Monocular Golf Swing Event Localization via Whole-Body Pose, Club Proxies, and Temporal Anchoring*

### 1.3 研究问题（RQ1–RQ4）
| 研究问题 | 核心问题 | 主要支撑证据 | 当前状态 |
|---|---|---|---|
| **RQ1** | 所提 RTMW 融合方法流在指定外部子集上能否提高平均事件定位准确率？ | GolfDB `official_1` 全 6 事件（主结果）与 5 动态事件（补充分析）+ 强基线未做多重比较校正的描述性配对 95% CI + 任务匹配有监督基线 `SwingNet`（[T2-A/B/D、T-SwingNet](paper_results_tables.md)） | **已支撑零样本主对比并补齐 `SwingNet` 对照（P4 反超 +11.15 pp）** |
| **RQ2** | 哪些系统设计贡献了定位改善及其效应强度如何？ | RTMW 同观测受控消融：GolfDB 6 事件（[T5-A/B/C](paper_results_tables.md)，P7 全集 +4.29 pp / 触发子集 41 改善 18 恶化）+ 本地全分辨率全 10 事件（`T5_p1_p10_ablations_summary.csv`，P7 全集 +9.52 pp / 触发子集 14 改善 0 恶化，联合选择 +1.90 pp） | **GolfDB 6 事件与本地全 10 事件均已完成** |
| **RQ3** | 改善与失效集中在哪些阶段、视角与图像条件下？ | 分事件（[T3](paper_results_tables.md)）、自然视角分层（[T4-A](paper_results_tables.md)）、日志实证失败分类与 YOLO 160×160 低清崩塌（[T4-B](paper_results_tables.md)）+ 全分辨率 T6 门控与 `003/009` 负样本失败（`T6_impact_eligibility.csv`） | **GolfDB 与本地 P1–P10/T6 暂冻均已完成（`annotator_B` 待补）** |
| **RQ4** | 人体骨架与球杆检测各自在因果上贡献了什么？ | GolfDB 固定下游 2×2 因果替换（[T-Causal](paper_results_tables.md) · [F_causal](figures/F_causal_2x2_swap.png)）+ GolfSwing 辅助空间诊断（[Spatial-A/B](paper_results_tables.md)） | **已完成 GolfDB 固定下游因果因子拆解（人体主导完成率与 P2–P5，球杆主导 P7）** |

---

## 2. IMRaD 逐节写作蓝图

### Abstract（约 200–250 词）
1. **背景与痛点**：普通单目高尔夫视频存在高速杆头模糊、低分辨率、跨视角变化、瞬时触球（P7）难捕捉以及截断视频静默报错等问题，导致通用姿态/事件流程在实际应用中不稳定。
2. **方法概要**：提出一套证据感知的自动化流程，将 RTMW-X 2D 关键点、SwingTrace 球杆代理、目标轨迹平滑、图像级球运动 P7 修正以及时序约束联合选帧结合，并在骨架失真或非完整挥杆时触发显式拒绝门控。
3. **核心定量结果**：
   - 在 **GolfDB `official_1`（n=350 段，144 独立来源组，zero-shot 无调参）** 上，所提流程在全 6 事件主结果达到 **56.33% PCE@2 / 61.95% 官方容差 PCE**（完成率 **96.29%**），平均表现优于 `golfpose`（49.00%，`+7.33 pp`，描述性 95% CI `[+4.00, +10.62]`）与 `blazepose`（44.48%，`+11.86 pp`，`[+9.09, +14.57]`），同时诚实披露 `rtmw` 在全 6 事件序列全中率（`0.57%` vs `golfpose` `3.71%`）与 P7 单项 PCE@2（`72.00%` vs `77.14%`）上低于 `golfpose`。
   - **P1 系统性偏移诊断（补充分析）**：`rtmw` 在 P1 上相对 GolfDB GT 存在 `+14.0` 帧中位偏移（成因待抽样盲审原片验证，可能涉及起杆检测偏晚、waggle 处理或帧映射差异）；剔除 P1 看 **5 个动态事件（P2/P3/P4/P5/P7）** 时，达到 **67.31% PCE@2 / 74.23% 官方容差 PCE**（5-event 有序全中率 **36.29%**）。
   - **T5 消融（n=337 完成）** 显示在当前系统与数据上，独立球图像 P7 修正带来全集 P7 PCE@2 **+4.29 pp**（`67.71% → 72.00%`，All-6 `+0.76 pp`）增益，在算法触发修正的 **82 例**子集上 P7 PCE@1 从 **51.22% 提升至 79.27%（+28.05 pp）**；选帧球杆线索与联合选择各自提供约 **+0.57 pp**（约 12/2,100 事件）的小幅增益。
   - **辅助空间诊断（GolfSwing S5/S6，5 序列 3,956 帧）**：零样本 RTMW 在 `elbow_wrist` 4 关节达 **87.93% PCK@0.10**（合并中位误差 **3.88 px**），高于 BlazePose（72.82%）和 YOLO（64.89%），为不同系统在动作阶段的定位差异提供辅助诊断线索（非跨数据集因果证明）。
4. **本地全分辨率 P1–P10 与 T6 闭环（单人盲标暂冻，n=23 / 21 完整挥杆）**：在补齐 **P6/P8/P9/P10** 后，RTMW 取得 **56.19% All-10 PCE@2**（Dyn-9 **60.85%**），P6/P7/P8 分别达 **66.67% / 76.19% / 76.19%**；正式 **T6 门控** 实现 **100.0%（5/5）确认精度与 0.0% 误确认率**（`golfpose` 误确认率 50.0%），并在 `between_frames` 上覆盖 **50.0%（3/6）** 真实跨帧区间。

### 1. Introduction
- **现实问题**：高尔夫教学与自助分析需要精确提取 P1–P10 关键阶段帧，但真实单目视频（手机竖屏、YouTube 转码、截断片段）对骨架与球杆稳定性要求极高。
- **现有方案缺口**：
  1. 端到端视频分类/事件网络（如 SwingNet）缺少显式 2D/3D 骨架与拒绝边界，且与后续姿态评分脱节；
  2. 轻量检测/姿态模型（如 YOLO26n）在低清画面易发生骨架丢失；
  3. 仅依赖运动学候选常在触球瞬间（P7）因帧间运动或杆头模糊产生 1–2 帧漂移。
- **本文贡献（严格对应可验证证据）**：
  1. 构建并冻结了一套可复现的 **RTMW-X + SwingTrace + 图像级 P7 修正 + 联合时序选帧 + 显式质量门控** 证据融合单目事件定位流程（[F1](workflow_diagrams/index.html)）。
  2. 建立统一分母（失败计错）、整群 Bootstrap（按 `source_group`）与 P1 系统性偏移诊断的评估协议，证明所提流程在 GolfDB `official_1` 上提高了平均事件定位准确率，并正面报告不利单项与失效边界（回答 RQ1）。
  3. 通过同观测受控消融量化各模块的真实效应强度：图像级 P7 修正（全集 P7 `+4.29 pp`）、选帧球杆线索（`+0.57 pp`）与联合选择（`+0.57 pp`）均带来可测得但幅度温和的小幅增益（回答 RQ2）。
  4. 结合 GolfDB 分视角/失败日志分析（RQ3）与 GolfSwing 2D 分组空间诊断（RQ4），提供跨场景性能与低分辨率失效的辅助机制线索（尚待任务匹配基线与全 10 事件独立测试补齐）。

### 2. Related Work
- **高尔夫挥杆事件定位**：GolfDB（McNally et al., 2019）协议与容差设计；单目端到端事件检测 vs 基于姿态/阶段规则的方法。
- **高尔夫专用姿态与球杆感知**：GolfSwing / GolfPose（MingHanLee et al., 2024）的 Vicon 动捕投影与同域微调特点；SwingTrace 球杆检测模型（指出其随机分帧 91% 邻近泄露披露，解释为何必须按 `source_group` 分组评估）；CADDIE / GolfClub 背景。
- **通用全身姿态与 3D 提升底座**：RTMW-X（256×192, 133 点，指出 COCO-WholeBody AP 不能直接等同于挥杆事件率）、BlazePose GHUM Heavy、MixSTE。

### 3. Method（对应 **F1 系统结构图**）
1. **多源 2D 观测提取**：YOLOX 球手检测 → RTMW-X（256×192, FP32）133 点提取（核心使用 17 个身体点）+ SwingTrace YOLO11m 球杆框检测（以框中心作为球杆代理点，明确与 GolfPose 精确 `shaft/hosel` 关键点的语义差异）。
2. **目标关联与轨迹修复**：主球手身份锁定、平滑插值与缺失标记（区分直接观测 / 代理 / 估计 / 缺失）。
3. **锚点提取与独立球图像 P7 修正**：P1/P4/P7 锚点定位；在 3D 提升前利用球附近局部图像运动证据对 P7 进行独立修正，弥补运动学极值与实际击球瞬间的时间差。
4. **MixSTE 17+2 提升与联合时序选帧**：将 17 身体点 + 2 球杆代理拼装为 19 点序列进行 3D 提升；生成候选并施加单调递增、阶段间距与球杆约束的联合顺序选择（同时说明 `joint_dp` 提供显式序列约束、子帧与置信度输出）。
5. **质量门控与显式拒绝**：对骨架大段丢失、腕部上升回落未协同验证（`untrusted_p1_p10_no_corroborated_wrist_rise_and_return`）或半程截断视频输出显式失败状态，避免静默输出错误 P1–P10。

### 4. Experimental Setup & Evaluation Protocols（对应 **T1**）
- **评估资产分工**：
  1. **GolfDB `official_1`（策略 B）**：350 段 / 144 独立 `source_group` / 98,956 帧，zero-shot 评测 6 个对应事件（P1/P2/P3/P4/P5/P7）。
  2. **GolfSwing S5/S6（CUDA FP32）**：5 序列 / 3,956 帧（3 完整 + 2 截断：`S6_Swing_01`、`S6_Swing_05` 已修正 `complete_swing=false`），评测 `exported_tracked_2d` 空间精度及 CPU/CUDA 等价性。
  3. **自建全分辨率 P1–P10 集（`paper_v1`，单人盲标暂冻）**：23 个字节级唯一全分辨率视频（23 独立 `source_group`；21 完整挥杆 + 2 非典型无效负样本 `003/009`；`development_retrospective` 含 `dev_reviewed=9`、`unreviewed=14`），覆盖完整 **P1–P10** 与 **T6** 独立 P7 真值（`annotator_B` 双盲仲裁待补）。
- **基线与统计口径**：4 条本地完整工作流（`rtmw`、`golfpose`、`blazepose`、`yolo`）；失败任务保留在 PCE 分母中（不删样本）；按 `source_group` 执行 2,000 次整群 Bootstrap（seed `20261127`）计算**未做多重比较校正的描述性配对 95% CI**；报告 Fixed ±1/±2 帧与 GolfDB 官方容差两套协议。

### 5. Results（逐表挂钩）
- **5.1 主对比、基线配对检验与共同成功子集拆解（RQ1，引 [T2-A/B/D](paper_results_tables.md)）**
  - 全 6 事件主结果：`rtmw` PCE@2 **56.33%**（official **61.95%**，完成率 **96.29%**）vs `golfpose` 49.00%（`+7.33 pp [+4.00, +10.62]`）、`blazepose` 44.48%（`+11.86 pp [+9.09, +14.57]`）、`yolo` 6.67%（`+49.67 pp [+46.60, +52.67]`）。
  - **正面呈现不利单项**：`blazepose` 程序完成率最高（**98.57%** vs `rtmw` **96.29%**）；`rtmw` 在全 6 事件序列全中率（**0.57%** vs `golfpose` **3.71%**）和 P7 单事件 PCE@2（**72.00%** vs `golfpose` **77.14%**）上低于 `golfpose`。
  - **共同成功子集拆分（T2-D，拆开完成率效应与纯定位精度）**：在 `pair_rtmw_golfpose`（n=301 / 137 组；仅 `rtmw` 成 36 段 vs 仅 `golfpose` 成 5 段）上，`rtmw` All-6 为 **58.36% vs 55.98%**（`+2.38 pp [+0.11, +4.59]`）、Dyn-5 为 **69.77% vs 65.91%**（`+3.85 pp [+1.23, +6.45]`），说明全集 `+7.33 pp` 优势约 **2/3 来自完成率差距、约 1/3 来自共同成功段定位优势**；最易 60 段交集（`common_4_all`, n=60 / 41 组）上 `rtmw` vs `golfpose` 跨零（All-6 `+0.56 pp [-2.87, +4.10]`），仍领先 `blazepose`（`+8.06 pp`）与 `yolo`（`+23.89 pp`）；`n=301` 逐阶段显示 `rtmw` 领先 P3（`+7.64 pp`）/ P4（`+6.98 pp`）/ P5（`+14.29 pp`），`golfpose` 反超 P1（`+4.98 pp`）/ P7（`+13.62 pp`，88.37% vs 74.75%）。数据见 [T2_common_success_subsets.csv](../runs/external_eval/golfdb_split1_v2_tables/T2_common_success_subsets.csv)、[T2_common_success_ci.csv](../runs/external_eval/golfdb_split1_v2_tables/T2_common_success_ci.csv)、[T3_common_rtmw_golfpose_per_stage.csv](../runs/external_eval/golfdb_split1_v2_tables/T3_common_rtmw_golfpose_per_stage.csv) 与 [failure_overlap_summary.csv](../runs/external_eval/golfdb_split1_v2_tables/failure_overlap_summary.csv)。
- **5.2 P1 系统性偏移诊断与 5 动态事件补充分析（引 [T2-C & P1-Offset](paper_results_tables.md)）**
  - 量化诊断 `rtmw` 预测 P1 相对 GolfDB `Address` 存在系统性后移：中位偏移 **`+14.0` 帧**（83.09% 晚于 GT，预测 `P2-P1` 中位 9.0f vs GT 23.0f），是全 6 事件序列全中率偏低（0.57%）的直接原因。
  - **2026-12-14 帧对齐与 18 例原片核查实证**（[frame_alignment_check.json](../runs/external_eval/golfdb_split1_v2_tables/p1_audit/frame_alignment_check.json)、[p1_audit_sample_manifest.csv](../runs/external_eval/golfdb_split1_v2_tables/p1_audit/p1_audit_sample_manifest.csv)）：
    1. **排除帧映射/解码错位**：全部 **350/350** 段 `official_1` 的 `events_gt.csv` 与 `golfDB.mat`（`ev - ev[0]`）及解码 MP4 帧数零失配（`all_aligned: true`）。
    2. **量化相关与 6 档诊断图实查**（`diagnostic_sheets/`）：全集 337 例 `rtmw` 完成挥杆中 `corr(gt_p2 - gt_p1, rtmw_p1 - gt_p1) = 0.4652`，**47.18%（159/337）** 的 `gt_p2 - gt_p1 > 30` 帧。Bin 4–6（`+30f/+59f/+116f`，如 `golfdb_1232`、`golfdb_1161`、`golfdb_1224`）实片显示尽管 GolfDB §3 文字将 Address 写为起杆前一帧，但**实标 `GT P1` 常位于静止站姿中早期（常见 12 帧周期性广播/慢放抽帧脉冲）**；Bin 2–3（`+5f/+14f`，如 `golfdb_239`、`golfdb_452`）则叠加了轻微前压微动与 `rtmw` 起杆运动阈值偏保守（晚 1–4 帧触发）。18 段盲审正式占比待填写 [p1_blind_audit_template.csv](../runs/external_eval/golfdb_split1_v2_tables/p1_audit/p1_blind_audit_template.csv)（配套图见 `../runs/external_eval/golfdb_split1_v2_tables/p1_audit/blind_sheets/`）。
  - **补充分析（剔除 P1 的 5 动态事件 P2/P3/P4/P5/P7）**：`rtmw` PCE@2 达 **67.31%**（official **74.23%**，中位误差 **1.0 f**），高于 `golfpose` 57.71%（`+9.60 pp [+5.66, +13.47]`）和 `blazepose` 51.43%（`+15.89 pp [+12.61, +19.20]`），5-event 有序全中率 **36.29%**（vs 25.14% / 8.57%）。
- **5.3 分阶段、分视角与失败机制（RQ3，引 T3 / T4-A / T4-B）**
  - 分阶段（T3）：`rtmw` 在 P4（**72.86%**）与 P5（**80.00%**）表现突出，P7 为 **72.00%**（中位误差 1.0 f，低于 `golfpose` 的 77.14% / 0.0 f）。
  - 分视角（T4-A，描述性 95% CI 未做多重比较校正）：`rtmw` 在三个视角组上均取得高于 `golfpose` 与 `blazepose` 的均值（描述性 95% CI 均大于 0）：
    - `face-on`（n=114）：dyn5 PCE@2 **73.86%**（official **80.53%**），all6 `+11.99 pp` vs `golfpose`、`+17.84 pp` vs `blazepose`。
    - `down-the-line`（n=149）：dyn5 PCE@2 **69.26%**（official **78.93%**），all6 `+4.70 pp` vs `golfpose`、`+9.40 pp` vs `blazepose`。
    - `other`（n=87）：dyn5 PCE@2 **55.40%**（official **57.93%**），all6 `+5.75 pp` vs `golfpose`、`+8.24 pp` vs `blazepose`。
- **5.4 核心模块消融与图像级 P7 修正（RQ2，引 T5-A / T5-B）**
  - Replay 验证：`full_replay == full`（337 完成挥杆 × 6 事件 = 2,022 预测零帧差）。
  - 关闭图像级 P7 修正：全集 All-6 下降 `-0.76 pp [-1.37, -0.15]`、Dyn-5 `-0.91 pp [-1.64, -0.17]`，全集 `p7_pce2` 下降 **4.29 pp**（`72.00% → 67.71%`）；在算法触发修正的 **82 例**条件子集（其中 **60 例**实际改帧、**22 例**帧号不变）上，`p7_pce1` 从 **51.22% 提升至 79.27%（+28.05 pp，净增 +23 例命中 `42→65`）**、`p7_pce2` 从 **68.29% 升至 86.59%（净增 +15 例 `56→71`）**、Official 净增 +1 例（`75→76`），中位误差 1.0f $\rightarrow$ 0.0f；逐例拆分（[T5_p7_change_breakdown.csv](../runs/external_eval/golfdb_split1_v2_tables/T5_p7_change_breakdown.csv)）为 **41 例改善、18 例恶化、1 例改帧同误**（均值误差 `-0.79 f`，最大恶化 3f vs 最大改善 5f）。
  - **小幅增益与 DP 边界诚实报告**：关闭选帧球杆线索（`-0.57 pp [-1.01, -0.20]`）与关闭联合选择（`-0.57 pp [-0.90, -0.25]`，P90 从 24.0f 升至 27.0f）均呈小幅增益（约 2,100 事件中多对 12 个）；`greedy_rule_based` 与 `joint_dp` 在单帧 PCE 上差异跨零（`+0.14 pp [-0.57, +0.81]`），因此 DP 不作为主要精度创新，仅提供显式顺序约束与结构化置信度输出。
- **5.5 辅助 2D 空间定位诊断与 CUDA 迁移（RQ4，引 Spatial-A / B）**
  - GolfSwing `body12` 总 PCK@0.10：`golfpose`（依原论文 S1–S4 训练 / S5–S6 测试的标准受试者划分）96.25% vs 零样本 `rtmw` 47.27%、`blazepose` 44.86%、`yolo` 43.41%。
  - 拆解分组诊断：`hip_foot` 上零样本方法 PCK@0.10 仅为 `0.00%–0.57%`（可能混合了 Vicon 标记点解剖定义差异与自身定位误差）；而在上肢 **`elbow_wrist` 4 关节**上，零样本 `rtmw` 达 **87.93% PCK@0.10**（合并样本中位误差 3.88 px，NME 0.0355），领先 `blazepose`（72.82%，6.87 px）和 `yolo`（64.89%，7.17 px），接近 `golfpose`（90.95%，3.46 px）。
  - CUDA FP32 迁移：`golfpose`（12.54x）与 `yolo`（14.23x）启用 CUDA 后加速显著，全身 `body12` PCK@0.10 漂移分别仅 `-0.008 pp` 与 `-0.177 pp`（注：`yolo` `elbow_wrist` 漂移为 `-0.246 pp`）。
- **5.6 全分辨率 P1–P10、正式 T6 门控、10 事件 T5 消融与开发暴露对照（`paper_v1_cuda_v1`，单人盲标暂冻，引 [Paper-V1 表](paper_results_tables.md) & [F2/F4](figures/F4_qualitative_cases.png)）**
  - **全 10 事件主对比（n=21 完整挥杆 / 210 事件，21 独立 `source_group`）**：`rtmw` All-10 PCE@2 达 **56.19%**（PCE@1 `41.90%`，Dyn-9 **60.85%**，完成率 `91.30%` [21/23]），高于 `blazepose`（50.48% / Dyn-9 51.85%）、`golfpose`（37.14% / 52.17% 完成）与 `yolo`（32.38% / 47.83% 完成）；All-10 PCE@2 配对 CI：`rtmw` vs `golfpose` **`+19.05 pp [+4.76, +33.82]`**、vs `yolo` **`+23.81 pp [+12.38, +36.19]`**、vs `blazepose` `+5.71 pp [-0.95, +11.90]`（Dyn-9 vs `blazepose` **`+8.99 pp [+1.59, +15.36]`**）。
  - **补齐 P6/P8/P9/P10 逐阶段（PCE@2）**：`rtmw` 在 **P6（66.67%）**、**P7（76.19%，中位 0.0f）**、**P8（76.19%，中位 0.0f）** 保持高命中，P9 为 **47.62%**，而 **P10（Finish）** 四流程普遍偏低（`rtmw` 19.05%、`yolo` 28.57%、`blazepose` 4.76%、`golfpose` 0.00%）。
  - **正式 T6 触球门控（n=23：15 `captured` / 6 `between_frames` / 2 `absent`）**：`rtmw` **`supported_over_confirmed = 5/5`**（**Confirmation Precision 100.0%**，**Unsupported Confirmation Rate 0.0%**，Recall `33.33%`，`between_frames` 区间覆盖 **50.0% [3/6]**，中位宽度 `33.33 ms`）；`golfpose` 为 `1/2`（误确认率 **50.0%**，将 `local_w04` 跨帧误判为可评分）；`yolo` 为 `0/0`（区间覆盖 `16.67%`）；`blazepose` 固定记 `NA (unsupported)`。无效段 `003/009` 上三流程均发生 `runtime_failure`（2/2），`correct_rejection_on_unobservable_absent = 0.0%`。
  - **10 事件 T5 回放消融（`full_replay == full`，0 diffs）**：关闭图像 P7 修正使全集 P7 下降 **9.52 pp**（`76.19% → 66.67%`；触发 18 例上 **14 改善 / 0 恶化**，均值降 `1.61 f`）；关闭联合选择（`independent_selection`）使 All-10 下降 **`-1.90 pp [-3.81, -0.48]`**、Dyn-9 下降 **`-2.12 pp [-4.23, -0.53]`**。
  - **开发暴露子组对照（诚实披露）**：`dev_reviewed`（n=8）上 `rtmw` All-10 **61.25%** / Dyn-9 **65.28%**；`unreviewed`（n=13）上 `rtmw` All-10 **53.08%** / Dyn-9 **58.12%**（仍高于 `blazepose` Dyn-9 52.14%、`golfpose` 33.33%、`yolo` 24.79%），如实标明回顾性开发集存在暴露差异；[F4](figures/F4_qualitative_cases.png) Case 6–7 以固定规则展示 `unreviewed` 样本的 P6–P9 与 T6 门控实例。

### 6. Discussion & Limitations
1. **YOLO26n 160×160 崩塌作为低分辨率失效线索（RQ3）**：`yolo` 与 `rtmw` 共用相同的下游阶段选择核心，但 `yolo` 在 160×160 下因骨架丢失率过高导致完成率仅 **18.00%**（203 次 `incomplete_p1_p10_indices` + 83 次 `golfer_skeleton_lost_in_swing_window`），而 `rtmw` 保持 **96.29%**。这提示上游骨架在低分辨率下的检出稳定性是影响下游事件定位完整性的关键瓶颈之一（跨数据集因果尚需同视频后端替换验证）。
2. **P1 系统性偏移的实证拆解与 18 例分层盲审定论**：[frame_alignment_check.json](../runs/external_eval/golfdb_split1_v2_tables/p1_audit/frame_alignment_check.json) 已证实 350/350 段无帧映射或解码错位；完成 18 例分层盲审（[p1_blind_audit_reconciled.csv](../runs/external_eval/golfdb_split1_v2_tables/p1_audit/p1_blind_audit_reconciled.csv)、[p1_blind_audit_summary.json](../runs/external_eval/golfdb_split1_v2_tables/p1_audit/p1_blind_audit_summary.json)）后确认偏移为**双成分共同作用**而非单一标注误差——**18/18 例**存在一致的标注语义差（`human_p1 - gt_p1` 中位数 `+7.5 f`，Q25–Q75 `3.0–21.75 f`，人眼 vs GT PCE@2 仅 `16.67%`），且在正偏移 15 例（总偏移 `651 f`）中语义差占 **51.31%（334 f）**；同时 `rtmw` 在 **15/18 例**上亦存在真实的起杆晚触发算法偏差（`rtmw_p1 - human_p1` 中位数 `+10.5 f`，占正偏移 **48.69% / 317 f**），尤以慢动作/长上杆片段更显著（Bin 4–5 算法偏差达 `+20.0..+36.0 f`），而 `has_waggle` 仅 `1/18`。
3. **球杆代理短板与非因果机制边界**：在 GolfSwing 室内暗幕布背景下，RTMW 所用 SwingTrace 的 `shaft_axis` 有效覆盖率仅 **13.85%**（`club_shaft_hosel` 32.66%），而 `golfpose`/`yolo` 接近 100%。本文不因 GolfDB 表现就声称“上肢骨架决定全部胜出”，仅将上肢空间诊断与球杆低覆盖率并列为机制线索与短板边界。
4. **局限性与后续预案**：
   - **策略 B（GolfDB 1/4 折）**：仅代表 `official_1` 阶段性外部范围，不对未运行的 `official_2..4` 提前作结论保证；
   - **单人盲标暂冻与回顾性暴露**：当前 `paper_v1` 全分辨率结果基于 `annotator_A` 暂冻真值与回顾性语料（`dev_reviewed=8` vs `unreviewed=13` 存在约 7–8 pp 暴露差），后续可补 `annotator_B` 双盲仲裁及独立新采测试集；
   - **3D 精度边界**：未做 3D 动捕真值（MPJPE / PA-MPJPE）评测，全文主张严格限定在 2D 关键点与时间事件定位。

---

## 3. Claims-to-Evidence 核查表（写作红线）

| 论文核心主张 | 支撑表图 | 当前状态 | 写作红线（禁止越界表述） |
|---|---|---|---|
| 所提 RTMW 流程在指定外部子集上提高平均事件定位准确率 | T2-A / T2-B / T2-D | **已冻结支撑** | 必须写明 *GolfDB official split 1 (n=350, zero-shot)*、未做多重比较校正的描述性 CI 与全样本 vs 共同成功子集拆分（n=301：`+2.38 pp` All-6 / `+3.85 pp` Dyn-5）；正面报告 P7（72.00% < 77.14%）与 6 事件序列全中率（0.57% < 3.71%）低于 `golfpose`，且完成率低于 `blazepose` |
| P1 存在 `+14 f` 系统性偏移，Dynamic-5 作为补充分析表现较好 | T2-C / P1-Offset / `p1_audit/` | **已完成 18 例分层盲审归因** | 保留 All-6 主结果、Dynamic-5 标为补充分析；已排除帧号错位（350/350 零失配），18 例盲审证实双成分归因（`human_p1 > gt_p1` 占 18/18、正偏移占 51.31%；`rtmw` 晚触发占 48.69%，vs `human_p1` 中位 `+10.5 f`），严禁将偏差 100% 归咎于 GolfDB 标注误差 |
| 独立球图像 P7 修正、球杆线索与联合选择带来可测得增益 | T5-A / T5-B | **已冻结支撑（6 事件）** | 必须突出全集 P7 PCE@2 增益为 `+4.29 pp`（82 例子集净增 `+23` @1 / `+15` @2 属触发条件结果；逐例改善/恶化拆分待 `E:` 重跑 `ablate.py`）；明确 `-0.57 pp` 属小幅增益、`greedy` vs `joint_dp` 差异跨零，DP 不作为精度创新；全 10 事件（含 P6/P8）待 P0-3 |
| 跨视角（FO/DTL/Other）一致保持均值领先；低清下 `yolo` 完成率崩塌 | T3 / T4-A / T4-B | **已冻结支撑** | 描述性 CI 未做多重校正，不用“全部统计显著”；不预判未跑的 `official_2..4`；未有 GT 前不把失败自动等同于“正确拒绝” |
| 上肢肘/腕空间精度与球杆覆盖率提供辅助诊断线索 | Spatial-A / Spatial-B | **仅作辅助诊断** | 明确 GolfSwing 与 GolfDB 异源且多环节同时改变，不作因果归因；不把 `hip_foot` 全归因于定义差异；不将 GolfPose 的 S1–S4/S5–S6 划分称为测试泄漏；注明 `exported_tracked_2d` 与 YOLO `elbow_wrist` CUDA 漂移 `-0.246 pp` |
| 完整 **P1–P10** 自动采集准确度、独立测试泛化与 P7 触球资格门控 | Paper-V1 T2/T3/T6/T5-10 / F2(b) / F4(6–7) | **单人盲标暂冻完成（`annotator_B` 待补）** | 必须标明单人暂冻真值（`annotator_A`）与 `development_retrospective` 口径，并正面披露 `dev_reviewed`（61.25%）vs `unreviewed`（53.08%）暴露差及 `003/009` 为 `runtime_failure`（`correct_rejection=0%`）；不宣称已完成独立前瞻测试集 |
| 3D 运动学角度/关节误差改善 | P2-3（未做） | **主动收窄** | 不宣称 3D 重建精度提升，MixSTE 仅作流程组件介绍 |

---

## 4. Applied Research 四大核心论点与数据证据支撑映射（2026-12-09 审计收紧版）

为避免报告退化为单纯的“四套工作流跑分对比”，同时确保每项主张严格匹配实测证据边界，全篇围绕“证据融合的单目挥杆事件定位系统如何在指定外部子集上提高平均定位准确率，并诚实量化小幅模块增益、不利单项与失效边界”组织成以下四个收紧后的核心论点。

### 4.1 总览映射表

| 核心论点 | Applied Research 主题意义 | 已冻结硬证据（可直接入文） | 待 P0-3 / 后续补强证据 | 写作落位 |
|---|---|---|---|---|
| **论点 1：平均定位提升与完成度权衡** | 比较不同工作流在平均事件精度、完成率、单项精度与序列全中率之间的真实权衡（不把高完成率直接等同于“全面更可靠”） | [T2-A/B/D](paper_results_tables.md)、[T4-B](paper_results_tables.md)、[T2_common_success_subsets.csv](../runs/external_eval/golfdb_split1_v2_tables/T2_common_success_subsets.csv)、[T2_common_success_ci.csv](../runs/external_eval/golfdb_split1_v2_tables/T2_common_success_ci.csv)、[failure_overlap_summary.csv](../runs/external_eval/golfdb_split1_v2_tables/failure_overlap_summary.csv)、[F3](figures/F3_accuracy_latency.png)、[F4](figures/F4_qualitative_cases.png)、[paper_v1 runs.csv](../runs/paper_v1_cuda_v1_tables/runs.csv) | P0-3 全分辨率共同成功子集、错误接受/拒绝、`qualified assessment rate` | Introduction、Results 5.1/5.3/5.6、Discussion 6.1 |
| **论点 2：P1 系统性偏移诊断与双口径拆解** | 量化 P1 系统性后移对序列全中率的压低效应，保留 All-6 主结果并以 Dynamic-5 作补充分析，用帧对齐核验与 18 例盲审双成分归因排除错帧并拆分语义差与算法晚触发 | [T2-C / P1-Offset](paper_results_tables.md)、[T3](paper_results_tables.md)、[frame_alignment_check.json](../runs/external_eval/golfdb_split1_v2_tables/p1_audit/frame_alignment_check.json)、[p1_blind_audit_reconciled.csv](../runs/external_eval/golfdb_split1_v2_tables/p1_audit/p1_blind_audit_reconciled.csv)、[p1_blind_audit_summary.json](../runs/external_eval/golfdb_split1_v2_tables/p1_audit/p1_blind_audit_summary.json)、[F2](figures/F2_stage_heatmap.png)、[F4](figures/F4_qualitative_cases.png)（`golfdb_1338`） | P0-3 自建全 10 事件评测 | Protocol、Results 5.2、Discussion 6.2 |
| **论点 3：P7 局部图像修正增益与待验证门控** | 展示独立球图像证据对当前系统 P7 定位带来的平均增益，并将自身判定的帧间候选状态留待人工真值检验 | [T5-A/B](paper_results_tables.md)、[T5_p7_image_correction_subset.csv](../runs/external_eval/golfdb_split1_v2_tables/T5_p7_image_correction_subset.csv)、[T5_ablations_config.json](../runs/external_eval/golfdb_split1_v2_tables/T5_ablations_config.json)、[F2b](figures/F2b_view_and_ablation.png)、[F4](figures/F4_qualitative_cases.png)（`golfdb_823`）、[Log §8](Log_2026-12-04.md#L214) | 接回 `E:` 重跑 [ablate.py](../benchmarks/external_eval/ablate.py) 导出逐例 `improved/worsened`；P0-3 `p7_gt.csv` 双人盲标后的 T6 正式指标 | Method 3.3、Results 5.4/5.6、Discussion |
| **论点 4：非因果辅助空间诊断与小幅模块增益** | 坦诚区分小幅消融增益（约 0.57 pp）与多因素跨数据集空间线索，不作过度因果归因 | [Spatial-A/B](paper_results_tables.md)、[T4-A/B](paper_results_tables.md)、[T5-A](paper_results_tables.md)、[F4b](figures/F4b_spatial_overlay.png) | 全 10 事件（含 P6/P8）逐样本消融；固定下游后端替换或同视频空间–事件关联 | Results 5.4/5.5、Discussion 6.1/6.3、Limitations |

---

### 4.2 逐条支撑策略与写作红线

1. **论点 1：平均定位提升与完成度权衡（不将高完成率等同于“可靠部署”）**
   - **已冻结数据支撑**：
     - **GolfDB `official_1`（n=350, 144 `source_group`，T2-A/B, T4-B, F3）**：`rtmw` 完成率 **96.29%（337/350）**，All-6 PCE@2 **56.33%**（Official **61.95%**）、Dyn-5 PCE@2 **67.31%**（Official **74.23%**），平均事件定位表现优于 `golfpose`（87.43%，失败 44 例；All-6 `+7.33 pp [+4.00, +10.62]`，Dyn-5 `+9.60 pp [+5.66, +13.47]`，描述性 95% CI 未做多重校正）。
     - **正面呈现不利单项与基线对照**：完成率最高的是 `blazepose`（**98.57%**，345/350），但其 Dyn-5 PCE@2 落后 `rtmw` `15.89 pp`、`5-Event Valid Seq@2` 仅 **8.57%**（vs `rtmw` **36.29%**），且无 T6 触球门控（`NA (unsupported)`）；`yolo` 在 160×160 下完成率崩塌至 **18.00%**（失败 287 例），[F3](figures/F3_accuracy_latency.png) 说明其低 E2E 耗时源于早退失败。同时必须正面披露 `rtmw` 的两项不利结果：**P7 PCE@2（72.00%）低于 `golfpose`（77.14%），且全 6 事件完整正确序列率（0.57%）低于 `golfpose`（3.71%）**。
     - **全分辨率完成率与显式拒绝信号（`paper_v1_cuda_v1`，n=23，不涉预测帧号）**：`rtmw` 完成 **21/23（91.30%）**、`blazepose` **22/23（95.65%）**，而 `golfpose` **12/23（52.17%）**、`yolo` **11/23（47.83%）**；GolfSwing 截断片段 `S6_Swing_01`/`S6_Swing_05` 在修正 `complete_swing=false` 后，4 工作流均按预期拒绝 P1–P10 导出。
   - **待 P0-3 补强**：双人盲标及冻后独立测试集完成后，并列报告全样本 PCE、共同成功子集准确率、错误接受与错误拒绝（未有独立 GT 前，失败运行不能自动称作“正确拒绝”）。
   - **写作红线**：只写“RTMW 提高了平均事件定位表现”，不概括为“各阶段和完整序列均更可靠”；所有失败留在 PCE 分母中；`blazepose` 固定记 `NA (unsupported)`。

2. **论点 2：P1 系统性偏移诊断与双口径拆解（保留 All-6 主结果）**
   - **已冻结数据支撑**：
     - **偏移方向与幅度量化（T2-C & P1-Offset）**：GolfDB GT 的 `P2-P1` 中位间隔为 **23.0 f**，而 `rtmw` 预测 `P2-P1` 中位间隔为 **9.0 f**（`golfpose` 13.0 f、`yolo` 8.0 f）；有符号偏移 `predicted_p1 - gt_p1` 中位数 `rtmw` 为 **`+14.0 f`（Q25–Q75: `6.0–36.0`，`83.09%` 晚于 GT）**、`golfpose` 为 **`+11.0 f`（`90.52%` 晚于 GT）**、`blazepose` 为 **`+5.0 f`（`60.87%` 晚于 GT）**。
     - **双口径对比（T2-A vs T2-C, T3, F2）**：P1 偏移直接将四工作流 P1 单事件 PCE@2 压低至 `1.43%–9.71%`，并使 `6-Event Valid Seq@2` 降至 `0.57%–3.71%`。剔除 P1 的 **5 动态事件补充分析（P2/P3/P4/P5/P7）** 上，`rtmw` 达 **67.31% PCE@2**（`5-Event Valid Seq@2` **36.29%**），P4/P5/P7 单事件达 **72.86% / 80.00% / 72.00%**。
     - **固定规则视觉样本（F4）**：`golfdb_1338`（DTL）按 `predicted_p1 - gt_p1 == +14`（全集样本中位数）且 Dyn-5 误差 ≤1 f 选取。
   - **18 例原片分层盲审归因（`p1_audit/` 已完成）**：依据 [GolfDB 原论文 §3](https://arxiv.org/html/1903.06528#S3)，`Address` 理论上定义为正式上杆动作开始可见前一帧，但 18 例盲审对照（[p1_blind_audit_summary.json](../runs/external_eval/golfdb_split1_v2_tables/p1_audit/p1_blind_audit_summary.json)）揭示了**双成分共同作用**：
     1. **一致的标注语义/选帧差（51.31%）**：**18/18 例（100.0%）**人眼判定的正式起杆前最后一帧静止帧均晚于 GolfDB `gt_p1`（`semantic_gap = human_p1 - gt_p1` 中位数 **`+7.5 f`**，Q25–Q75 `3.0–21.75 f`，范围 `1..92 f`；人眼 vs `gt_p1` 的 PCE@2 仅 **16.67%**），且长前导极端偏移档（Bin 6）语义差中位数达 `+86.0 f`（占总偏移 `62.01%`）。
     2. **真实的算法起杆晚触发偏差（48.69%）**：即使以人眼 `human_p1` 为基准，`rtmw` 仍在 **15/18 例**上触发偏晚（`rtmw_algo_err = rtmw_p1 - human_p1` 中位数 **`+10.5 f`**，Q25–Q75 `2.25–25.75 f`，vs `human_p1` PCE@2 仅 **11.11%** [2/18]，而 `golfpose` vs `human_p1` 中位 `+5.0 f`、PCE@2 **31.25%** [5/16]）；在慢动作/长上杆片段（Bin 4–5，`gt_p2 - human_p1` 中位 31–65 f）中，`rtmw` 算法晚触发占总偏移 `60.80%–63.33%`。`has_waggle` 仅 `1/18`（`golfdb_1258`）。
   - **写作红线**：All-6 必须保留为主结果，Dynamic-5 明确标为补充分析；如实报告“GT 偏早语义差（51.31%）与 RTMW 算法起杆晚触发（48.69%）共同导致 P1 偏移”，严禁宣称“100% 是 GolfDB 标注误差”。

3. **论点 3：P7 局部图像修正增益与待验证门控（不夸大不可替代性）**
   - **已冻结数据支撑**：
     - **全集增益与条件子集对比（T5-A / T5-B, F2b, F4）**：在 337 例完成挥杆上移除 `no_image_p7_correction` 使全集 P7 PCE@2 下降 **4.29 pp**（`72.00% → 67.71%`），All-6 下降 `-0.76 pp [-1.37, -0.15]`、Dyn-5 `-0.91 pp [-1.64, -0.17]`；在算法触发修正的 **82 例**条件子集（60 例改帧）上，P7 **PCE@1 从 51.22% 升至 79.27%（+28.05 pp）**、**PCE@2 从 68.29% 升至 86.59%（+18.29 pp）**（中位误差 1.0 f → 0.0 f）；[F4](figures/F4_qualitative_cases.png) `golfdb_823` 给出 `f231 (-4f) → f235 (0f)` 实例。
     - **待验证的帧间候选输出（[Log §8](Log_2026-12-04.md#L214)）**：在 `paper_v1_cuda_v1` 的 21 例 `rtmw` 完成挥杆中，**系统自身**将 `impact_assessment` 判为 `observed_contact_candidate (eligible=True)` 5 例、`bracketed_between_frames (False)` 10 例、`unconfirmed (False)` 6 例。注：上述状态属于算法自输出，**尚待独立人工 P7 真值验证**，不能直接证明真实视频中的帧间触球比例。
   - **待 P0-3 补强**：补充修正前后改善/恶化/不变样本计数，并在完成 `p7_gt.csv` 双人盲标后用修复后的 `evaluate_p1_p10_t6.py` 计算正式确认精度、召回与区间覆盖。
   - **写作红线**：只写“在当前系统和数据上带来全集 P7 +4.29 pp 平均增益（触发子集 +28.05 pp）”，不写“不可替代”；严格区分 T5 帧号修正与 T6 评分资格 gate。

4. **论点 4：非因果辅助空间诊断与小幅模块增益（不回避短板、不做跨数据集因果归因）**
   - **已冻结数据支撑**：
     - **消融效应强度分层（T5-A）**：移除选帧球杆线索（`-0.57 pp [-1.01, -0.20]`）与移除联合选择（`-0.57 pp [-0.90, -0.25]`，P90 从 24.0 f 恶化至 27.0 f）均呈统计显著但幅度温和的**小幅增益**（相当于 2,100 个事件中约少对 12 个）；`greedy_rule_based` 与 `joint_dp` 单帧 PCE 差异跨零（`+0.14 pp [-0.57, +0.81]`），DP 不承担主要精度创新。
     - **非因果辅助空间诊断（Spatial-A/B & F4b）**：在 GolfSwing（与 GolfDB 样本不同且四工作流同时改变了多个组件）上，`golfpose` 按原论文 S1–S4 训练 / S5–S6 测试标准划分取得 `body12` PCK@0.10 **96.25%**；零样本方法 `hip_foot` 为 **0.00%–0.57%**（可能混合了动捕骨盆/踝标记点定义差异与定位误差），而在 `elbow_wrist` 上 `rtmw` 达 **87.93% PCK@0.10**（合并样本中位 3.88 px；`golfswing_v1` 四关节各自中位数均值 3.97 px），高于 `blazepose`（72.82%）和 `yolo`（64.89%）。同时暗幕布下 SwingTrace 的 `shaft_axis` 覆盖率仅 **13.85%**（`club_shaft_hosel` 32.66%）。
     - **多视角描述性分布（T4-A）**：在三个视角上 `rtmw` 均值均高于 `golfpose` 与 `blazepose`（未做多重比较校正的描述性 95% CI 均大于 0），暂作分条件描述性呈现，不对未跑的 `official_2..4` 提前作结论保证。
   - **待 P0-3 补强**：将消融推广至完整 P1–P10（重点检验 P6/P8）并保存逐样本消融预测；如保留骨架机制主张，需补固定下游的后端替换或同视频空间–事件关联。
   - **写作红线**：明确 GolfSwing 为辅助空间诊断（`exported_tracked_2d`），不声称“已证明 GolfDB 胜出主要来自上肢骨架”；不把 GolfPose 标准受试者划分称为不公平或测试泄漏。

---

## 5. 论文数据与图表资产位置总索引（File Location Index）

以下相对路径均以本文件所在目录（`results/`）为基准，写作与审稿核查时按类别直达对应文件：

### 5.1 正式定量汇总表与数据源 CSV（`runs/` 属本地已忽略归档，未入 git）
- **汇总主表 Markdown**：[paper_results_tables.md](paper_results_tables.md)（由 [build_paper_tables.py](../benchmarks/external_eval/build_paper_tables.py) 自动生成，含 T1–T5 / T2-D / Spatial-A/B）。
- **GolfDB `official_1` 主表与配对 CI**：[T2_events.csv](../runs/external_eval/golfdb_split1_v2_tables/T2_events.csv)、[T2_strong_baselines_ci.csv](../runs/external_eval/golfdb_split1_v2_tables/T2_strong_baselines_ci.csv)、[T2_dynamic5_events.csv](../runs/external_eval/golfdb_split1_v2_tables/T2_dynamic5_events.csv)、[P1_semantic_offset_analysis.csv](../runs/external_eval/golfdb_split1_v2_tables/P1_semantic_offset_analysis.csv)、[T3_events.csv](../runs/external_eval/golfdb_split1_v2_tables/T3_events.csv)。
- **GolfDB 共同成功子集与重合统计（T2-D）**：[T2_common_success_subsets.csv](../runs/external_eval/golfdb_split1_v2_tables/T2_common_success_subsets.csv)、[T2_common_success_ci.csv](../runs/external_eval/golfdb_split1_v2_tables/T2_common_success_ci.csv)、[T3_common_rtmw_golfpose_per_stage.csv](../runs/external_eval/golfdb_split1_v2_tables/T3_common_rtmw_golfpose_per_stage.csv)、[failure_overlap_summary.csv](../runs/external_eval/golfdb_split1_v2_tables/failure_overlap_summary.csv)。
- **GolfDB 视角分层、失败归因、T5 消融、因果 2×2 与 SwingNet**：[T4_golfdb_view_stratified.csv](../runs/external_eval/golfdb_split1_v2_tables/T4_golfdb_view_stratified.csv)、[T4_golfdb_view_ci.csv](../runs/external_eval/golfdb_split1_v2_tables/T4_golfdb_view_ci.csv)、[failure_cause_breakdown.csv](../runs/external_eval/golfdb_split1_v2_tables/failure_cause_breakdown.csv)、[T5_ablations_summary.csv](../runs/external_eval/golfdb_split1_v2_tables/T5_ablations_summary.csv)、[T5_p7_image_correction_subset.csv](../runs/external_eval/golfdb_split1_v2_tables/T5_p7_image_correction_subset.csv)、[T5_p7_change_breakdown.csv](../runs/external_eval/golfdb_split1_v2_tables/T5_p7_change_breakdown.csv)、[T_causal_2x2_summary.csv](../runs/external_eval/golfdb_split1_v2_tables/T_causal_2x2_summary.csv)、[T_causal_2x2_ci.csv](../runs/external_eval/golfdb_split1_v2_tables/T_causal_2x2_ci.csv)、[T_swingnet_golfdb_split1.csv](../runs/external_eval/golfdb_split1_v2_tables/T_swingnet_golfdb_split1.csv)、[T_swingnet_vs_rtmw_ci.csv](../runs/external_eval/golfdb_split1_v2_tables/T_swingnet_vs_rtmw_ci.csv)。
- **GolfSwing S5/S6 空间诊断**：[spatial_subgroup_summary.csv](../runs/external_eval/golfswing_cuda_v1_tables/spatial_subgroup_summary.csv)、[cpu_vs_cuda_comparison.csv](../runs/external_eval/golfswing_cuda_v1_tables/cpu_vs_cuda_comparison.csv)、[spatial_metrics.csv](../runs/external_eval/golfswing_cuda_v1_tables/spatial_metrics.csv)。
- **全分辨率 `paper_v1` 清单、暂冻真值、10 事件评测与 T5-10 消融**：[manifest.csv](../benchmarks/paper_v1/manifest.csv)、[events_gt.csv](../benchmarks/paper_v1/events_gt.csv)、[p7_gt.csv](../benchmarks/paper_v1/p7_gt.csv)、[T2_p1_p10_events.csv](../runs/paper_v1_cuda_v1_tables/T2_p1_p10_events.csv)、[T3_p1_p10_per_stage.csv](../runs/paper_v1_cuda_v1_tables/T3_p1_p10_per_stage.csv)、[T6_impact_eligibility.csv](../runs/paper_v1_cuda_v1_tables/T6_impact_eligibility.csv)、[T5_p1_p10_ablations_summary.csv](../runs/paper_v1_cuda_v1_tables/T5_p1_p10_ablations_summary.csv)、[T2_p1_p10_exposure_subgroup.csv](../runs/paper_v1_cuda_v1_tables/T2_p1_p10_exposure_subgroup.csv)、[runs.csv](../runs/paper_v1_cuda_v1_tables/runs.csv)。

### 5.2 正文图表与辅助诊断图像（图注说明见 [figures/README.md](figures/README.md)）
- **F1 系统架构交互图册**：[workflow_diagrams/index.html](workflow_diagrams/index.html) · [workflow_diagrams/README.md](workflow_diagrams/README.md)（静态 PNG/SVG 位于 `results/workflow_diagrams/`）。
- **F2–F4b 正文图表（`.png` + `.pdf` 位于 `results/figures/`，已入 git）**：
  - [F2_stage_heatmap.png](figures/F2_stage_heatmap.png) · [F2_stage_heatmap.pdf](figures/F2_stage_heatmap.pdf)
  - [F2b_view_and_ablation.png](figures/F2b_view_and_ablation.png) · [F2b_view_and_ablation.pdf](figures/F2b_view_and_ablation.pdf)
  - [F3_accuracy_latency.png](figures/F3_accuracy_latency.png) · [F3_accuracy_latency.pdf](figures/F3_accuracy_latency.pdf)
  - [F4_qualitative_cases.png](figures/F4_qualitative_cases.png) · [F4_qualitative_cases.pdf](figures/F4_qualitative_cases.pdf)
  - [F4b_spatial_overlay.png](figures/F4b_spatial_overlay.png) · [F4b_spatial_overlay.pdf](figures/F4b_spatial_overlay.pdf)
- **P1 偏移核验与 18 例诊断/盲审图像（位于 `../runs/external_eval/golfdb_split1_v2_tables/p1_audit/`）**：
  - 对齐与抽样表：[frame_alignment_check.json](../runs/external_eval/golfdb_split1_v2_tables/p1_audit/frame_alignment_check.json)、[p1_audit_sample_manifest.csv](../runs/external_eval/golfdb_split1_v2_tables/p1_audit/p1_audit_sample_manifest.csv)、[p1_blind_audit_template.csv](../runs/external_eval/golfdb_split1_v2_tables/p1_audit/p1_blind_audit_template.csv)
  - 6 档代表诊断图：[golfdb_1258_diag.png](../runs/external_eval/golfdb_split1_v2_tables/p1_audit/diagnostic_sheets/golfdb_1258_diag.png)、[golfdb_239_diag.png](../runs/external_eval/golfdb_split1_v2_tables/p1_audit/diagnostic_sheets/golfdb_239_diag.png)、[golfdb_452_diag.png](../runs/external_eval/golfdb_split1_v2_tables/p1_audit/diagnostic_sheets/golfdb_452_diag.png)、[golfdb_1232_diag.png](../runs/external_eval/golfdb_split1_v2_tables/p1_audit/diagnostic_sheets/golfdb_1232_diag.png)、[golfdb_1161_diag.png](../runs/external_eval/golfdb_split1_v2_tables/p1_audit/diagnostic_sheets/golfdb_1161_diag.png)、[golfdb_1224_diag.png](../runs/external_eval/golfdb_split1_v2_tables/p1_audit/diagnostic_sheets/golfdb_1224_diag.png)（共 18 张置于 `diagnostic_sheets/`，对应 18 张纯原片盲审表置于 `blind_sheets/`）。

### 5.3 离线大体积原始产物（需挂载 `E:` 盘后访问）
- `E:\Golf_Posture_runs\golfdb_split1_v2`（350 段四工作流原始产物，用于重跑 [ablate.py](../benchmarks/external_eval/ablate.py) 导出 `T5_ablation_predictions.csv` 与 `T5_p7_change_breakdown.csv`）
- `E:\Golf_Posture_runs\paper_v1_cuda_v1`（23 段全分辨率四工作流原始产物，用于 P0-3 评测与 10 事件消融）
- `E:\Golf_Posture_runs\paper_v1_review_sheets`（`inspect_video.py` 导出的全分辨率盲标抽帧表目录）
