# Paper Figures and Tables Preparation Guide

初版：2026-11-18；事件定位方法论文路线更新：2026-11-20  
适用项目：Golf_Posture  
上位规划：[paper planning.md](paper%20planning.md)

> [!NOTE] 进展同步（2026-12-14）
> 正式外部基准汇总表（含 **T2-D 共同成功子集**）已自动生成于 [paper_results_tables.md](paper_results_tables.md)，写作蓝图与资产位置总索引见 [paper_outline.md](paper_outline.md)，全流程审计日志见 [Log_2026-12-04.md](Log_2026-12-04.md)。下表已同步标出各项交付物的当前完成状态；原文第 2–9 节规划细节保持不变。

本指南服务于“提出并验证提高挥杆阶段关键事件定位精度的方法流”。主证据为事件定位主比较、逐阶段结果和核心模块消融；人体空间精度、三维、评分与速度按主张补充。文中数量和变体是实验规划，不是已完成结果；本次只更新说明，不新增实验、CLI 开关或实测数字。

文档分工：[研究问题与写作主线](paper%20planning.md)、[数据与官方成绩引用规则](dataset%20description.md)、[T1 历史库存](paper%20T1%20data.md)、[T2 开发试验](paper%20T2%20data.md)。

## 1. 最终交付物总览

4–6 页 short paper 的正文不必塞下所有表图，但实验材料应完整准备，再按投稿篇幅合并。

| 编号 | 交付物 | 回答的问题 | 正文建议 | 当前状态（2026-12-14） |
|---|---|---|---|---|
| T1 | 数据组成与标注统计表 | 到底在多少独立数据上测试？ | 必须 | **部分完成**（GolfDB `official_1` 与 GolfSwing 已冻结；自建 23 段已去重运行，自然属性与 P1–P10 待 P0-3） |
| T2 | 所提方法与基线主结果 | 阶段定位精度是否提高，覆盖率如何？ | 必须 | **外部基准已完成**（GolfDB `official_1` 策略 B + 描述性 CI + **T2-D 共同成功子集** + P1 帧对齐/18 例诊断；自建全 10 事件待 P0-3） |
| T3 | 分阶段结果表 | 优势集中在哪些 P 位置？ | 可与 F2 二选一 | **外部 6 事件已完成**（含 `pair_rtmw_golfpose` 共同成功逐阶段拆解；P6/P8/P9/P10 待 P0-3） |
| T4 | 自然困难条件与受控退化表 | 换条件后是否可靠？ | 正文精简，完整表补充材料 | **视角分层已完成**（GolfDB FO/DTL/Other + 失败归因；多人/遮挡待 P0-3；受控退化为 P2） |
| T5 | 核心模块消融 | 哪个提出的机制带来了改善？ | 核心贡献涉及的模块必须 | **汇总已完成，逐例拆分待 `E:` 重跑**（RTMW `official_1` 337 段 replay + 82 例净增数据；`ablate.py` 已升级支持逐例拆分，待挂回 `E:` 补跑并扩至 P1–P10） |
| T6 | P7 证据与评分资格表 | 模型是否会把近似帧说成真实触球？ | 可与案例图结合 | **脚本已修复，待 P0-3 盲标**（[evaluate_p1_p10_t6.py](../benchmarks/paper_v1/evaluate_p1_p10_t6.py) 已对齐覆盖率分母并严格分离失败与拒绝） |
| T7 | 耗时与资源明细表 | 速度差来自哪里？ | 明细放补充材料 | **P2 可选**（已有 GolfSwing CPU vs CUDA 端到端对比，分阶段计时待测） |
| F1 | 系统结构图 | 数据怎样流过系统？ | 必须 | **已完成**（[workflow_diagrams/index.html](workflow_diagrams/index.html)） |
| F2 | 四方法 × P1–P10 热图 | 阶段差异是否一致？ | 推荐 | **外部 6 事件版已生成**（[F2_stage_heatmap.png](figures/F2_stage_heatmap.png) + [F2b](figures/F2b_view_and_ablation.png)；P0-3 后补全 P1–P10） |
| F3 | 准确率—耗时散点图 | 定位方法的部署成本是多少？ | 辅助，不要求 Pareto 最优 | **部署对比版已生成**（[F3_accuracy_latency.png](figures/F3_accuracy_latency.png)，含 GolfDB 同集与 GolfSwing CPU→CUDA） |
| F4 | 成功、失败与拒绝案例图 | 数字背后的可见证据是什么？ | 必须 | **外部基准版 + P1 诊断图已生成**（[F4_qualitative_cases.png](figures/F4_qualitative_cases.png) + [F4b_spatial_overlay.png](figures/F4b_spatial_overlay.png) + `runs/.../p1_audit/` 18 例诊断/盲审图；P0-3 后补本地高清案例） |
| F5 | 退化强度—性能曲线 | 性能怎样随退化改变？ | 推荐，篇幅不足放补充材料 | **P2 可选** |

优先顺序：T1/F1 → 同版本 pilot 与消融配置验收 → T2/T3/F2 + T5 → F4/自然条件分析 → 按主张补 T6、空间子表、T7/F3 和 F5。缺少核心消融时收窄为系统组合效果，不能先以速度或视觉案例替代机制证据。

## 2. 正式运行前的总检查清单

### 2.1 数据与样本单位

- [ ] 从字节级唯一文件中选代表文件；001/006 以及用户视频重复组只保留一个正式入口。
- [ ] 继续排查同一挥杆的转码、缩放、不同剪辑和慢放版本。
- [ ] 每次独立挥杆有 `swing_id`，不同文件版本映射到同一 `swing_id`。
- [ ] 填写 `golfer_id`、`session_id`、`original_source_id`；不知道时记 unknown，不按文件名假设独立。
- [ ] 若一个文件包含多次挥杆，先定义确定性分段协议；所有方法使用相同分段。
- [ ] 标记完整性、视角、多人、遮挡、球杆质量、球可观测性、球手像素高度及剪辑情况。
- [ ] 记录哪些视频已用于开发、阈值修改、人工复核或模型训练。
- [ ] 已看过并用于修改算法的视频留在 development/retrospective 集，不能事后称为 unseen test。
- [ ] 生成正式样本清单并冻结；算法失败后不能为提升结果临时删除视频。

上一轮审计为 29 个视频文件、23 个字节级唯一文件，其中用户视频仅有 3 个唯一文件。该数字是文件层面的，正式论文样本量仍取决于独立挥杆和来源复核。

### 2.2 标注与时间

- [ ] P1–P10 的操作性定义写成标注手册；P1 起杆边界、P4 顶点、P10 收杆边界尤其要统一。
- [ ] P5 单帧代表事件与 P4→P6 区间分别记录，不能混为一个评价对象。
- [ ] 使用零基帧号；人工工具若从 1 开始，导出时明确换算。
- [ ] 每帧建立统一 `frame_index → presentation timestamp` 映射。
- [ ] 时间戳检查非负、单调、重复/异常值、回退规则及变帧率；保存异常标志。
- [ ] 区分容器播放时间与真实运动时间；慢放倍率未知时，不报告真实挥杆速度或物理运动持续时间。
- [ ] 每个事件标记 visible / between_frames / absent / unobservable。
- [ ] 两人独立标阶段，隐藏预测与方法名；保留仲裁前标签和最终仲裁标签。
- [ ] 若保留人体/球杆精度主张，空间子集包含 12 个共同身体关节、可见性、目标身份、可见杆头区域和可确定的杆身方向；仅做事件定位主张时标明该子集为辅助。
- [ ] 原片未捕获实际接触时，P7 仅标时间区间，不凭插值制作触球姿态真值。

### 2.3 代码、环境与设备

- [ ] 固定代码版本；有未提交修改时同时保存 tracked diff 和所需 untracked 源文件快照。
- [ ] 保存每个环境的 Python 版本和依赖版本。
- [ ] 所有权重记录路径与 SHA256；RTMW2D、旧 RTMW3D、旧 ViTPose 球杆结果分开。
- [ ] 为四工作流分别保存完整配置，包含融合、ROI、球杆跟踪、平滑、flip test、阈值和精度。
- [ ] 默认主实验自动 ROI、自动视角、自动惯用手；人工辅助另列配置。
- [ ] 验证每个模型实际使用的设备；旧工作流不能假设接受 RTMW 的 `--device` 参数。
- [ ] 决定 CPU-only 受控对照和/或本机推荐部署配置；不同配置分表或清楚分列。
- [ ] 同一台机器串行运行，不同时启动四个模型做计时。
- [ ] 固定线程数、渲染策略、输入完整长度及缓存规则。
- [ ] 模型权重和环境准备完成后再计时，首次下载不进入常规推理时间。
- [ ] 预先定义 timeout、初始化失败、OOM、预期拒绝、异常失败的记录规则。

### 2.4 统一评估与记录

- [ ] 结果键包含 experiment/config/workflow/swing/run/repeat，不能只按 clip 名保存。
- [ ] 每个计划任务都有结果行，包括失败与超时。
- [ ] 区分 exit code、artifact validity、event availability、event correctness、impact eligibility。
- [ ] 可评价事件缺失预测计入 PCE 失败，不从分母删除。
- [ ] MAE 只对可计算预测汇总时，旁边必须给预测覆盖率。
- [ ] 统一关节名字、左右侧、原图像素坐标和躯干归一化公式。
- [ ] 原始预测与清理/插值后预测分开评价，至少明确主表用哪一种。
- [ ] 人工验收不能只检查程序挑出的帧，需覆盖随机时刻和困难窗口。
- [ ] 小分组显示样本量；多标签条件可重叠，不把重叠组相加成总样本量。
- [ ] 所有图表从冻结的结果表生成，不手工改论文数字。

## 3. 建议目录与结果字段

以下是计划目录，不表示这些评估工具已经实现：

```text
benchmarks/paper_v1/
  protocol.json
  manifest.csv
  events_gt.csv
  pose_gt.csv
  club_gt.csv
  config/
  environment/
runs/paper_v1/
  pilot/
  main/
  ablations/
  corruptions/
  timing/
  logs/
  normalized/
    runs.csv
    event_predictions.csv
    event_metrics.csv
    pose_metrics.csv
    club_metrics.csv
    impact_metrics.csv
    runtime.csv
    failure_cases.csv
  tables/
  figures/
```

最低字段契约：

| 文件 | 一行代表 | 必须字段 |
|---|---|---|
| manifest.csv | 一个输入版本/分段 | clip_id, swing_id, source_group, golfer_id, session_id, path, sha256, split, complete_swing, view, people, occlusion, blur, body_height_px, impact_observability, development_exposure |
| events_gt.csv | 一个事件的一份标注 | swing_id, event, annotator_id, status, frame_lo, frame_hi, time_lo_ms, time_hi_ms, adjudicated, uncertainty_reason |
| pose_gt.csv | 一个空间标注关节 | swing_id, frame_index, timestamp_ms, joint_name, x_px, y_px, visibility, annotator_id |
| club_gt.csv | 一个球杆区域或方向标注 | swing_id, frame_index, target_type, observable, box/line coordinates, annotator_id |
| runs.csv | 一次任务尝试 | run_id, workflow_id, config_id, swing_id, repeat, command, code_snapshot, checkpoint_hashes, requested/actual_devices, exit_code, semantic_status, error, output_path |
| event_predictions.csv | 一次任务的一个事件 | run_id, event, predicted_frame, canonical_time_ms, native_time_ms, source, observed/estimated, missing_reason |
| pose_metrics.csv | 一次任务的一个评估关节 | run_id, frame_index, joint_name, gt_evaluable, prediction_available, coordinate_stage, error_px, nme, correct_005, correct_010 |
| impact_metrics.csv | 一次任务的 P7 判断 | run_id, gt_status, output_status, confirmed, gt_supported, scoring_eligible, predicted_lo/hi_ms, gt_lo/hi_ms |
| runtime.csv | 一次计时 | run_id, timing_profile, startup_seconds, core_seconds, render_seconds, e2e_seconds, decoded_frames, peak_host_rss_mb, peak_cuda_allocated_mb, completed |
| failure_cases.csv | 一次语义失败/拒绝 | run_id, failure_type, expected_rejection, affected_events, evidence_path, reviewer |

时间字段中，`canonical_time_ms` 从源帧统一映射表取得；模型原生时间保留在 `native_time_ms`，防止各工作流回退逻辑不同导致隐性不一致。

## 4. T1 数据组成与标注统计表

### 准备什么

- [ ] 冻结 manifest、去重映射和 independent source groups。
- [ ] 复核每个视频是否确实包含完整挥杆。
- [ ] 完成事件标签及可观测性记录。
- [ ] 统计空间标注图像、可评价关节、杆头区域和杆身方向数量。
- [ ] 保存标注者一致性结果。

### 表格模板

```text
Subset | Unique swings | Source groups | Known golfers | FO | DTL | Other/unknown
       | Complete swings | Partial swings | Evaluable events | Pose frames
       | Club annotations | P7 interval-only cases
```

可将数据组成和标注规模拆成两小表。未知身份单列，不能把 unknown 当成一个真实球手。分组和多标签维度分别统计。

### 验收标准

- 文件数、唯一文件数、唯一挥杆数、独立来源组数量均可解释。
- T1 的清单必须与后续实验实际输入一致。
- 写清数据只支持本地回顾性评估还是包含独立测试集。
- 未标注、不存在和不可观察没有混用。

## 5. T2 所提方法与基线的事件定位主结果表

### 运行什么

对冻结样本执行所提 RTMW2D + SwingTrace 组合方法及预定系统对照（YOLO26n、GolfPose joint、BlazePose heavy 当前本地流程）。它们是系统级比较，不等同于原论文模型排名。条件允许时加入任务匹配的事件定位基线；事件定义不同的基线只在共同、经审核的事件上比较。

完整输入评价完整事件定位；部分输入进入可评价事件和拒绝分析，不只保留四方法都成功的交集。主指标预定 macro PCE@2，辅助 PCE@1/micro/coverage。PCK 和 E2E 另设辅助子表，不作为阶段精度结论成立的硬前提。

### 表格模板

```text
Method/config | n swings / groups | PCE@2 macro ↑ | PCE@1 ↑ | PCE@2 micro ↑
              | Event coverage ↑ | Median/P90 temporal error ↓ | Valid sequence rate ↑
              | ΔPCE@2 vs prespecified baseline + paired 95% CI
```

每个统计标清样本单位、区间误差与容差协议；公开 GolfDB 容差与本项目固定帧容差分表。人体精度/资源辅助子表注明样本和协议，不用姿态相似度替代定位真值。主结果先回答方法是否改善事件定位，机制归因见 T5。

### 指标的具体口径

1. 事件人工区间 `[l,u]`，预测 `f` 的帧误差为 `max(l-f, 0, f-u)`。
2. `PCE@k = 可评价且误差≤k的事件数 / 全部可评价事件数`；没有预测算错误。
3. 主汇总先计算每个挥杆的正确率，再对挥杆平均；同时保存事件级 micro 结果和逐阶段结果。
4. between_frames 可进入时间定位评价，但不因此取得可评分触球姿态资格。P7 单列，报告含/不含 P7 的汇总以说明影响。
5. 空间归一化使用 GT 肩中点到髋中点距离；归一化尺度不可用的帧预先排除并报告数量。左右肩/髋均可靠时才计算该尺度，不用预测尺度替代。
6. `PCK@0.10` 对每个可评价 GT 关节判断误差/GT躯干长度≤0.10；预测缺失算不正确。
7. 身体主比较只用双侧肩、肘、腕、髋、膝、踝共 12 点；结果按 GT 名称映射，不能直接对齐数组下标。
8. `Valid sequence rate` 表示完整输入上事件齐全、递增且各事件均在预设容差内的比例；程序完成率另列。若要求全部十事件，须限定为十事件均可评价的输入并明确分母。
9. 推荐另列 `qualified assessment rate`：满足事件正确性且符合 P7 评分资格等预先规定条件的比例，避免把缺失触球等同于全流程可评分。

### 验收标准

- 每个方法面对相同计划任务集合，失败记录齐全。
- MAE/中位误差旁有 coverage，避免低覆盖方法显得误差很小。
- 不使用 average confidence 作为 accuracy。
- 95% CI 按独立来源组/球手等合理单位计算；组数太少时给逐视频值并明确不确定性。

## 6. T3 分阶段表与 F2 热图

### 输入

`event_predictions.csv + events_gt.csv + manifest.csv`。复用 T2，无需额外推理。

### 输出

- T3：每个方法每个 P 的 n、PCE@1、PCE@2、median error、missing prediction rate。
- F2：4 行为四方法，10 列为 P1–P10，格值为 PCE@2；统一 0–100% 色标。
- 每列附 GT 可评价样本数；n=0 使用灰色/NA，不能填 0%。
- 补充材料保留每阶段误差分布，检查 P2/P6/P8 的球杆依赖和 P7 的特殊表现。

### 验收标准

- 热图格值由 T3 原始数字生成。
- P1–P10 定义与人工标注手册一致；P5 interval 指标不能塞入单事件 PCE。
- P7 between_frames 不被当成真实触球姿态正确样本。

## 7. T4 鲁棒性表与 F5 退化曲线

### 7.1 自然条件分组

不额外推理，使用主实验结果连接人工源视频分类。至少准备 FO/DTL、单人/多人、清晰/模糊、正常/遮挡、完整/部分输入的统计。

```text
Condition | n swings | n source groups | Workflow | PCE@2 | Event coverage
          | Wrong-target rate | Rejection/Failure rate
```

自然条件之间可能同时存在视角、分辨率和来源差异，因此只能报告条件关联，不能直接归因某个因素。小组显示 n 和原始个体结果。

### 7.2 受控退化

- [ ] 从冻结数据中预选 8 个不同条件的源挥杆；优先覆盖 FO/DTL、多人及不同来源。
- [ ] 下采样两档：原宽高的 0.75、0.5。
- [ ] 高斯模糊两档：在 pilot 中确定 sigma/kernel，正式前冻结；记录是否随尺寸归一化。
- [ ] 视频压缩两档：固定编码器、CRF/码率及解码工具版本。
- [ ] 一次只改变一个因素；组合退化另列探索实验。
- [ ] 保存 derivative ID → original swing/frame/time 映射。
- [ ] 分辨率变化同步变换空间 GT，方向/角度标注亦检查。
- [ ] 退化后检查帧数、顺序和时间戳；编码器产生的丢帧/重复帧必须显式处理。
- [ ] 8 × 3 × 2 × 4 = 192 次额外推理，不含已完成的 clean 基线。

T4 给 `ΔPCE = PCE_corrupt - PCE_clean`，负数表示下降，单位为百分点；失败率增加同样用百分点。F5 横轴为 clean/低/高退化，纵轴 PCE@2，四方法四条线，每种退化一个 panel。所有方法使用相同坐标范围。

置信区间按源挥杆/来源组配对重采样。48 个派生输入不等于 48 个独立新样本。合成模糊结果不能直接解释为真实杆头运动模糊性能。

## 8. T5 核心方法消融与可选后端诊断

### 8.1 消融矩阵

固定 RTMW、输入清单、非目标模块、阈值与评价方式。先选择论文实际主张的机制，不要求把所有候选变体都做成正文贡献。

| 配置 | 唯一改动与合理对照 | 重点指标 | 用途 |
| --- | --- | --- | --- |
| Full | 冻结完整方法 | 主指标、coverage | 参考 |
| No club evidence | 关闭下游球杆及其派生证据；使用预定人体回退 | P2/P6/P8/P7、整体 PCE、缺失率 | 验证球杆证据贡献 |
| Independent selection | 同候选、同代价、同锚点，逐阶段独立选择 | PCE、乱序率、完整正确序列率 | 验证联合选择贡献 |
| No image-based P7 correction | 停用独立球图像的定位修正，保留运动学 P7 候选 | P7 误差、coverage、其他事件误差 | 声称锚点修正贡献时加入 |
| No new identity mechanism | 停用本研究指定新增门槛，保留合理检测/跟踪基线 | 多人错误目标、身份切换、PCE | 声称目标关联贡献时加入 |
| No P7 eligibility gate | 保持事件帧，仅关闭下游评分资格决策 | 无依据的确认/评分与覆盖率 | P7 可靠性扩展，不算定位提升消融 |

核心建议为 Full + No club evidence + Independent selection；根据贡献加入 P7 correction / identity 变体。模块若尚未实现，就在表中标 planned，不虚构已有开关或结果。不能用随机帧、去掉所有安全判断的失效流程充当唯一基线。

球杆变体先核对 17+2 输入契约：不得将球杆输入直接清空造成 lifter 失效，用失效流程证明贡献。可执行范围较窄时，改名 `No club cues in selection`，固定重建，仅屏蔽选择阶段显式球杆线索；报告仍存在于重建等环节的间接信息。完全 body-only 需有效回退；若更换 checkpoint 等多个因素，则列为系统变体。共享内核的其他流程不能替代这一内部消融，也不能被写成不具备该共享机制的基线。

### 8.2 实施与验收

- [ ] 实现受控配置并记录代码/权重/配置哈希；输出中可核对实际生效值。
- [ ] 检查移除证据是否停用了所有派生线索；共同使用的锚点若已被该证据影响，也属于需控制的路径。
- [ ] 联合选择对照保留相同候选及可比较代价；若必须改变候选，明确作为多因素变体，不声称隔离了优化器作用。
- [ ] 独立选择的乱序结果照实评价；若需要顺序修复，作为单独配置记录，不能静默修正。
- [ ] 上游关联/跟踪改变时从最早受影响阶段重跑；启用机制生成的观测不得冒充关闭机制的输入。
- [ ] 同一冻结观测的纯下游选择可 replay，但不用于端到端速度结论。
- [ ] 变体不得在测试集各自调参；缺失事件保留分母，误差旁列 coverage。

当前 CLI 尚未提供全部上述开关，文中名称是规划配置。附加运行数为 `消融挥杆数 × 实际附加变体数`；例如 8 段×2 个核心变体=16 次，只是预算示例。Full 仅在代码、配置与输入一致时复用；验证规模最终按独立来源和配对不确定性决定。

### 8.3 表格与解释

```text
Variant | n swings/groups | PCE@2 macro | ΔFull−variant (percentage points, paired CI)
        | P2/P6/P8/P7 PCE | Event coverage | Order violation rate | Valid sequence rate
```

先报告各模块的配对差异，再分析阶段与条件。单模块移除实验支持当前组合中的作用，不保证模块间独立可加；若交互效应是论文主张，再设计组合实验。评分 gate 若不改变帧号，事件 PCE 应保持不变；若改变，要排查上游耦合或说明并非纯 gate 消融。

### 8.4 人体后端诊断（主张触发）

声称“RTMW 人体推理更准并导致选帧改善”时，使用共同关节空间 GT，固定检测框/目标身份、球杆观测、跟踪、提升和选帧，仅替换兼容的人体后端；报告原始 PCK/NME、腕肘误差、事件 PCE 和 coverage。各后端必要归一化与关节映射预先固定并披露，无法隔离的差异列出。

四完整工作流不同模块的比较不满足此条件；空间误差和事件误差相关也不能单独证明因果。没有该诊断时只写“采用 RTMW 的所提完整方法在事件定位上……”，不声称 RTMW 网络单独造成所有改善。

## 9. T6 P7 专项结果表

### 9.1 先定义人工真值类别

- captured candidate：源图像支持一个可见近球接触候选，仍不等于物理碰撞的高速摄影真值。
- bracketed：只有接触前后状态，可给 `[t_before,t_after]`。
- unobservable：无法可靠判断球状态/球杆接近。
- absent：输入未包含击球段。

人工真值独立判断，不以算法自己的 scoring_eligible 作为正确性真值。

### 9.2 采集字段

RTMW 读取 `identified_frames.json` 中 `impact_assessment`、`impact_contact`，结合 `frame_evidence.json` 与原片复核。其余方法没有等价字段时，输出 NA/unsupported，不能把未实现该判断当成错误确认率 0%。

```text
Method | Supported candidates / confirmed outputs | Confirmation coverage
       | Unsupported confirmations / confirmed outputs
       | Correct rejection on unobservable inputs
       | Interval coverage | Median interval width ms | Eligible posture rate
```

- 错误确认率分母为所有 confirmed outputs，分子为人工不支持的确认。
- confirmation coverage 分母是预先定义的可评价输入集合。
- 区间覆盖率需预先固定判据，例如人工时间区间被预测区间完整包含；同时报告预测区间宽度，避免无限放宽区间。
- 对 NA、0 次确认、没有人工区间等情况给明确缺失原因，分母为零不能输出 0% 或 100%。

### 9.3 必做案例

- w03：同时显示 38、39 帧与真实解码间隔，标明接触在帧间，近似帧不用于真实触球姿态评分。
- 010：展示阶段定位正常但 P7 只可 bracket 的情况。
- 007：人工复核是否确属不可确认，展示证据不足的状态。

这些是待复核案例候选，最终以冻结版本和独立人工标签为准。

## 10. T7/F3 辅助部署成本评估

### 10.1 计时集合

预选 6 个代表性输入，例如 005、008、010、w03、w07 和一个唯一用户视频；先人工核实任务可评价性。每方法运行 3 次，每次独立新目录。重复测量是系统波动测量，不是 3 个独立准确率样本。

### 10.2 两种时间口径

1. Cold E2E：独立进程启动到退出，包含模型初始化、解码、推理、规则、渲染及写盘；不含预先完成的权重下载和环境安装。
2. Core pipeline：统一边界的解码、推理、跟踪、提升和事件定位，不含可视化。必须先补充一致的阶段计时代码；现有日志不足时不要通过不相同字段拼凑。

不应把 133 点叠加渲染、只有身体点渲染等不同输出成本误归因为网络速度。原始渲染版本可作为产品部署时间，核心计算对照另表。

### 10.3 明细表

```text
Workflow | Device profile | n videos × repeats | Startup s | Body s | Club s
         | Lift/select s | Render/write s | Cold E2E s | E2E ms/frame
         | Peak host RSS MB | Peak CUDA allocated MB | Timeouts
```

阶段边界不能重叠，否则不相加。CPU 核心耗时与 GPU 阶段边界需要同步。PyTorch allocated 显存与 nvidia-smi 整个进程显存分开命名；只测某一进程的 RSS 不能说成全系统内存。

超时是删失值，单独报告预算及次数；早退失败不能凭短耗时作为“更快”。成功耗时、失败耗时和每个计划输入的总预算消耗分别统计。

### 10.4 F3 的画法

- 横轴：同一计时子集上的中位 E2E 秒/视频，越左越好。
- 纵轴：同一子集上的 macro PCE@2，越上越好。
- 点颜色：方法；点形状：设备 profile。
- 带上配对样本及重复测量不确定性；样本太少时增加逐视频散点/配对线。
- 只在可比 profile 内标 Pareto 前沿。若不同方法使用不同推荐配置，标题说明是 deployment comparison。
- 全数据集 accuracy 若配计时子集时间，必须另图或明确不同样本；主图优先相同样本。
- 尚未通过统计等效性检验时，只称观察到的 Pareto/折中结果，不声称准确率等价。

## 11. F1 系统图与 F4 视觉案例

### 11.1 F1 系统结构图

已生成 [离线交互图册](workflow_diagrams/index.html) 与 [说明/源码审计](workflow_diagrams/README.md)，提供 SVG、PNG、Mermaid。2026-11-20 已改为纵向黑色主流程与蓝色虚线分类注释：主流程26px、注释22px，Mermaid TB；支持缩放、拖拽和阶段关联高亮。图册是阶段概括与静态源码依据，不代表实验结果。正文 F1 应聚焦所提方法，并明确已有模块与本研究机制；四流程及评分分支可放补充材料。重建：`python results/build_workflow_diagrams.py`。

按以下层次绘制，保留关键输入与证据分支：

```text
Source video and frame timestamps
  → Golfer ROI / YOLOX / identity lock
  → RTMW 133-point 2D prediction → 17-point body adapter
  → SwingTrace shaft/head/grip boxes → wrist/grip association
  → Body/club tracking and explicit missing-data states
  → P1/P4 anchors + independent image-based P7 correction BEFORE lifting
  → MixSTE 17+2 (club entries are proxies)
  → Candidate generation + ordered P1–P10 selection
  → Export validation and separate P7 assessment eligibility
  → Event frames + provenance + approximate/unavailable states
  → Optional downstream posture comparison
```

球/离位图像证据作为独立分支进入 P7；不要画成仅由 MixSTE 判断实际接触。手指点、面部点若只保存和渲染，就不要画成当前阶段判断必需输入。标清复用模型与项目新增机制。

### 11.2 F4 案例图

预先选择至少 5 类案例：清晰成功、多人物/错误目标、杆头缺失/高速模糊、两帧间接触、原视频缺阶段。案例按预先规则选取，例如各类固定首例或最接近该组中位误差的样本；极端失败可另列，不假装代表平均表现。

每个案例包含：原始图像、同一时间点的四方法预测、GT 位置/允许区间、预测时间差、证据来源、observed/estimated/unavailable 标签。人体定位比较必须使用同一源帧；事件定位比较允许展示各方法选帧，但必须同时标注各自帧号/时间，避免读者误以为它们是同一时刻。

P7 案例同时展示接触前后两帧、解码时间间隔及原球位置。不要用三维渲染或插值图像代替原始接触证据。球杆框中心和精确标记使用不同图例。

## 12. 当前可运行命令与 pilot 步骤

本节命令在项目根目录运行。它们用于准备和 pilot，不表示 evaluator/消融/批量出图工具已完成。

### 12.1 保存环境和代码信息

使用一个不存在的新实验目录；例子使用 `paper_v1`，已有同名正式结果时改用新版本名，不覆盖。

```powershell
Set-Location J:\Golf_Posture
New-Item -ItemType Directory -Path benchmarks/paper_v1/environment -Force
New-Item -ItemType Directory -Path runs/paper_v1/logs -Force

git rev-parse HEAD | Out-File -Encoding utf8 benchmarks/paper_v1/environment/git_head.txt
git status --short | Out-File -Encoding utf8 benchmarks/paper_v1/environment/git_status.txt
git diff --binary --output=benchmarks/paper_v1/environment/tracked_changes.patch

.\.venv\Scripts\python.exe --version
.\.venv\Scripts\python.exe -m pip freeze | Out-File -Encoding utf8 benchmarks/paper_v1/environment/main_requirements.txt
.\.venv_blazepose\Scripts\python.exe -m pip freeze | Out-File -Encoding utf8 benchmarks/paper_v1/environment/blazepose_requirements.txt
.\rtmw_workflow\.venv\Scripts\python.exe -m pip freeze | Out-File -Encoding utf8 benchmarks/paper_v1/environment/rtmw_requirements.txt

Get-FileHash -Algorithm SHA256 -LiteralPath models/rtmw-x_simcc-cocktail14_pt-ucoco_270e-256x192-13a2546d_20231208.pth,models/swingtrace-yolo11m.pt |
  Export-Csv -NoTypeInformation -Encoding utf8 benchmarks/paper_v1/environment/primary_weight_hashes.csv
```

另保存其余实际加载权重的哈希、硬件/驱动信息和所需 untracked 源文件。`git diff` 不包含 untracked 文件，也不包含 staged diff；有 staged 修改时另存 `git diff --cached --binary --output=...`。如果实现了 CUDA 路径，记录每个模块实际设备，而不只记录命令请求。

### 12.2 冻结人工清单

```powershell
Copy-Item -LiteralPath benchmarks/paper_audit/video_manifest.csv -Destination benchmarks/paper_v1/manifest.csv
Copy-Item -LiteralPath benchmarks/p_position_labels.json -Destination benchmarks/paper_v1/development_seed_labels.json
```

复制仅用于新建规划版本，已有人工修订文件时不要重复覆盖。旧标签只是 development seed，不能直接作为完整正式 GT。`audit_paper_data.py` 会重写审计清单，因此人工分类保存在 `paper_v1/manifest.csv`，不回写会自动生成的审计文件。

### 12.3 先跑一个共同视频

```powershell
# YOLO26n：默认自动识别，保留完整日志
.\.venv\Scripts\python.exe workflow.py video pro_refs/005.mp4 `
  --pose-cpu-threads 8 --output-dir runs/paper_v1/pilot/yolo/005 `
  *> runs/paper_v1/logs/pilot_yolo_005.log

# GolfPose joint
.\.venv\Scripts\python.exe -m golfpose_workflow --video pro_refs/005.mp4 `
  --pose-cpu-threads 8 --output-dir runs/paper_v1/pilot/golfpose/005 `
  *> runs/paper_v1/logs/pilot_golfpose_005.log

# BlazePose heavy
.\.venv_blazepose\Scripts\python.exe -m blazepose_workflow video pro_refs/005.mp4 `
  --model heavy --out runs/paper_v1/pilot/blazepose/005 `
  *> runs/paper_v1/logs/pilot_blazepose_005.log

# RTMW：仅 CUDA 可用时使用该 profile；CPU 用新 profile 目录单独运行
.\rtmw_workflow\.venv\Scripts\python.exe -m rtmw_workflow video pro_refs/005.mp4 `
  --device cuda --cpu-threads 8 --output-dir runs/paper_v1/pilot/rtmw `
  *> runs/paper_v1/logs/pilot_rtmw_005.log
```

RTMW 的 `--output-dir` 是批次根目录，单段结果会放在其下的 `005/`；其他命令指定的是对应视频目录。每次命令执行后立即记录 `$LASTEXITCODE`，不要等运行下一命令后再读取。正式运行器需在执行后立即保存退出码、起止时间、超时状态和配置，并在单个任务失败后继续其余计划任务。

不要直接对 `pro_refs` 全目录 batch 作为正式去重实验，它会包含重复文件并缺少用户视频。先根据 manifest 构建任务列表，逐条调用现有单视频 CLI。

### 12.4 pilot 检查

- [ ] 四种输出中的视频、帧数、关节映射均能正确解析。
- [ ] 全序列原始数据、清理数据和选择帧来源区分清楚。
- [ ] 所选帧映射回同一源帧及 canonical timestamp。
- [ ] NPZ/JSON 一致；没有 NaN 被默默替换成有效观测。
- [ ] 人工抽查球手身份和实际 P 阶段。
- [ ] 缺失预测、拒绝与 P7 approx 能正确进入 normalized tables。
- [ ] 再加入 008/010、w03/w07 和一个唯一用户视频完成 4–6 段 pilot。
- [ ] pilot 中发现问题后修复并重新冻结代码；修改影响的旧 pilot 结果不能直接作为正式同版本结果。

### 12.5 当前原始输出读取位置

| 工作流 | 事件输出 | 空间预测与诊断 |
|---|---|---|
| YOLO26n / GolfPose | identified_frames.json 的 frames 列表；配对 NPZ | *_3d.npz/json，注意原始/清理坐标字段及关节名 |
| BlazePose | identified_frames.json 的 positions 字典和 times_ms | *_pose.npz 的 image_raw、image_2d、world_raw、world_3d、times_ms；*_pose.json |
| RTMW | 视频子目录的 identified_frames.json | wholebody.npz/json、swingtrace_detections.json、frame_evidence.json、*_3d.npz/json、run_status.json、stage_timing.json |

RTMW 批次根有 batch_summary.json 和 validation.json。文件审计通过不等于事件正确。BlazePose 失败时可能仍保存原始数据和 error，不能只凭目录存在判成功。

## 13. 尚需实现的工具与验收用例

现有 `golf_workflows/benchmark.py` 不是最终统一 evaluator。它按 clip 名覆盖多次输入，部分正确率排除了缺失预测，时间按 FPS 换算，并不能直接兼容所有工作流。

| 待实现工具 | 最小功能 | 验收用例 |
|---|---|---|
| Manifest validator | 去重、独立组、路径、任务可评价性 | 重复 SHA 不生成两个正式任务，未知身份不伪造 |
| Timestamp extractor | 解码源帧到统一时间轴，记录异常 | VFR、负首帧、重复时间戳可追溯 |
| Task runner | 四种 CLI、日志、退出码、超时、重复和配置 | 一段失败后继续，重跑用新 run_id |
| Output adapters | 统一事件与坐标，保留来源和缺失 | 12 关节映射、BlazePose 字典、RTMW frames 列表一致 |
| Metrics evaluator | GT eligibility、PCE、NME/PCK、P7、失败 | 缺失预测 PCE 失败；无 GT 不计；0 分母输出 NA |
| Corruption generator | 两强度三因素，坐标与时间映射 | clean 和衍生输入可配对，无跨 split 泄漏 |
| Ablation configuration | 独立模块开关与配置哈希 | 只改变预定因素，确认输出配置确实生效 |
| Figure/table builder | 从 normalized tables 一键生成 T1–T7/F2–F5 | 图中数字与 CSV 一致，固定种子和筛选规则 |

所有名称是功能规划，不是可直接执行的现成脚本名。先完成这些工具再启动正式大批次，可避免跑完后发现没有记录核心时间或缺失预测被删除。

## 14. 分阶段交付与发布验收

### 14.1 最小方法论文闭环

1. T1：独立样本、开发暴露、完整事件 GT 与标注一致性；F1：任务与方法机制。
2. 4–6 段同版本 pilot：确认适配、时间映射、失败分母和消融生效；pilot 不冒充独立测试。
3. 冻结后执行 Full/基线主实验与核心消融，产出 T2/T3/F2、T5。
4. F4 与自然条件分析解释有效与失效范围；按主张加 T6、空间子表、外部事件数据及成本。

主比较预算为 `独立输入数 × 方法配置数`；消融追加为 `消融输入数 × 追加变体数`；计时重复与退化运行单列，不算新准确率样本。23 唯一文件或任意运行总数均不是统计充分性的保证。

预算紧张时优先阶段标注、基线和贡献消融，不先扩展成完整三维或效率 benchmark。未验证的方法贡献收窄为组合方案观察；无独立测试则明确回顾性评估。

### 14.2 发布前验收

- [ ] 每项贡献对应机制说明、可复现配置及实验；原模型/沿用算法正确引用，未宣称原创。
- [ ] T2 回答方法效果，T5 回答模块作用；完整流程排名未被写成 RTMW 人体网络排名。
- [ ] 官方成绩与本项目实测分表，附原数据集/模型版本/协议；未将 AP 当 PCE。
- [ ] 表 caption 说明 n、独立组、分母、聚合单位、容差、CI 与方法配置。
- [ ] 缺失预测计入可评价事件分母；NA/不可观测/不支持分别解释。
- [ ] 图表数值来自冻结结果；正文、补充材料与原始记录一致。
- [ ] 事件 GT 独立于算法预测；原始图像与同帧人体比较、不同选帧比较明确区分。
- [ ] P7 定位、球图像修正与评分资格 gate 未混用；框中心代理和采样限制明确。
- [ ] 没有用置信度、姿态相似度或骨长稳定性替代真实精度。
- [ ] 空间/速度/三维/教练评分主张各自具备对应真值或测量；未评估项只列局限。
- [ ] 科学统计图导出 PDF/SVG，案例高分辨率 PNG，最终栏宽可读；保留生成配置与版本。
- [ ] 结论限定测试范围与对照，不因部分指标领先就声称全面最优或 SOTA。

