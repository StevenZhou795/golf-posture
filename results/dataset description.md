# Dataset Description：高尔夫姿态项目的数据集与评估依据

资料整理：2026-11-19；研究目标与证据分工更新：2026-11-20；**外部实测口径同步：2026-12-06**

> [!NOTE] 2026-12-06 实测同步说明
> 第 1–11 节保留 2026-11-20 的公开资料与口径规则检索原貌；**GolfDB `official_1`（策略 B）**与 **GolfSwing S5/S6（CUDA FP32）** 的实际执行结果与设备/映射口径已汇总于第 12 节，正式定量表格见 [paper_results_tables.md](paper_results_tables.md)，论文总纲见 [paper_outline.md](paper_outline.md)，审计日志见 [Log_2026-12-04.md](Log_2026-12-04.md)。

## 1. 项目范围与验证需求

本研究主张是提高挥杆阶段关键事件定位精度的方法流。数据的首要用途是提供独立事件真值以验证完整方法与模块贡献；不要求先证明 RTMW 在通用姿态 benchmark 全面领先。无需为主实验重新训练感知模型，规则与阈值在开发集确定后也必须冻结。写作总方案见 [paper planning.md](paper%20planning.md)。

当前 RTMW 工作流为：

```text
YOLOX 球手框
  → RTMW-X 2D 人体关键点
  + SwingTrace 球杆检测框
  → 跟踪与证据融合
  → MixSTE 17+2 三维提升
  → P1–P10 关键帧选择
```

| 项目实际实现 | 对实验和写作的影响 |
| --- | --- |
| RTMW-X 输入高 256、宽 192，输出 133 点 | 应引用对应规格的模型成绩 |
| 下游主要使用前 17 个 COCO 身体点 | 全身与手部 benchmark 不能单独解释阶段定位提升 |
| 三维来自 MixSTE | RTMW3D 的 MPJPE 不是本项目三维系统的成绩 |
| SwingTrace 提供检测框，框中心作为球杆代理点 | 框中心与 GolfPose 的 shaft/hosel 标记语义不同 |
| P1–P10 来自项目规则与时序约束 | 关键点 AP 不能代替阶段定位准确率 |
| 14 项角度产生参考姿态相似度 | 尚不能解释成经教练验证的动作质量评分 |

本地依据：

- [RTMW 后端](../rtmw_workflow/backend.py)
- [RTMW 验证记录](../rtmw_workflow/VALIDATION.md)
- [阶段定义](../FRAME_RECOGNITION.md)
- [姿态评分定义](../SCORING_METHODOLOGY.md)
- [当前 T2 数据记录](paper%20T2%20data.md)

当前 T2 记录包含五段视频、四条流程；用于该表阶段误差计算的标签只有三段视频、七个开发期事件。这些数据可以作为 pilot，暂不足以支持四方法总体优劣结论。该数量描述的是 T2 子集，不是仓库全部标签的数量。

## 2. 候选数据集总览

| 数据集 | 真值或参考来源 | 适合验证的内容 | 获取与适配情况 |
| --- | --- | --- | --- |
| GolfDB | 人工标注八个挥杆事件 | 阶段定位、顺序约束、跨视频泛化 | **已完成 `official_1`（350 段/144 来源组，策略 B）四工作流及 T5 消融评测** |
| GolfSwing / GolfPose | Vicon 动捕与同步、标定的 RGB 相机 | 人体与球杆的 2D/3D 定位 | **已完成 S5/S6（5 序列 3,956 帧）CUDA FP32 2D 空间评测；3D 暂不纳入主主张** |
| GolfClub / CADDIE | 球杆框与五个关键点标注 | 杆头、杆身、握把定位 | 已确认论文与项目页；尚未确认原始数据可直接下载 |
| MultiSenseGolf | 惯性动捕、RGB-D、足底压力与击球结果 | 三维动作、跨水平人群、击球表现关联 | 有官方数据入口；惯性动捕是带有误差的参考测量 |
| COCO-WholeBody | 人工全身关键点标注 | RTMW 通用姿态估计复现 | 标注和工具公开；不是高尔夫专项验证 |
| CaddieSet | 自动提取姿态特征与击球结果 | 姿态特征与表现关联 | 不适合作为独立关键点精度真值 |

上述适用性判断是针对本项目的建议，不表示这些数据集已经完成本地适配。

## 3. GolfDB：挥杆事件定位

GolfDB 包含 1,400 段挥杆视频，提供八个人工事件标签。它最适合扩充本项目的阶段定位实验。

| GolfDB 事件 | 本项目的初步对应 | 注意事项 |
| --- | --- | --- |
| Address | P1 | 审核准备结束与起杆边界定义 |
| Toe-up | P2 | 上杆过程中杆身水平 |
| Mid-backswing | P3 | 上杆过程中前导臂水平 |
| Top | P4 | 球杆由上杆转为下杆 |
| Mid-downswing | P5 | 下杆过程中前导臂水平 |
| Impact | P7 | 触球事件；保留本项目的可观测性和区间标注 |
| Mid-follow-through | 接近 P8 的杆身水平条件 | 不等同于本项目优先使用的双臂伸直条件 |
| Finish | 接近 P10 | 原论文以最终姿态放松前的时刻定义，需审核差异 |

该映射仅为适配起点。GolfDB 没有直接覆盖本项目全部十阶段，建议分别保留官方八事件协议和自建 P1–P10 协议。

评估采用 PCE（Percentage of Correct Events）。官方容差会根据 Address 到 Impact 的帧数处理慢动作差异，并非所有视频统一使用 ±1 帧。官方采用四折评估，并把来自同一原始 YouTube 视频的片段归入同一划分。若修改容差、事件或划分，应明确报告协议变化。

来源：[官方仓库](https://github.com/wmcnally/golfdb)、[原论文及评估协议](https://arxiv.org/html/1903.06528#S4.SS3)。

## 4. GolfSwing / GolfPose：人体与球杆空间真值

GolfSwing 使用 9 台 Vicon 红外相机和 2 台同步 RGB 相机采集六名受试者的挥杆，提供 17 个人体点和 5 个球杆点。二维真值由动捕三维点通过相机标定投影得到。

推荐的实验分层：

- **二维定位：**在共同身体关节上比较 RTMW、GolfPose、YOLO 和 BlazePose；报告 PCK、NME，并单独分析腕、肘等关键关节。
- **三维重建：**评价完整流程的 MPJPE、PA-MPJPE 和定义一致的关节角度误差；身体与球杆分别报告。
- **受控诊断：**区分使用真值二维输入的 lifting 误差，与实际预测二维输入的端到端误差。

官方仓库提供 `data_2d_golf_gt.npz`、`data_3d_golf_gt.npz` 的目录组织与评估命令，数据下载需要向作者申请授权。

本项目使用的 MixSTE/GolfPose 权重与该数据集存在训练关系，必须沿用明确的受试者测试划分，避免将训练受试者作为独立测试。COCO17 与 GolfPose17 的关节定义也不能仅按数组索引直接对应。SwingTrace 框中心代理需要与球杆真实标记点分别处理。

来源：[GolfPose 论文 §3.1](https://minghanlee.github.io/papers/ICPR_2024_GolfPose.pdf)、[官方数据获取与评估说明](https://github.com/MingHanLee/GolfPose)。

## 5. GolfClub / CADDIE：球杆定位专项 benchmark

CADDIE（CVPR Workshops 2026）提出 GolfClub 数据集，包含约 72K 标注帧、7 名受试者、6 个地点及 3 类球杆。五点定义为 grip、shaft、neck、head-in、head-out。

该工作适合支撑球杆细长几何、运动模糊、自遮挡等挑战的讨论，也是球杆定位实验的候选数据来源。原作者报告 88.52% PCK@5px；项目页说明该 PCK 在 360×360 GT-crop 坐标空间计算，不能与本项目原图像素误差直接比较。

本次确认了论文、项目页和展示仓库，未确认完整原始数据的直接下载方式。取得数据前应将其列为候选或相关工作，不能写成已使用的实验数据集。

来源：[论文](https://openaccess.thecvf.com/content/CVPR2026W/CVsports/html/Jung_CADDIE_Compact_Adaptive_Detection-Driven_Inference_for_Real-Time_Golf_Club_Pose_CVPRW_2026_paper.html)、[官方项目页](https://cjung5.github.io/CADDIE/)、[项目仓库](https://github.com/cjung5/CADDIE)。

## 6. MultiSenseGolf：多模态运动学参考

官方仓库报告 24 名参与者、1,557 次挥杆，覆盖不同水平，包含全身运动学估计、外部 RGB-D、足底压力和击球结果，提供官方数据入口。

其三维参考来自 Perception Neuron Studio 惯性动捕与正向运动学估计，并非光学标记点直接重建。论文讨论了姿态误差与运动链位置误差传播，因此使用时宜称为 reference kinematics，并报告参考系统自身的限制。

潜在用途为三维动作比较、跨水平人群泛化，以及姿态特征与击球结果关联。适配前需要核查骨架定义、坐标系、时间偏移及视频与传感器同步精度。

来源：[官方仓库](https://github.com/Oh-Minwoo/MultiSenseGolf)、[数据论文](https://www.nature.com/articles/s41597-026-08648-4_reference.pdf)、[官方数据入口](https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/LCCLLW)。此次未检查数据入口中的原始文件。

## 7. COCO-WholeBody 与 RTMW 官方成绩

COCO-WholeBody 提供 133 个关键点的人工标注与扩展评估工具，适合复现 RTMW 的通用二维姿态估计表现，但不能代替高尔夫专项验证。

以下为 MMPose 官方模型表报告的 COCO-WholeBody v1.0 validation 成绩。输入尺寸按高×宽表示；AP 数值按百分制列出。

| 模型 | 输入 | Body AP | Hand AP | Whole-body AP |
| --- | --- | ---: | ---: | ---: |
| RTMW-m | 256×192 | 67.6 | 49.1 | 58.2 |
| RTMW-l | 256×192 | 74.3 | 59.8 | 66.0 |
| **RTMW-x：本项目使用的规格** | **256×192** | **74.6** | **61.0** | **67.2** |
| RTMW-x | 384×288 | 76.3 | 66.4 | 70.2 |

67.2 AP 是姿态估计指标，不表示 67.2% 的挥杆事件识别正确。70.2 AP 对应更高分辨率的 RTMW-X，不能写成本项目 256×192 版本的成绩。

来源：[MMPose 官方模型表](https://github.com/open-mmlab/mmpose/blob/main/configs/wholebody_2d_keypoint/rtmpose/cocktail14/rtmw_cocktail14.md)、[COCO-WholeBody 官方数据与工具](https://github.com/jin-s13/COCO-WholeBody)。

### 7.1 推理速度的引用边界

RTMW 论文 Table 3 报告以下 CPU 推理耗时，表中关闭 flip test：

| 模型 | 输入 | CPU 推理耗时 |
| --- | --- | ---: |
| RTMW-l | 256×192 | 35.322 ms |
| RTMW-l | 384×288 | 47.618 ms |

本项目使用 X 版本、保留翻转测试，且包含检测、跟踪、MixSTE 和渲染，因此上述数字只能作为模型部署背景，不能作为本项目的 FPS 或端到端耗时。项目计时应在同一硬件、精度、线程和输出边界下独立测量。

来源：[RTMW 论文 Table 3](https://arxiv.org/html/2407.08634v1)。

## 8. CaddieSet：适合相关工作，不是独立姿态真值

CaddieSet 包含八名球手的 1,757 次击球，以及球飞行信息和姿态特征。其关节和姿态特征由计算机视觉模型自动提取，不是独立人工或动捕关键点真值。

可以用于讨论姿态特征与击球结果的关联；不建议用其自动关节输出证明 RTMW 的关键点定位准确。

来源：[官方说明](https://github.com/damilab/CaddieSet)。

## 9. 其他可支持写作的评估证据

### 9.1 SwingTrace 模型卡与数据划分风险

SwingTrace 模型卡报告验证集 mAP@50 为 0.918、mAP@50–95 为 0.674，但作者同时披露：随机分帧后，91% 的验证帧在训练集中有相隔不超过两帧的近邻。

其另一个七视频测试没有人工标签，检测覆盖率不能当成 precision/recall。上述披露可用于说明本项目为何需要按源视频、球手或场次分组的独立测试。模型卡也明确区分原始检测框与完整轨迹恢复；本项目使用检测器和自己的下游处理，不能直接继承上游完整系统的效果结论。

来源：[SwingTrace 模型卡](https://huggingface.co/nishsm/golf-club-detection-swingtrace)。

### 9.2 单目三维的视觉合理性与运动学准确性

论文 *Evaluating current state of monocular 3D pose models for golf* 发现，其评估模型的重投影虽然在图像上看起来合理，但与动捕比较后，深度与时序误差仍不足以支持精细运动学分析。

该工作支持将视觉可用性、阶段定位和真实三维运动学分别评估。其结论针对当时测试的模型，不能直接外推为本项目当前模型的失败结论。

来源：[论文与 DOI](https://septentrio.uit.no/index.php/nldl/article/view/6793)。

## 10. 围绕事件定位方法的数据执行路线

| 优先级 | 数据/标注任务 | 支持什么 | 不支持什么 |
| --- | --- | --- | --- |
| 必做 | 自建视频的 P1–P10、可观测性、时间区间与来源分组 | 完整方法、基线和消融的事件精度 | 人体空间最准确、真实三维精度 |
| 必做 | 独立事件 GT 上对 Full 与模块变体复用同一评价集合 | 球杆证据/联合选择/锚点机制是否有效 | 没有受控后端替换时归因 RTMW 网络 |
| 推荐扩展 | GolfDB，先完成八事件语义与官方协议适配 | 外部事件定位泛化 | 自动替代本项目全部十事件 |
| 主张触发 | 同帧人体 12 共同关节、身份、可见性 | 2D PCK/NME 与后端机制分析 | 用全身 AP 替代事件 PCE |
| 主张触发 | 球杆区域/方向或 GolfSwing 合法测试子集 | 关联/球杆或空间误差诊断 | 将框中心等同精确标记 |
| 可选 | 动捕三维、教练评分或击球结果 | 三维/动作质量等扩展课题 | 当前事件定位论文的必备前置条件 |

### 10.1 阶段真值的最小契约

每个独立挥杆记录来源组、开发暴露、完整性和视角；每个事件保存人工允许帧区间、源时间区间、visible/between_frames/absent/unobservable、标注者与仲裁。未标注不是 absent。双人标注时隐藏方法名、骨架和预测帧，先保存独立标签再仲裁。

原片存在且可评价的事件，即使某流程完全失败，也保留在 PCE 分母；缺失计错误。P7 帧间事件可评价时间定位，但不因此成为已拍到的真实碰撞姿态。分阶段样本数与 coverage 必须随精度一起报告。

### 10.2 空间子集按主张扩充

若要写“人体点更准”，选同一批原始帧标肩、肘、腕、髋、膝、踝共 12 点，保留左右与可见性，报告腕/肘单项。帧由预定均匀抽样和困难窗口规则选择，不只标某模型挑出的帧。归一化使用 GT 肩中点到髋中点距离，缺失尺度按预定规则处理并报告；原始与插值/平滑输出分开。

若只写“方法提高事件定位”，空间子集可作为辅助，不阻塞主实验。若声称“改善是 RTMW 人体精度造成”，除空间 GT 外还需固定其他兼容模块的人体后端替换，不能仅比较不同完整 workflow。

### 10.3 数据划分与规模

先去重并建立 swing_id / source_group，再按球手、场次或原始来源分组；同挥杆、相邻帧、转码剪辑、受控退化不跨开发/测试集合。现有反复调试素材如实标 development/retrospective，新增未用于调参视频构成独立测试；冻结后不因模型失败换视频。

23 个字节级唯一文件不是独立测试样本量的证明。样本数依据来源多样性、pilot 配对差异和 CI 决定；报告独立挥杆数与来源组数，不把十事件、连续帧或重复运行乘成独立 n。

### 10.4 evaluator 与现有结果

[benchmark.py](../golf_workflows/benchmark.py) 的 aggregate 部分正确率只使用有预测的事件，缺失被排除；正式版本应统一“缺失计错误”，并保留 coverage。时间需统一源帧到解码时间轴，未知慢放倍率下只解释媒体时间误差。现有 T2 是开发期子集，非独立测试、非模块消融；数值保持原记录。

执行顺序：事件标注与清单 → 同版本 Full/基线 → 核心模块消融 → 逐阶段/条件分析 → 按主张补空间、P7、外部数据及部署成本。不将取得某个外部 dataset 设为所有研究的硬性前提。

## 11. 官方成绩与本项目证据的使用规则

| 内容 | 可否引用原作者报告 | 本项目要自测什么 |
| --- | --- | --- |
| 模型架构、训练策略、参数量/计算量 | 可以，标明配置与来源 | 对照实际权重、输入和推理设置 |
| COCO 等 benchmark 的 AP/PCK | 可以，限定原数据集、划分、检测器和协议 | 高尔夫事件精度仍需独立评估 |
| 原作者速度 | 可作部署背景，注明硬件/精度/flip test | 本机全流程与核心定位耗时 |
| 高尔夫人体定位更准 | 通用成绩只能支持选型动机 | 同帧、共同关节、空间 GT |
| 本方法阶段更准 | 不能由基础模型论文代证 | 统一事件 GT、基线、失败分母与配对分析 |
| 某新增模块带来改善 | 其他论文只能说明设计背景 | 固定其他条件的模块消融 |

外部成绩表统一标 “Reported by original authors”，自测表标 “Evaluated in this study”；不混排成同一性能排名。不同模型版本、分辨率、关键点集合、裁剪坐标、检测器、训练数据与容差不同的数值不可直接比较。AP 不是某百分比事件识别正确。

方法章节可写：

> 本研究采用预训练 RTMW-X（256×192）提供人体观测，并结合球杆证据及阶段时序约束构建事件定位流程。公开姿态 benchmark 用于说明基础模块的选择依据；所提流程的事件定位表现与模块作用通过统一事件标注、基线比较及消融分别检验。

以上是方法与验证设计，不表示实验已完成。2D/3D 空间真值、教练评分未取得时，不承诺已验证对应精度；相关资料与链接沿用前次整理，本次不声称重新复现或下载外部数据。

---

## 12. 已执行外部数据集实测口径与环境记录（2026-12-06）

### 12.1 统一实测硬件与软件基线
- **运行环境**：Windows + Python 3.12.5；主环境 `.venv` 与 `rtmw_workflow/.venv` 均为 `torch 2.6.0+cu124`；BlazePose 环境 `.venv_blazepose` 为 `mediapipe 1.2.2`。
- **实际执行设备（日志核验回填）**：PyTorch 工作流（`rtmw`、`golfpose`、`yolo`）均在本地 **NVIDIA GeForce RTX 4080 (`cuda_fp32`)** 上运行；`blazepose`（MediaPipe）运行于 **`cpu_xnnpack`**。

### 12.2 GolfDB `official_1` 实测口径（策略 B）
- **范围与样本量**：锁定 `official_1`（350 段挥杆 / 98,956 帧 / 144 个独立 `source_group` / 95 名球手；`down-the-line` 149、`face-on` 114、`other` 87），全部工作流均为 zero-shot 推理（未在 GolfDB 上训练或调参）。`official_2..4`（1,050 段）按策略 B 暂缓，留作后续或审稿返修预案。
- **事件映射与 P1 边界语义偏移**：评测覆盖与本项目对应的 6 个事件（`Address->P1`、`Toe-up->P2`、`Mid-backswing->P3`、`Top->P4`、`Mid-downswing->P5`、`Impact->P7`）。实测证明 GolfDB `Address`（站姿中早期）与本系统 `P1`（起杆运动起点）存在系统性边界偏移（`rtmw` 偏移中位数 `+14.0` 帧，`83.09%` 晚于 GT），因此正式表格同时报告 **全 6 事件** 与 **剔除 P1 的 5 动态事件（P2/P3/P4/P5/P7）**。
- **统计与分母规则**：所有失败运行（`rtmw` 13/350、`golfpose` 44/350、`blazepose` 5/350、`yolo` 287/350）均保留在 PCE 分母中，缺失预测计为错误；配对 95% CI 按 144 个独立 `source_group` 执行 2,000 次整群 Bootstrap（seed `20261127`）。

### 12.3 GolfSwing S5/S6 CUDA FP32 实测口径（`golfswing_cuda_v1`）
- **样本与元数据修正**：测试受试者 S5/S6 共 5 个序列、3,956 帧（47,472 关节样本/工作流）。已依据视频内容将半程截断片段 `golfswing_S6_Swing_01`（261 帧，缺上杆）与 `golfswing_S6_Swing_05`（500 帧，击球后截断）在 [golfswing_mapping.verified.json](../benchmarks/external_eval/golfswing_mapping.verified.json) 中的 `complete_swing` 修正为 `false`（4 工作流均正确拒绝其 P1–P10 导出，并完整输出 2D 空间坐标包）。
- **坐标口径与关节适配**：空间评测读取各工作流清理/跟踪后的导出坐标 **`exported_tracked_2d`**。BlazePose 通过 12 共同身体关节适配器（`*_pose.npz` `image_2d`，`left_foot/right_foot` 映射至 `left_ankle/right_ankle`）纳入比较并跳过球杆点。
- **语义偏移拆解与 CUDA 等价性**：因 GolfSwing 动捕真值与 COCO/BlazePose 在髋/踝标记点定义存在系统偏移（零样本方法 `hip_foot` PCK@0.10 为 `0.00%–0.57%`），正式分析同时报告 `body12` 与消除了该偏移的上肢核心子集 `elbow_wrist`。CUDA FP32 相对历史 CPU 跑次（`golfswing_v1`）实现 `golfpose` **12.54x**、`yolo` **14.23x** 加速且 12 关节 PCK@0.10 漂移小于 `0.18 pp`。
