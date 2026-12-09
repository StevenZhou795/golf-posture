# F1：工作流演示图与详细源码审计

依据 [图表指南 §11.1](../paper%20figures%20and%20tables%20guide.md)；源码关联复核与演示图更新：2026-11-20。

**打开 [离线图册 index.html](index.html)**：选择工作流，从上向下阅读，支持缩放、拖拽平移与阶段/注释高亮；所有图片内嵌，无网络依赖。主流程文字26px、注释22px。SVG/PNG采用统一纵向布局，Mermaid源码采用TB方向。

按参考图片的内容归类与视觉样式重绘：白底黑色主流程、数据库圆柱、处理矩形、结果平行四边形、检查/分析菱形；蓝色虚线圆角框分别归纳数据与元信息、模型与工具、证据与复核、结果与产物。黑色箭头表示阶段概括顺序，蓝色箭头指向对应说明对象，不表示执行分支。人工复核仅在实际支持的可选输入中注明。详细函数调用、可选/失败路径及全部原始依赖边保留在下方与 source_audit.json；演示图不是逐行运行轨迹或性能 profiler。

## 图册与用途

| 图 | 内容 | 文件 |
| --- | --- | --- |
| 01_yolo26n | YOLO26n workflow: calls and data flow | [SVG](01_yolo26n.svg) · [PNG](01_yolo26n.png) · [Mermaid](01_yolo26n.mmd) |
| 02_golfpose_joint | GolfPose joint workflow: calls and data flow | [SVG](02_golfpose_joint.svg) · [PNG](02_golfpose_joint.png) · [Mermaid](02_golfpose_joint.mmd) |
| 03_blazepose | BlazePose GHUM workflow: calls and data flow | [SVG](03_blazepose.svg) · [PNG](03_blazepose.png) · [Mermaid](03_blazepose.mmd) |
| 04_rtmw | RTMW 2D + SwingTrace: calls and data flow | [SVG](04_rtmw.svg) · [PNG](04_rtmw.png) · [Mermaid](04_rtmw.mmd) |
| 05_shared_core | Shared core: execution order and evidence boundaries | [SVG](05_shared_core.svg) · [PNG](05_shared_core.png) · [Mermaid](05_shared_core.mmd) |
| 06_references_scoring | Reference construction and optional posture scoring | [SVG](06_references_scoring.svg) · [PNG](06_references_scoring.png) · [Mermaid](06_references_scoring.mmd) |

四张主流程图分别归纳输入、自动处理、初步结果、证据检查、后续处理、验证和最终产物；05 展示共享内核，06 展示参考构建与可选评分。BlazePose保留原生GHUM与身体代理语义，RTMW保留框中心代理与外部评分限制，不人为添加统一的人工整理或评分步骤。每个详细源码节点恰好归入一个演示阶段；阶段分组记录在 layout.json 和 source_audit.json。06 中参考构建与已保存视频输入属于不同命令，输入框的合并只表示比较所需数据。

## 数据契约与证据边界

| 层 | 契约与语义 |
| --- | --- |
| 原始图像 | BGR 图像与源帧索引；YOLO/GolfPose 共享阶段多数使用名义 FPS；RTMW 和 BlazePose 另存各自修复后的时间轴，尚非统一 canonical timestamps |
| YOLO26n 前端 | COCO17 身体点映射到 GolfPose17；独立 ClubViTPose 产生五球杆点；检测阶段可为 T×22×2，17+2 提升前裁为 T×19×2 |
| GolfPose 前端 | 一次联合人体/球杆模型产生22点；可做条件身体融合与球杆重裁剪，随后同样裁到19点 |
| RTMW 原生输出 | T×133×2 图像像素点及 T×133 分数；前17点用于适配，面部/手指等完整信息用于保存与渲染，没有接入当前阶段核心判断 |
| RTMW 适配输出 | 映射身体17点 + shaft/head框中心代理两点；对应旧接口 shaft/hosel，并非物理标记；缺失头保留缺失 |
| Swing2D | points、valid、filled、boxes、wrist_y、club_confidence、keypoint_confidence 与检测细节。points 之后可能被 apply_track 修改，不能将所有导出 points 都叫未经处理的原始观测 |
| 插值与跟踪 | filled 为模型可用输入；不等于观测成功；valid、confidence、accepted/rejected 与 club_evidence 应保留；插值不可作为精度真值 |
| MixSTE | 虚拟画布归一化输入 T×19×2；243帧时序窗、镜像平均、默认精修路径重叠融合；输出仅覆盖选定挥杆区间，区间外 NaN |
| 选帧 | P1/P4/P7 首先由2D与图像证据锚定，再提升并联合选其余位置；DP失败保留规则结果，并不保证十帧有效 |
| P7 | 球/离位/近球杆头证据在提升前修正P7；导出和评分时 assess_impact 决定资格；不能从3D骨架推导实际碰撞 |
| BlazePose | 原生33点取23点；image_raw/world_raw 为 T×23×5（xyz,visibility,presence）；image_2d 为 T×23×2，world_3d 为 T×23×3 |
| BlazePose P7 | 顶点后最低手部位置代理，没有球接触检测，也没有和 RTMW 等价的 scoring_eligible 判断 |
| 评分 | 读取保存坐标，与参考同阶段比较；14项角度相似度不是 GT accuracy。P7不合格时完整 pose_score=None，可保留 partial_pose_score |

## 运行分支与默认条件

- 图01/02对应公开CLI默认的新推理路径；--no-club-refinement、--no-body-fusion、--no-club-mask、--positions-json 等修改会改变图中的路径。底层 process 的 club_refinement 默认值与公开包装器的默认行为不同。
- YOLOXBodyPose 的目标锁定由 YOLO26n 和 RTMW 复用；GolfPose joint 用自身 previous-box 和 skeleton recovery 实现，不能画成完全相同的身份锁定算法。
- 分割杆身角度恢复在01/02中仅在精修开启且权重存在、未禁用时可用；04明确传入空角度测量以跳过该路径。
- RTMW CUDA身体阶段会预计算并缓存 Results，后续 SwingTraceSequence 回放这些结果；CPU路径按需流式推理。CUDA MixSTE通过 StagedLifter 在提升前迁移设备；阶段并列不表示同时驻留GPU。
- RTMW 的 finally 保存原始人体、球杆及 stage_timing；随后 export / render_wholebody 若失败仍由外层记录失败。batch继续其他视频；validation是产物审计，不是事件正确性GT评估。
- BlazePose失败可能仍有NPZ、渲染和含error的JSON；不能以输出目录存在判断成功。它没有导出和另外三者相同的 identified_frames.npz。
- 仅YOLO26n/GolfPose有公开references/score命令；RTMW导出的兼容包可显式作为其他比较代码输入，但不会自动建立评分参考或执行评分。
- 旧结果可能使 assess_impact 返回 legacy_unverified、scoring_eligible=None，并保留历史评分行为；这不等于证据已验证。人工 --positions-json 则标 reviewed_checkpoint，不是自动物理接触证明。
- workflow.py --from-run 路径仅复制已完成产物并重新导出；不是新推理；GolfPose joint公开入口不提供该选项。

## 程序入口与主要产物

| 工作流 | 入口 | 默认结果根目录 |
| --- | --- | --- |
| YOLO26n | python workflow.py video VIDEO | runs/workflows/videos/ |
| GolfPose joint | python -m golfpose_workflow --video VIDEO | runs/golfpose_workflow/videos/ |
| BlazePose heavy | python -m blazepose_workflow video VIDEO --model heavy | runs/blazepose_workflow/videos/ |
| RTMW + SwingTrace | python -m rtmw_workflow video VIDEO；batch --input-dir DIR | rtmw_workflow/outputs/<batch>/<stem>/ |

YOLO/GolfPose：*_3d.npz/json、P1–P10 JPG、identified_frames.npz/json、workflow.json。RTMW另存wholebody.npz/json、swingtrace_detections.json、frame_evidence.json、downswing_criteria.json、rtmw_2d.mp4、stage_timing.json、run_status.json，以及批次根batch_summary.json/validation.json。BlazePose：*_pose.npz/json、骨架视频、选中图片及成功时的identified_frames.json。

## 源码定位与调用审计

下表列出详细节点及其所属演示阶段，表中序号仅用于源码清单。链接指向实现文件；L为本次AST读取的函数/类起始行。source_audit.json另存结束行、源码SHA256及该定义中的调用表达式；其中类的调用清单包含其方法，不能将其误认为所有调用都在一次运行中发生。

### 01_yolo26n

![YOLO26n workflow: calls and data flow](01_yolo26n.svg)

| 节点 | 所属演示阶段 | 操作 | 源码位置 |
| --- | --- | --- | --- |
| 01 `entry` | stage_2 | workflow.py -> cli.main -> video | [golf_workflows/cli.py](../../golf_workflows/cli.py) · `video` · L186 |
| 02 `source` | stage_1 | Source video + configuration | 输入/概念性数据节点 |
| 03 `roi` | stage_2 | auto_golfer_roi | [golf_workflows/golfer_roi.py](../../golf_workflows/golfer_roi.py) · `auto_golfer_roi` · L49 |
| 04 `det` | stage_2 | OfficialClubDetector: YOLOX 2-class | [golf_workflows/official_yolox.py](../../golf_workflows/official_yolox.py) · `OfficialClubDetector` · L231 |
| 05 `identity` | stage_2 | YOLOXBodyPose.predict_frame | [golf_workflows/detector_pose.py](../../golf_workflows/detector_pose.py) · `YOLOXBodyPose` · L15 |
| 06 `body` | stage_2 | YOLO26n pose inside accepted body crop | [golf_workflows/detector_pose.py](../../golf_workflows/detector_pose.py) · `YOLOXBodyPose` · L15 |
| 07 `club` | stage_2 | ClubViTPose in associated club crop | [golf_workflows/golf_pose_3d.py](../../golf_workflows/golf_pose_3d.py) · `detect_2d` · L315 |
| 08 `map` | stage_2 | coco_to_golfpose | [golf_workflows/golf_pose_3d.py](../../golf_workflows/golf_pose_3d.py) · `coco_to_golfpose` · L247 |
| 09 `retry` | stage_2 | ShaftPredictor recrop retry | [golf_workflows/golf_pose_3d.py](../../golf_workflows/golf_pose_3d.py) · `detect_2d` · L315 |
| 10 `join` | stage_3 | detect_2d returns Swing2D | [golf_workflows/golf_pose_3d.py](../../golf_workflows/golf_pose_3d.py) · `detect_2d` · L315 |
| 11 `adapt` | stage_4 | swing_for_lifter + trailing_absence | [golf_workflows/golf_pose_3d.py](../../golf_workflows/golf_pose_3d.py) · `swing_for_lifter` · L136 |
| 12 `prepare` | stage_4 | Prepare body and club trajectories | [golf_workflows/golf_pose_3d.py](../../golf_workflows/golf_pose_3d.py) · `process` · L1366 |
| 13 `track` | stage_4 | track_club -> apply_track | [golf_workflows/club_tracking.py](../../golf_workflows/club_tracking.py) · `track_club` · L72 |
| 14 `anchors` | stage_4 | detect_refined_phases | [golf_workflows/swing_phases.py](../../golf_workflows/swing_phases.py) · `detect_refined_phases` · L268 |
| 15 `contact` | stage_4 | track_ball / ball_presence / contact_frame | [golf_workflows/golf_pose_3d.py](../../golf_workflows/golf_pose_3d.py) · `contact_frame` · L954 |
| 16 `quality` | stage_4 | Coverage and skeleton gates | [golf_workflows/golf_pose_3d.py](../../golf_workflows/golf_pose_3d.py) · `check_skeleton` · L1319 |
| 17 `canvas` | stage_5 | golf_canvas | [golf_workflows/golf_pose_3d.py](../../golf_workflows/golf_pose_3d.py) · `golf_canvas` · L475 |
| 18 `lift` | stage_5 | MixSTE2 17+2 / lift_sequence | [golf_workflows/golf_pose_3d.py](../../golf_workflows/golf_pose_3d.py) · `lift_sequence` · L554 |
| 19 `refine` | stage_5 | refine_club_3d | [golf_workflows/club_refinement.py](../../golf_workflows/club_refinement.py) · `refine_club_3d` · L60 |
| 20 `select` | stage_6 | Ordered P1-P10 selection | [golf_workflows/position_selection.py](../../golf_workflows/position_selection.py) · `select_positions` · L265 |
| 21 `render` | stage_6 | render_video + save_position_stills | [golf_workflows/golf_pose_3d.py](../../golf_workflows/golf_pose_3d.py) · `render_video` · L725 |
| 22 `arrays` | stage_6 | Full sequence artifacts | [golf_workflows/golf_pose_3d.py](../../golf_workflows/golf_pose_3d.py) · `process` · L1366 |
| 23 `export` | stage_7 | export_identified_frames + assess_impact | [golf_workflows/cli.py](../../golf_workflows/cli.py) · `export_identified_frames` · L109 |
| 24 `ball` | stage_4 | Ball image evidence branch | [golf_workflows/golf_pose_3d.py](../../golf_workflows/golf_pose_3d.py) · `track_ball` · L830 |
| 25 `angles` | stage_4 | Shaft angle measurements | [golf_workflows/club_measurements.py](../../golf_workflows/club_measurements.py) · `shaft_angle_measurements` · L113 |
| 26 `fail` | stage_4 | Reject / diagnostic path | [golf_workflows/golf_pose_3d.py](../../golf_workflows/golf_pose_3d.py) · `process` · L1366 |
| 27 `selected` | stage_8 | Selected-frame bundle | [golf_workflows/cli.py](../../golf_workflows/cli.py) · `export_identified_frames` · L109 |
| 28 `publish` | stage_8 | Publish completed video manifest | [golf_workflows/cli.py](../../golf_workflows/cli.py) · `video` · L186 |
| 29 `score_note` | stage_8 | Separate score command | [golf_workflows/cli.py](../../golf_workflows/cli.py) · `score` · L293 |

调用与数据依赖边：

| 从节点 | 到节点 | 条件/数据 |
| --- | --- | --- |
| `entry` | `source` | 顺序调用/数据传递 |
| `source` | `roi` | 顺序调用/数据传递 |
| `roi` | `det` | 顺序调用/数据传递 |
| `det` | `identity` | 顺序调用/数据传递 |
| `identity` | `body` | 顺序调用/数据传递 |
| `body` | `map` | 顺序调用/数据传递 |
| `map` | `join` | 顺序调用/数据传递 |
| `det` | `club` | club boxes |
| `club` | `retry` | 顺序调用/数据传递 |
| `retry` | `join` | 顺序调用/数据传递 |
| `identity` | `club` | same golfer association |
| `join` | `adapt` | 顺序调用/数据传递 |
| `adapt` | `prepare` | 顺序调用/数据传递 |
| `prepare` | `track` | 顺序调用/数据传递 |
| `track` | `anchors` | 顺序调用/数据传递 |
| `anchors` | `contact` | 顺序调用/数据传递 |
| `contact` | `quality` | 顺序调用/数据传递 |
| `quality` | `canvas` | 顺序调用/数据传递 |
| `canvas` | `lift` | 顺序调用/数据传递 |
| `lift` | `refine` | 顺序调用/数据传递 |
| `refine` | `select` | 顺序调用/数据传递 |
| `select` | `render` | 顺序调用/数据传递 |
| `render` | `arrays` | 顺序调用/数据传递 |
| `arrays` | `export` | 顺序调用/数据传递 |
| `ball` | `contact` | pixels + presence |
| `angles` | `track` | optional angle evidence |
| `quality` | `fail` | fail（可选/失败分支） |
| `export` | `selected` | pass |
| `selected` | `publish` | 顺序调用/数据传递 |
| `selected` | `score_note` | optional; not video inference（可选/失败分支） |

### 02_golfpose_joint

![GolfPose joint workflow: calls and data flow](02_golfpose_joint.svg)

| 节点 | 所属演示阶段 | 操作 | 源码位置 |
| --- | --- | --- | --- |
| 01 `entry` | stage_2 | golfpose_workflow.cli.main -> shared.video | [golfpose_workflow/cli.py](../../golfpose_workflow/cli.py) · `main` · L15 |
| 02 `source` | stage_1 | Source video + workflow-local paths | 输入/概念性数据节点 |
| 03 `roi` | stage_2 | Initial golfer ROI | [golf_workflows/golfer_roi.py](../../golf_workflows/golfer_roi.py) · `auto_golfer_roi` · L49 |
| 04 `det` | stage_2 | YOLOX 1-class golfer-with-club detector | [golf_workflows/golfer_vitpose.py](../../golf_workflows/golfer_vitpose.py) · `GolferViTPose` · L33 |
| 05 `joint` | stage_2 | GolferViTPose.predict_frame / infer_crop | [golf_workflows/golfer_vitpose.py](../../golf_workflows/golfer_vitpose.py) · `GolferViTPose` · L33 |
| 06 `recover` | stage_2 | recover_body | [golf_workflows/golfer_vitpose.py](../../golf_workflows/golfer_vitpose.py) · `GolferViTPose` · L33 |
| 07 `fusion` | stage_2 | fuse_body: conditional YOLO26n recovery | [golf_workflows/golfer_vitpose.py](../../golf_workflows/golfer_vitpose.py) · `GolferViTPose` · L33 |
| 08 `club` | stage_2 | refine_club + ShaftPredictor | [golf_workflows/golfer_vitpose.py](../../golf_workflows/golfer_vitpose.py) · `GolferViTPose` · L33 |
| 09 `join` | stage_3 | GolferViTPose.detect_sequence -> Swing2D | [golf_workflows/golfer_vitpose.py](../../golf_workflows/golfer_vitpose.py) · `GolferViTPose` · L33 |
| 10 `adapt` | stage_4 | swing_for_lifter + trailing_absence | [golf_workflows/golf_pose_3d.py](../../golf_workflows/golf_pose_3d.py) · `swing_for_lifter` · L136 |
| 11 `prepare` | stage_4 | Prepare body and club trajectories | [golf_workflows/golf_pose_3d.py](../../golf_workflows/golf_pose_3d.py) · `process` · L1366 |
| 12 `track` | stage_4 | track_club -> apply_track | [golf_workflows/club_tracking.py](../../golf_workflows/club_tracking.py) · `track_club` · L72 |
| 13 `anchors` | stage_4 | detect_refined_phases | [golf_workflows/swing_phases.py](../../golf_workflows/swing_phases.py) · `detect_refined_phases` · L268 |
| 14 `contact` | stage_4 | track_ball / ball_presence / contact_frame | [golf_workflows/golf_pose_3d.py](../../golf_workflows/golf_pose_3d.py) · `contact_frame` · L954 |
| 15 `quality` | stage_4 | Coverage and skeleton gates | [golf_workflows/golf_pose_3d.py](../../golf_workflows/golf_pose_3d.py) · `check_skeleton` · L1319 |
| 16 `canvas` | stage_5 | golf_canvas | [golf_workflows/golf_pose_3d.py](../../golf_workflows/golf_pose_3d.py) · `golf_canvas` · L475 |
| 17 `lift` | stage_5 | MixSTE2 17+2 / lift_sequence | [golf_workflows/golf_pose_3d.py](../../golf_workflows/golf_pose_3d.py) · `lift_sequence` · L554 |
| 18 `refine` | stage_5 | refine_club_3d | [golf_workflows/club_refinement.py](../../golf_workflows/club_refinement.py) · `refine_club_3d` · L60 |
| 19 `select` | stage_6 | Ordered P1-P10 selection | [golf_workflows/position_selection.py](../../golf_workflows/position_selection.py) · `select_positions` · L265 |
| 20 `render` | stage_6 | render_video + save_position_stills | [golf_workflows/golf_pose_3d.py](../../golf_workflows/golf_pose_3d.py) · `render_video` · L725 |
| 21 `arrays` | stage_6 | Full sequence artifacts | [golf_workflows/golf_pose_3d.py](../../golf_workflows/golf_pose_3d.py) · `process` · L1366 |
| 22 `export` | stage_7 | export_identified_frames + assess_impact | [golf_workflows/cli.py](../../golf_workflows/cli.py) · `export_identified_frames` · L109 |
| 23 `ball` | stage_4 | Ball image evidence branch | [golf_workflows/golf_pose_3d.py](../../golf_workflows/golf_pose_3d.py) · `track_ball` · L830 |
| 24 `angles` | stage_4 | Shaft angle measurements | [golf_workflows/club_measurements.py](../../golf_workflows/club_measurements.py) · `shaft_angle_measurements` · L113 |
| 25 `fail` | stage_4 | Reject / diagnostic path | [golf_workflows/golf_pose_3d.py](../../golf_workflows/golf_pose_3d.py) · `process` · L1366 |
| 26 `selected` | stage_8 | Selected-frame bundle | [golf_workflows/cli.py](../../golf_workflows/cli.py) · `export_identified_frames` · L109 |
| 27 `publish` | stage_8 | Publish completed video manifest | [golf_workflows/cli.py](../../golf_workflows/cli.py) · `video` · L186 |
| 28 `score_note` | stage_8 | Separate score command | [golf_workflows/cli.py](../../golf_workflows/cli.py) · `score` · L293 |

调用与数据依赖边：

| 从节点 | 到节点 | 条件/数据 |
| --- | --- | --- |
| `entry` | `source` | 顺序调用/数据传递 |
| `source` | `roi` | 顺序调用/数据传递 |
| `roi` | `det` | 顺序调用/数据传递 |
| `det` | `joint` | 顺序调用/数据传递 |
| `joint` | `recover` | 顺序调用/数据传递 |
| `recover` | `fusion` | conditional |
| `fusion` | `club` | updated body / hands |
| `recover` | `club` | if no fusion |
| `club` | `join` | 顺序调用/数据传递 |
| `join` | `adapt` | 顺序调用/数据传递 |
| `adapt` | `prepare` | 顺序调用/数据传递 |
| `prepare` | `track` | 顺序调用/数据传递 |
| `track` | `anchors` | 顺序调用/数据传递 |
| `anchors` | `contact` | 顺序调用/数据传递 |
| `contact` | `quality` | 顺序调用/数据传递 |
| `quality` | `canvas` | 顺序调用/数据传递 |
| `canvas` | `lift` | 顺序调用/数据传递 |
| `lift` | `refine` | 顺序调用/数据传递 |
| `refine` | `select` | 顺序调用/数据传递 |
| `select` | `render` | 顺序调用/数据传递 |
| `render` | `arrays` | 顺序调用/数据传递 |
| `arrays` | `export` | 顺序调用/数据传递 |
| `ball` | `contact` | pixels + presence |
| `angles` | `track` | optional angle evidence |
| `quality` | `fail` | fail（可选/失败分支） |
| `export` | `selected` | pass |
| `selected` | `publish` | 顺序调用/数据传递 |
| `selected` | `score_note` | optional; not video inference（可选/失败分支） |

### 03_blazepose

![BlazePose GHUM workflow: calls and data flow](03_blazepose.svg)

| 节点 | 所属演示阶段 | 操作 | 源码位置 |
| --- | --- | --- | --- |
| 01 `entry` | stage_2 | __main__.main -> pipeline.process | [blazepose_workflow/__main__.py](../../blazepose_workflow/__main__.py) · `main` · L9 |
| 02 `source` | stage_1 | Video decode and timestamps | [blazepose_workflow/inference.py](../../blazepose_workflow/inference.py) · `next_stamp` · L62 |
| 03 `pass1` | stage_2 | run_pass: PoseLandmarker VIDEO mode | [blazepose_workflow/inference.py](../../blazepose_workflow/inference.py) · `run_pass` · L120 |
| 04 `choose` | stage_2 | select_golfer | [blazepose_workflow/inference.py](../../blazepose_workflow/inference.py) · `select_golfer` · L79 |
| 05 `roi` | stage_2 | golfer_roi | [blazepose_workflow/inference.py](../../blazepose_workflow/inference.py) · `golfer_roi` · L188 |
| 06 `pass2` | stage_2 | run_pass on enlarged ROI | [blazepose_workflow/inference.py](../../blazepose_workflow/inference.py) · `run_pass` · L120 |
| 07 `merge` | stage_2 | detect: merge ROI and first pass | [blazepose_workflow/inference.py](../../blazepose_workflow/inference.py) · `detect` · L206 |
| 08 `raw` | stage_3 | PoseTrack | [blazepose_workflow/inference.py](../../blazepose_workflow/inference.py) · `PoseTrack` · L26 |
| 09 `2d` | stage_4 | clean_2d | [blazepose_workflow/pipeline.py](../../blazepose_workflow/pipeline.py) · `clean_2d` · L22 |
| 10 `3d` | stage_4 | clean_3d | [blazepose_workflow/pipeline.py](../../blazepose_workflow/pipeline.py) · `clean_3d` · L27 |
| 11 `signals` | stage_5 | select_positions -> swing_signals | [blazepose_workflow/positions.py](../../blazepose_workflow/positions.py) · `select_positions` · L252 |
| 12 `p7` | stage_5 | find_impact: body-only P7 proxy | [blazepose_workflow/positions.py](../../blazepose_workflow/positions.py) · `find_impact` · L170 |
| 13 `arm` | stage_5 | arm_elevation + crossing | [blazepose_workflow/positions.py](../../blazepose_workflow/positions.py) · `arm_elevation` · L71 |
| 14 `finish` | stage_5 | _release / _finish / _enforce_order | [blazepose_workflow/positions.py](../../blazepose_workflow/positions.py) · `select_positions` · L252 |
| 15 `save` | stage_6 | Save full arrays on success OR coverage error | [blazepose_workflow/pipeline.py](../../blazepose_workflow/pipeline.py) · `process` · L33 |
| 16 `render` | stage_6 | render_outputs | [blazepose_workflow/render.py](../../blazepose_workflow/render.py) · `render_outputs` · L44 |
| 17 `summary` | stage_6 | *_pose.json | [blazepose_workflow/pipeline.py](../../blazepose_workflow/pipeline.py) · `process` · L33 |
| 18 `export` | stage_7 | selection available? | [blazepose_workflow/pipeline.py](../../blazepose_workflow/pipeline.py) · `process` · L33 |
| 19 `done` | stage_8 | Body-only P1-P10 export | [blazepose_workflow/pipeline.py](../../blazepose_workflow/pipeline.py) · `process` · L33 |
| 20 `miss` | stage_2 | No accepted pose candidate | [blazepose_workflow/inference.py](../../blazepose_workflow/inference.py) · `run_pass` · L120 |
| 21 `skip` | stage_2 | ROI pass skipped / disabled | [blazepose_workflow/inference.py](../../blazepose_workflow/inference.py) · `detect` · L206 |
| 22 `fail` | stage_5 | SwingCoverageError | [blazepose_workflow/positions.py](../../blazepose_workflow/positions.py) · `SwingCoverageError` · L43 |

调用与数据依赖边：

| 从节点 | 到节点 | 条件/数据 |
| --- | --- | --- |
| `entry` | `source` | 顺序调用/数据传递 |
| `source` | `pass1` | 顺序调用/数据传递 |
| `pass1` | `choose` | 顺序调用/数据传递 |
| `choose` | `roi` | 顺序调用/数据传递 |
| `roi` | `pass2` | 顺序调用/数据传递 |
| `pass2` | `merge` | 顺序调用/数据传递 |
| `merge` | `raw` | 顺序调用/数据传递 |
| `choose` | `miss` | no candidate（可选/失败分支） |
| `miss` | `raw` | missing rows（可选/失败分支） |
| `roi` | `skip` | no ROI（可选/失败分支） |
| `skip` | `raw` | first pass（可选/失败分支） |
| `raw` | `2d` | 顺序调用/数据传递 |
| `raw` | `3d` | 顺序调用/数据传递 |
| `2d` | `signals` | 顺序调用/数据传递 |
| `3d` | `signals` | view / arm geometry |
| `signals` | `p7` | 顺序调用/数据传递 |
| `p7` | `arm` | 顺序调用/数据传递 |
| `arm` | `finish` | 顺序调用/数据传递 |
| `finish` | `save` | 顺序调用/数据传递 |
| `save` | `render` | 顺序调用/数据传递 |
| `render` | `summary` | 顺序调用/数据传递 |
| `summary` | `export` | 顺序调用/数据传递 |
| `export` | `done` | 顺序调用/数据传递 |
| `signals` | `fail` | coverage failure（可选/失败分支） |
| `arm` | `fail` | no follow-through（可选/失败分支） |
| `fail` | `save` | error retained（可选/失败分支） |

### 04_rtmw

![RTMW 2D + SwingTrace: calls and data flow](04_rtmw.svg)

| 节点 | 所属演示阶段 | 操作 | 源码位置 |
| --- | --- | --- | --- |
| 01 `entry` | stage_2 | cli.main -> inputs / resolve_devices | [rtmw_workflow/cli.py](../../rtmw_workflow/cli.py) · `main` · L137 |
| 02 `load` | stage_2 | load_components / runtime.load_model | [rtmw_workflow/cli.py](../../rtmw_workflow/cli.py) · `load_components` · L31 |
| 03 `roi` | stage_1 | run_video -> auto_golfer_roi | [rtmw_workflow/cli.py](../../rtmw_workflow/cli.py) · `run_video` · L53 |
| 04 `decode` | stage_2 | RTMWBodyPose.predict | [rtmw_workflow/backend.py](../../rtmw_workflow/backend.py) · `RTMWBodyPose` · L21 |
| 05 `lock` | stage_2 | YOLOXBodyPose target lock / recovery | [golf_workflows/detector_pose.py](../../golf_workflows/detector_pose.py) · `YOLOXBodyPose` · L15 |
| 06 `rtmw` | stage_2 | official.inference -> model.test_step | [rtmw_workflow/official.py](../../rtmw_workflow/official.py) · `inference` · L42 |
| 07 `adapter` | stage_2 | extract_prediction / body adapter | [rtmw_workflow/backend.py](../../rtmw_workflow/backend.py) · `RTMWBodyPose` · L21 |
| 08 `native` | stage_3 | 133-point raw storage branch | [rtmw_workflow/backend.py](../../rtmw_workflow/backend.py) · `RTMWBodyPose` · L21 |
| 09 `club` | stage_2 | SwingTraceClub.observe | [rtmw_workflow/swingtrace.py](../../rtmw_workflow/swingtrace.py) · `SwingTraceClub` · L90 |
| 10 `map` | stage_2 | SwingTraceSequence.detect_sequence | [rtmw_workflow/swingtrace.py](../../rtmw_workflow/swingtrace.py) · `SwingTraceSequence` · L167 |
| 11 `associate` | stage_2 | associate | [rtmw_workflow/swingtrace.py](../../rtmw_workflow/swingtrace.py) · `associate` · L27 |
| 12 `proxy` | stage_2 | Uncalibrated box-centre proxies | [rtmw_workflow/swingtrace.py](../../rtmw_workflow/swingtrace.py) · `SwingTraceClub` · L90 |
| 13 `join` | stage_3 | Swing2D [T,19,2] + validity / provenance | [rtmw_workflow/swingtrace.py](../../rtmw_workflow/swingtrace.py) · `SwingTraceSequence` · L167 |
| 14 `adapt` | stage_4 | swing_for_lifter + trailing_absence | [golf_workflows/golf_pose_3d.py](../../golf_workflows/golf_pose_3d.py) · `swing_for_lifter` · L136 |
| 15 `prepare` | stage_4 | Prepare body and club trajectories | [golf_workflows/golf_pose_3d.py](../../golf_workflows/golf_pose_3d.py) · `process` · L1366 |
| 16 `track` | stage_4 | track_club -> apply_track | [golf_workflows/club_tracking.py](../../golf_workflows/club_tracking.py) · `track_club` · L72 |
| 17 `anchors` | stage_4 | detect_refined_phases | [golf_workflows/swing_phases.py](../../golf_workflows/swing_phases.py) · `detect_refined_phases` · L268 |
| 18 `contact` | stage_4 | track_ball / ball_presence / contact_frame | [golf_workflows/golf_pose_3d.py](../../golf_workflows/golf_pose_3d.py) · `contact_frame` · L954 |
| 19 `quality` | stage_4 | Coverage and skeleton gates | [golf_workflows/golf_pose_3d.py](../../golf_workflows/golf_pose_3d.py) · `check_skeleton` · L1319 |
| 20 `canvas` | stage_5 | golf_canvas | [golf_workflows/golf_pose_3d.py](../../golf_workflows/golf_pose_3d.py) · `golf_canvas` · L475 |
| 21 `lift` | stage_5 | MixSTE2 17+2 / lift_sequence | [golf_workflows/golf_pose_3d.py](../../golf_workflows/golf_pose_3d.py) · `lift_sequence` · L554 |
| 22 `refine` | stage_5 | refine_club_3d | [golf_workflows/club_refinement.py](../../golf_workflows/club_refinement.py) · `refine_club_3d` · L60 |
| 23 `select` | stage_6 | Ordered P1-P10 selection | [golf_workflows/position_selection.py](../../golf_workflows/position_selection.py) · `select_positions` · L265 |
| 24 `render` | stage_6 | render_video + save_position_stills | [golf_workflows/golf_pose_3d.py](../../golf_workflows/golf_pose_3d.py) · `render_video` · L725 |
| 25 `arrays` | stage_6 | Full sequence artifacts | [golf_workflows/golf_pose_3d.py](../../golf_workflows/golf_pose_3d.py) · `process` · L1366 |
| 26 `export` | stage_7 | export_identified_frames + assess_impact | [golf_workflows/cli.py](../../golf_workflows/cli.py) · `export_identified_frames` · L109 |
| 27 `ball` | stage_4 | Ball image evidence branch | [golf_workflows/golf_pose_3d.py](../../golf_workflows/golf_pose_3d.py) · `track_ball` · L830 |
| 28 `angles` | stage_4 | Explicitly empty angle measurements | [rtmw_workflow/cli.py](../../rtmw_workflow/cli.py) · `run_video` · L53 |
| 29 `fail` | stage_4 | Reject / diagnostic path | [golf_workflows/golf_pose_3d.py](../../golf_workflows/golf_pose_3d.py) · `process` · L1366 |
| 30 `selected` | stage_8 | Selected-frame bundle | [golf_workflows/cli.py](../../golf_workflows/cli.py) · `export_identified_frames` · L109 |
| 31 `enrich` | stage_8 | report.export + frame_evidence | [rtmw_workflow/report.py](../../rtmw_workflow/report.py) · `export` · L26 |
| 32 `evidence` | stage_8 | RTMW export artifacts | [rtmw_workflow/report.py](../../rtmw_workflow/report.py) · `export` · L26 |
| 33 `batch` | stage_8 | CLI status + artifact audit | [rtmw_workflow/cli.py](../../rtmw_workflow/cli.py) · `main` · L137 |
| 34 `score_note` | stage_8 | Downstream comparison: not auto-run | [rtmw_workflow/cli.py](../../rtmw_workflow/cli.py) · `main` · L137 |

调用与数据依赖边：

| 从节点 | 到节点 | 条件/数据 |
| --- | --- | --- |
| `entry` | `load` | 顺序调用/数据传递 |
| `load` | `roi` | 顺序调用/数据传递 |
| `roi` | `decode` | 顺序调用/数据传递 |
| `decode` | `lock` | 顺序调用/数据传递 |
| `lock` | `rtmw` | 顺序调用/数据传递 |
| `rtmw` | `adapter` | 顺序调用/数据传递 |
| `adapter` | `map` | 顺序调用/数据传递 |
| `map` | `join` | 顺序调用/数据传递 |
| `rtmw` | `native` | accepted prediction |
| `adapter` | `club` | same frame + wrists |
| `club` | `associate` | 顺序调用/数据传递 |
| `associate` | `proxy` | 顺序调用/数据传递 |
| `proxy` | `join` | 顺序调用/数据传递 |
| `join` | `adapt` | 顺序调用/数据传递 |
| `adapt` | `prepare` | 顺序调用/数据传递 |
| `prepare` | `track` | 顺序调用/数据传递 |
| `track` | `anchors` | 顺序调用/数据传递 |
| `anchors` | `contact` | 顺序调用/数据传递 |
| `contact` | `quality` | 顺序调用/数据传递 |
| `quality` | `canvas` | 顺序调用/数据传递 |
| `canvas` | `lift` | 顺序调用/数据传递 |
| `lift` | `refine` | 顺序调用/数据传递 |
| `refine` | `select` | 顺序调用/数据传递 |
| `select` | `render` | 顺序调用/数据传递 |
| `render` | `arrays` | 顺序调用/数据传递 |
| `arrays` | `export` | 顺序调用/数据传递 |
| `ball` | `contact` | pixels + presence |
| `angles` | `track` | empty measurement map |
| `quality` | `fail` | fail（可选/失败分支） |
| `export` | `selected` | pass |
| `selected` | `enrich` | 顺序调用/数据传递 |
| `enrich` | `evidence` | 顺序调用/数据传递 |
| `evidence` | `batch` | 顺序调用/数据传递 |
| `fail` | `batch` | failure record（可选/失败分支） |
| `selected` | `score_note` | optional external use（可选/失败分支） |
| `native` | `enrich` | times_ms |
| `native` | `evidence` | 133-point rendering（可选/失败分支） |

### 05_shared_core

![Shared core: execution order and evidence boundaries](05_shared_core.svg)

| 节点 | 所属演示阶段 | 操作 | 源码位置 |
| --- | --- | --- | --- |
| 01 `input` | stage_1 | process receives Swing2D-producing backend | [golf_workflows/golf_pose_3d.py](../../golf_workflows/golf_pose_3d.py) · `process` · L1366 |
| 02 `adapt` | stage_2 | swing_for_lifter -> trim_swing | [golf_workflows/golf_pose_3d.py](../../golf_workflows/golf_pose_3d.py) · `swing_for_lifter` · L136 |
| 03 `raw` | stage_2 | Observed / current points + valid mask | [golf_workflows/golf_pose_3d.py](../../golf_workflows/golf_pose_3d.py) · `Swing2D` · L219 |
| 04 `filled` | stage_2 | fill_gaps -> smooth_keypoints | [golf_workflows/golf_pose_3d.py](../../golf_workflows/golf_pose_3d.py) · `fill_gaps` · L286 |
| 05 `view` | stage_2 | infer_view / infer_handedness | [golf_workflows/position_selection.py](../../golf_workflows/position_selection.py) · `infer_view` · L441 |
| 06 `club` | stage_2 | prepare_club_inputs -> track_club | [golf_workflows/club_tracking.py](../../golf_workflows/club_tracking.py) · `track_club` · L72 |
| 07 `anchors` | stage_3 | detect_refined_phases | [golf_workflows/swing_phases.py](../../golf_workflows/swing_phases.py) · `detect_refined_phases` · L268 |
| 08 `review` | stage_4 | --positions-json override | [golf_workflows/golf_pose_3d.py](../../golf_workflows/golf_pose_3d.py) · `load_reviewed_positions` · L1739 |
| 09 `ball` | stage_3 | track_ball -> ball_presence | [golf_workflows/golf_pose_3d.py](../../golf_workflows/golf_pose_3d.py) · `ball_presence` · L902 |
| 10 `contact` | stage_3 | contact_frame / clubhead_motion | [golf_workflows/golf_pose_3d.py](../../golf_workflows/golf_pose_3d.py) · `contact_frame` · L954 |
| 11 `bracket` | stage_3 | P7_contact.jpg + impact_contact | [golf_workflows/golf_pose_3d.py](../../golf_workflows/golf_pose_3d.py) · `save_contact_bracket` · L1088 |
| 12 `coverage` | stage_4 | Late start + skeleton quality | [golf_workflows/golf_pose_3d.py](../../golf_workflows/golf_pose_3d.py) · `check_skeleton` · L1319 |
| 13 `bad` | stage_4 | Reject with available diagnostics | [golf_workflows/golf_pose_3d.py](../../golf_workflows/golf_pose_3d.py) · `process` · L1366 |
| 14 `normalize` | stage_5 | golf_canvas | [golf_workflows/golf_pose_3d.py](../../golf_workflows/golf_pose_3d.py) · `golf_canvas` · L475 |
| 15 `lift` | stage_5 | lift_sequence -> lift_window -> MixSTE2 | [golf_workflows/golf_pose_3d.py](../../golf_workflows/golf_pose_3d.py) · `lift_window` · L540 |
| 16 `refine` | stage_5 | refine_club_3d | [golf_workflows/club_refinement.py](../../golf_workflows/club_refinement.py) · `refine_club_3d` · L60 |
| 17 `rules` | stage_6 | find_checkpoint_frames | [golf_workflows/golf_pose_3d.py](../../golf_workflows/golf_pose_3d.py) · `process` · L1366 |
| 18 `dp` | stage_6 | ground_roll / level_poses / select_positions | [golf_workflows/position_selection.py](../../golf_workflows/position_selection.py) · `select_positions` · L265 |
| 19 `fallback` | stage_6 | DP result method check | [golf_workflows/golf_pose_3d.py](../../golf_workflows/golf_pose_3d.py) · `process` · L1366 |
| 20 `save` | stage_6 | Render and persist full sequence | [golf_workflows/golf_pose_3d.py](../../golf_workflows/golf_pose_3d.py) · `process` · L1366 |
| 21 `export` | stage_7 | export_identified_frames | [golf_workflows/cli.py](../../golf_workflows/cli.py) · `export_identified_frames` · L109 |
| 22 `eligibility` | stage_7 | assess_impact | [golf_workflows/impact_evidence.py](../../golf_workflows/impact_evidence.py) · `assess_impact` · L4 |
| 23 `bundle` | stage_8 | identified_frames.npz/json | [golf_workflows/cli.py](../../golf_workflows/cli.py) · `export_identified_frames` · L109 |
| 24 `score` | stage_8 | Optional explicit posture comparison | [golf_workflows/compare_standard_frames.py](../../golf_workflows/compare_standard_frames.py) · `compare` · L212 |

调用与数据依赖边：

| 从节点 | 到节点 | 条件/数据 |
| --- | --- | --- |
| `input` | `adapt` | 顺序调用/数据传递 |
| `adapt` | `filled` | 顺序调用/数据传递 |
| `filled` | `view` | 顺序调用/数据传递 |
| `view` | `club` | 顺序调用/数据传递 |
| `club` | `anchors` | 顺序调用/数据传递 |
| `anchors` | `contact` | 顺序调用/数据传递 |
| `contact` | `coverage` | 顺序调用/数据传递 |
| `coverage` | `normalize` | 顺序调用/数据传递 |
| `normalize` | `lift` | 顺序调用/数据传递 |
| `lift` | `refine` | 顺序调用/数据传递 |
| `refine` | `rules` | 顺序调用/数据传递 |
| `rules` | `dp` | 顺序调用/数据传递 |
| `dp` | `save` | 顺序调用/数据传递 |
| `save` | `export` | 顺序调用/数据传递 |
| `export` | `eligibility` | 顺序调用/数据传递 |
| `eligibility` | `bundle` | 顺序调用/数据传递 |
| `bundle` | `score` | 顺序调用/数据传递 |
| `adapt` | `raw` | 顺序调用/数据传递 |
| `raw` | `club` | observations + mask |
| `anchors` | `ball` | search bounds |
| `ball` | `contact` | independent evidence |
| `contact` | `bracket` | before lift |
| `review` | `anchors` | manual override（可选/失败分支） |
| `review` | `rules` | fixed positions（可选/失败分支） |
| `coverage` | `bad` | fail（可选/失败分支） |
| `dp` | `fallback` | method != joint_dp（可选/失败分支） |
| `fallback` | `save` | retain rule positions（可选/失败分支） |
| `bracket` | `eligibility` | contact metadata |

### 06_references_scoring

![Reference construction and optional posture scoring](06_references_scoring.svg)

| 节点 | 所属演示阶段 | 操作 | 源码位置 |
| --- | --- | --- | --- |
| 01 `entry` | stage_1 | cli.references / cli.score | [golf_workflows/cli.py](../../golf_workflows/cli.py) · `references` · L73 |
| 02 `sheets` | stage_1 | Ten reference JPG sheets | [golf_workflows/cli.py](../../golf_workflows/cli.py) · `references` · L73 |
| 03 `bundle` | stage_1 | Completed selected video bundle | [golf_workflows/cli.py](../../golf_workflows/cli.py) · `load_identified_frames` · L266 |
| 04 `panels` | stage_2 | crop_panels -> detect_view | [golf_workflows/standard_frames.py](../../golf_workflows/standard_frames.py) · `process_sheet` · L481 |
| 05 `still` | stage_2 | lift_still -> MixSTE2 | [golf_workflows/standard_frames.py](../../golf_workflows/standard_frames.py) · `lift_still` · L203 |
| 06 `align` | stage_2 | normalize_pose / align_to_anchor / fuse_views | [golf_workflows/standard_frames.py](../../golf_workflows/standard_frames.py) · `fuse_views` · L345 |
| 07 `overlay` | stage_2 | build_reference_club_overlay | [golf_workflows/standard_frames.py](../../golf_workflows/standard_frames.py) · `build_reference_club_overlay` · L393 |
| 08 `reference` | stage_3 | joints.npz: reference_3d | [golf_workflows/standard_frames.py](../../golf_workflows/standard_frames.py) · `process_sheet` · L481 |
| 09 `validate_ref` | stage_4 | validate_reference_set -> publish | [golf_workflows/cli.py](../../golf_workflows/cli.py) · `validate_reference_set` · L48 |
| 10 `validate_video` | stage_4 | load_identified_frames | [golf_workflows/cli.py](../../golf_workflows/cli.py) · `load_identified_frames` · L266 |
| 11 `impact` | stage_4 | compare -> assess_impact | [golf_workflows/compare_standard_frames.py](../../golf_workflows/compare_standard_frames.py) · `compare` · L212 |
| 12 `match` | stage_5 | Position-to-position matching | [golf_workflows/compare_standard_frames.py](../../golf_workflows/compare_standard_frames.py) · `compare` · L212 |
| 13 `normalize` | stage_5 | normalize_pose + best_yaw | [golf_workflows/compare_standard_frames.py](../../golf_workflows/compare_standard_frames.py) · `compare` · L212 |
| 14 `angles` | stage_6 | posture_angles -> posture_gap | [golf_workflows/compare_standard_frames.py](../../golf_workflows/compare_standard_frames.py) · `posture_angles` · L151 |
| 15 `partial` | stage_6 | Complete vs partial assessment | [golf_workflows/compare_standard_frames.py](../../golf_workflows/compare_standard_frames.py) · `compare` · L212 |
| 16 `save` | stage_7 | score.json + comparison JPGs | [golf_workflows/cli.py](../../golf_workflows/cli.py) · `score` · L293 |

调用与数据依赖边：

| 从节点 | 到节点 | 条件/数据 |
| --- | --- | --- |
| `entry` | `sheets` | references command |
| `entry` | `bundle` | score command |
| `sheets` | `panels` | 顺序调用/数据传递 |
| `panels` | `still` | 顺序调用/数据传递 |
| `still` | `align` | 顺序调用/数据传递 |
| `align` | `overlay` | 顺序调用/数据传递 |
| `overlay` | `reference` | 顺序调用/数据传递 |
| `reference` | `validate_ref` | 顺序调用/数据传递 |
| `validate_ref` | `match` | 顺序调用/数据传递 |
| `bundle` | `validate_video` | 顺序调用/数据传递 |
| `validate_video` | `impact` | 顺序调用/数据传递 |
| `impact` | `match` | 顺序调用/数据传递 |
| `match` | `normalize` | 顺序调用/数据传递 |
| `normalize` | `angles` | 顺序调用/数据传递 |
| `angles` | `partial` | 顺序调用/数据传递 |
| `partial` | `save` | 顺序调用/数据传递 |

## 重建与检查

```powershell
python results/build_workflow_diagrams.py
```

生成器只读取源码，不导入模型、不读取挥杆视频、不执行推理。每个有源码关联的节点必须通过AST符号存在检查；阶段分组必须完整且不重复覆盖所有详细节点。逐图layout.json保存阶段、路由坐标与碰撞检查结果，连线不得穿过无关节点或注释框。SVG和PNG由同一几何坐标与字体度量生成；Mermaid采用TB方向与22px字体；HTML内嵌SVG提供离线缩放、平移与阶段追踪。布局实现位于 [workflow_diagram_layout.py](../workflow_diagram_layout.py)，内容归类位于 [workflow_diagram_content.py](../workflow_diagram_content.py)。

本次视觉更新由项目内Python生成器完成，无额外网络或第三方图表服务依赖。
