# T2 重跑后数据更新

> [!NOTE] 历史开发快照说明（2026-12-06）
> 本文件保留 **2026-11-20** 的 5 视频（3 段 7 标签）开发期 pilot 记录。正式外部事件主对比、强基线配对 95% CI、P1 偏移拆解、T4 视角分层与 T5 消融表请见 [paper_results_tables.md](paper_results_tables.md)。

本次按用户完成的八次重跑更新五段视频的四方法试验。其余格采用当前最近修改的 identified_frames.json，逐项路径在下表冻结。此规则用于库存更新，历史配置日期仍存在差异。


## 研究主线与证据用途（2026-11-20 更新）

本表服务于“提高挥杆阶段关键事件定位精度的方法流”的开发验证，不能由现有系统排名代替方法贡献消融。下面的原始数值、试验路径和七事件核算保持不变；本次没有新增运行、标注或重新计算指标。

与 [研究规划](paper%20planning.md) 一致，正式证据需要 Full/合理基线的统一事件评价与核心模块消融。四流程在感知、球杆、跟踪和选择上均有差异，因此现表只支持整个配置的观察，不能隔离 RTMW 网络、球杆证据或联合选择的单独作用。

## 八次重跑验收

| Workflow | 视频 | 结果目录 | 阶段数 | 输出完整 |
| --- | --- | --- | --- | --- |
| YOLO26n | 005.mp4 | [runs/workflows/videos/005](../runs/workflows/videos/005/skeleton_diagnostics.json) | 0 | false |
| YOLO26n | w07.mp4 | [runs/workflows/videos/w07](../runs/workflows/videos/w07/w07_3d.json) | 10 | true |
| GolfPose joint | 008.mp4 | [runs/golfpose_workflow/videos/008](../runs/golfpose_workflow/videos/008/008_3d.json) | 0 | false |
| GolfPose joint | w03.mp4 | [runs/golfpose_workflow/videos/w03](../runs/golfpose_workflow/videos/w03/w03_3d.json) | 10 | true |
| GolfPose joint | w07.mp4 | [runs/golfpose_workflow/videos/w07_20261118_163717_205078](../runs/golfpose_workflow/videos/w07_20261118_163717_205078/w07_3d.json) | 0 | false |
| BlazePose heavy | 010.mp4 | [runs/blazepose_workflow/videos/010_20261118_155236](../runs/blazepose_workflow/videos/010_20261118_155236/010_pose.json) | 10 | true |
| BlazePose heavy | w03.mp4 | [runs/blazepose_workflow/videos/w03_20261118_160139](../runs/blazepose_workflow/videos/w03_20261118_160139/w03_pose.json) | 10 | true |
| BlazePose heavy | w07.mp4 | [runs/blazepose_workflow/videos/w07_20261118_165012](../runs/blazepose_workflow/videos/w07_20261118_165012/w07_pose.json) | 10 | true |

五次重跑导出了完整十阶段，三次未获得阶段清单。YOLO26n 005 的 skeleton_diagnostics.json 记录 lost_frames=104、longest_gap_frames=90、lost_fraction=0.216；目录尚无对应选帧与坐标包。GolfPose 008 的 clip_trim 为 decoded_frames=322、used_frames=[0,66]；GolfPose w07 的对应值为 53 和 [0,6]，两者 selector=joint_dp_unavailable，positions 均为空。阶段不足保留在统计中，CLI 退出码未留存，以上状态以现有产物判定。

## 五段视频结果矩阵

| 视频 | YOLO26n | GolfPose joint | BlazePose heavy | RTMW 2D + SwingTrace |
| --- | --- | --- | --- | --- |
| 005.mp4 | 0/10 | 10/10 | 10/10 | 10/10 |
| 008.mp4 | 10/10 | 0/10 | 10/10 | 10/10 |
| 010.mp4 | 10/10 | 10/10 | 10/10 | 10/10 |
| w03.mp4 | 10/10 | 10/10 | 10/10 | 10/10 |
| w07.mp4 | 10/10 | 0/10 | 10/10 | 10/10 |

五段视频均已找到四方法的尝试产物。其中 010.mp4、w03.mp4 均有四方法完整十阶段输出。005、008、w07 的无阶段产物继续计入试验。

## T2 当前可计算的开发期结果

现有种子标签只覆盖 005 的 P1/P8/P9、008 的 P1/P2、010 的 P2/P5，共三段七事件。w03 和 w07 尚无种子阶段标签。PCE 主列按三段视频各自均值再平均；micro 按七事件直接平均。缺失预测计错误。误差仅对有预测标签计算，并同时列标签预测覆盖。P90 使用 NumPy 默认线性插值。

| Workflow | 完整阶段导出/5 | 预测槽位/50 | 标签预测/7 | PCE@1 macro | PCE@2 macro | PCE@1 micro | PCE@2 micro | Median/P90 frames（有预测） |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| YOLO26n | 4/5 | 40/50 | 4/7 | 50.00% | 50.00% | 42.86% | 42.86% | 0.00 / 16.10 |
| GolfPose joint | 3/5 | 30/50 | 5/7 | 0.00% | 11.11% | 0.00% | 14.29% | 8.00 / 14.80 |
| BlazePose heavy | 5/5 | 50/50 | 7/7 | 50.00% | 50.00% | 57.14% | 57.14% | 1.00 / 6.80 |
| RTMW 2D + SwingTrace | 5/5 | 50/50 | 7/7 | 50.00% | 61.11% | 42.86% | 57.14% | 2.00 / 4.80 |

完整阶段导出及预测槽位列描述程序产物覆盖。正式 Event coverage 的可评价分母、Valid sequence rate 的逐阶段正确性仍需人工标签。毫秒误差、Body PCK@0.10、Valid sequence rate、可比 E2E 均保留 NA。七事件开发结果可用于检查评估逻辑，论文总体排名有待完整统一实验。

## 七事件逐项核算

| Workflow | 视频 | position | label_range | predicted_frame | error_frames |
| --- | --- | --- | --- | --- | --- |
| YOLO26n | 005.mp4 | p1 | [100, 108] | NA | missing |
| YOLO26n | 005.mp4 | p8 | [240, 244] | NA | missing |
| YOLO26n | 005.mp4 | p9 | [252, 254] | NA | missing |
| YOLO26n | 008.mp4 | p1 | [85, 92] | 87 | 0 |
| YOLO26n | 008.mp4 | p2 | [116, 122] | 118 | 0 |
| YOLO26n | 010.mp4 | p2 | [80, 84] | 107 | 23 |
| YOLO26n | 010.mp4 | p5 | [153, 155] | 154 | 0 |
| GolfPose joint | 005.mp4 | p1 | [100, 108] | 84 | 16 |
| GolfPose joint | 005.mp4 | p8 | [240, 244] | 248 | 4 |
| GolfPose joint | 005.mp4 | p9 | [252, 254] | 250 | 2 |
| GolfPose joint | 008.mp4 | p1 | [85, 92] | NA | missing |
| GolfPose joint | 008.mp4 | p2 | [116, 122] | NA | missing |
| GolfPose joint | 010.mp4 | p2 | [80, 84] | 72 | 8 |
| GolfPose joint | 010.mp4 | p5 | [153, 155] | 140 | 13 |
| BlazePose heavy | 005.mp4 | p1 | [100, 108] | 109 | 1 |
| BlazePose heavy | 005.mp4 | p8 | [240, 244] | 242 | 0 |
| BlazePose heavy | 005.mp4 | p9 | [252, 254] | 254 | 0 |
| BlazePose heavy | 008.mp4 | p1 | [85, 92] | 91 | 0 |
| BlazePose heavy | 008.mp4 | p2 | [116, 122] | 130 | 8 |
| BlazePose heavy | 010.mp4 | p2 | [80, 84] | 88 | 4 |
| BlazePose heavy | 010.mp4 | p5 | [153, 155] | 147 | 6 |
| RTMW 2D + SwingTrace | 005.mp4 | p1 | [100, 108] | 112 | 4 |
| RTMW 2D + SwingTrace | 005.mp4 | p8 | [240, 244] | 237 | 3 |
| RTMW 2D + SwingTrace | 005.mp4 | p9 | [252, 254] | 256 | 2 |
| RTMW 2D + SwingTrace | 008.mp4 | p1 | [85, 92] | 98 | 6 |
| RTMW 2D + SwingTrace | 008.mp4 | p2 | [116, 122] | 121 | 0 |
| RTMW 2D + SwingTrace | 010.mp4 | p2 | [80, 84] | 80 | 0 |
| RTMW 2D + SwingTrace | 010.mp4 | p5 | [153, 155] | 155 | 0 |

## 全部二十格的证据与选帧

| Workflow | 视频 | 原始证据 | P1–P10（NA 为空） |
| --- | --- | --- | --- |
| YOLO26n | 005.mp4 | [runs/workflows/videos/005/skeleton_diagnostics.json](../runs/workflows/videos/005/skeleton_diagnostics.json) | NA, NA, NA, NA, NA, NA, NA, NA, NA, NA |
| YOLO26n | 008.mp4 | [runs/workflows/videos/008_20261110_114648_534888/008_3d.json](../runs/workflows/videos/008_20261110_114648_534888/008_3d.json) | 87, 118, 145, 179, 198, 205, 215, 223, 227, 242 |
| YOLO26n | 010.mp4 | [runs/workflows/videos/010_20261110_124645_499963/010_3d.json](../runs/workflows/videos/010_20261110_124645_499963/010_3d.json) | 48, 107, 109, 139, 154, 160, 168, 174, 180, 196 |
| YOLO26n | w03.mp4 | [runs/workflows/videos/w03_20261109_155257_745976/w03_3d.json](../runs/workflows/videos/w03_20261109_155257_745976/w03_3d.json) | 4, 11, 22, 30, 36, 37, 38, 39, 40, 45 |
| YOLO26n | w07.mp4 | [runs/workflows/videos/w07/w07_3d.json](../runs/workflows/videos/w07/w07_3d.json) | 11, 15, 21, 26, 30, 32, 35, 36, 37, 45 |
| GolfPose joint | 005.mp4 | [runs/golfpose_workflow/videos/005_20261104_154021_433343/005_3d.json](../runs/golfpose_workflow/videos/005_20261104_154021_433343/005_3d.json) | 84, 133, 141, 177, 195, 214, 226, 248, 250, 346 |
| GolfPose joint | 008.mp4 | [runs/golfpose_workflow/videos/008/008_3d.json](../runs/golfpose_workflow/videos/008/008_3d.json) | NA, NA, NA, NA, NA, NA, NA, NA, NA, NA |
| GolfPose joint | 010.mp4 | [runs/golfpose_workflow/videos/010_17plus2_20261104/010_3d.json](../runs/golfpose_workflow/videos/010_17plus2_20261104/010_3d.json) | 60, 72, 103, 139, 140, 141, 167, 175, 180, 197 |
| GolfPose joint | w03.mp4 | [runs/golfpose_workflow/videos/w03/w03_3d.json](../runs/golfpose_workflow/videos/w03/w03_3d.json) | 3, 13, 19, 31, 35, 36, 38, 39, 40, 44 |
| GolfPose joint | w07.mp4 | [runs/golfpose_workflow/videos/w07_20261118_163717_205078/w07_3d.json](../runs/golfpose_workflow/videos/w07_20261118_163717_205078/w07_3d.json) | NA, NA, NA, NA, NA, NA, NA, NA, NA, NA |
| BlazePose heavy | 005.mp4 | [runs/blazepose_workflow/videos/005_20261110_160522/005_pose.json](../runs/blazepose_workflow/videos/005_20261110_160522/005_pose.json) | 109, 126, 144, 176, 201, 205, 221, 242, 254, 276 |
| BlazePose heavy | 008.mp4 | [runs/blazepose_workflow/videos/008_20261110_110626/008_pose.json](../runs/blazepose_workflow/videos/008_20261110_110626/008_pose.json) | 91, 130, 150, 176, 190, 191, 192, 193, 194, 248 |
| BlazePose heavy | 010.mp4 | [runs/blazepose_workflow/videos/010_20261118_155236/010_pose.json](../runs/blazepose_workflow/videos/010_20261118_155236/010_pose.json) | 55, 88, 109, 136, 147, 160, 165, 174, 181, 195 |
| BlazePose heavy | w03.mp4 | [runs/blazepose_workflow/videos/w03_20261118_160139/w03_pose.json](../runs/blazepose_workflow/videos/w03_20261118_160139/w03_pose.json) | 5, 14, 19, 28, 35, 36, 38, 40, 41, 44 |
| BlazePose heavy | w07.mp4 | [runs/blazepose_workflow/videos/w07_20261118_165012/w07_pose.json](../runs/blazepose_workflow/videos/w07_20261118_165012/w07_pose.json) | 6, 19, 20, 26, 32, 33, 34, 35, 36, 43 |
| RTMW 2D + SwingTrace | 005.mp4 | [rtmw_workflow/outputs/20261112_170413_908542/005/005_3d.json](../rtmw_workflow/outputs/20261112_170413_908542/005/005_3d.json) | 112, 124, 146, 175, 200, 215, 225, 237, 256, 304 |
| RTMW 2D + SwingTrace | 008.mp4 | [rtmw_workflow/outputs/20261112_164846_282477/008/008_3d.json](../rtmw_workflow/outputs/20261112_164846_282477/008/008_3d.json) | 98, 121, 144, 178, 198, 204, 215, 223, 232, 264 |
| RTMW 2D + SwingTrace | 010.mp4 | [rtmw_workflow/outputs/20261113_150320_085302/010/010_3d.json](../rtmw_workflow/outputs/20261113_150320_085302/010/010_3d.json) | 60, 80, 107, 138, 155, 160, 168, 174, 181, 209 |
| RTMW 2D + SwingTrace | w03.mp4 | [rtmw_workflow/outputs/20261113_145419_693452/w03/w03_3d.json](../rtmw_workflow/outputs/20261113_145419_693452/w03/w03_3d.json) | 5, 14, 21, 29, 35, 37, 38, 39, 40, 46 |
| RTMW 2D + SwingTrace | w07.mp4 | [rtmw_workflow/outputs/20261113_143548_004755/w07/w07_3d.json](../rtmw_workflow/outputs/20261113_143548_004755/w07/w07_3d.json) | 9, 14, 20, 27, 30, 32, 34, 36, 37, 46 |

## 仍需补齐

- 阶段真值需覆盖五段的可评价位置，并记录不存在及不可观察状态。w03/w07 当前为空，其他三段只有七个种子区间。
- 人体 PCK 需同帧独立人工 12 关节标注及统一关节语义、原始/清理预测口径。
- 毫秒误差需统一源帧时间轴。RTMW 与 BlazePose 有原生 times_ms，跨方法比较需要统一解码映射。
- 三个无阶段结果的 CLI 退出码、运行命令和统一计时尚缺。保留当前诊断，排查自动裁剪和目标保持后可另建配置重跑。
- 新增八次重跑没有统一 E2E 日志。RTMW 保存的 seconds 不含共享初始化，保留历史参考值，正式计时需同一边界和重复测量。
- 混合日期历史试验需记录配置版本，正式同配置比较可另行执行并保留当前失败记录。

原始字段、全部诊断、精确来源路径及输入摘要保存在 [paper T2 data.json](../results/paper T2 data.json)。

## 当前结果的写作解释与下一步

- RTMW 的开发期 PCE@2 macro 为 61.11%，在此表最高；PCE@2 micro 为 57.14%，与 BlazePose 持平。macro 与 micro 的排序差异要一起保留。
- RTMW 有预测事件的误差中位数为 2 帧，BlazePose 为 1 帧；P90 分别为 4.80、6.80 帧。不同统计量体现不同误差分布，不能写成所有意义上“最接近”。
- RTMW 与 BlazePose 均有 5/5 完整阶段导出，这是产物覆盖；不是五次挥杆都定位正确。七个标签也不是七个独立挥杆。
- 该子集只有三视频七个开发事件，没有 P7 事件精度证据、人体空间 GT 或模块消融；不能支持高尔夫人体 2D 最准、触球最准确或新增机制已验证。

当前可用表述：开发试验中，所提组合在 PCE@2 macro 上呈现改善潜力，并暴露了平均方式和误差分布差异；仍需完整事件标签和独立测试。

正式更新顺序：补齐同集合 P1–P10 可观测性/双人 GT → 冻结 Full 与基线 → 统一时间/失败协议重评 → 球杆证据及联合选择等核心消融 → 逐阶段与条件分析。人体空间、后端替换、P7 专项和计时依照保留的研究主张扩充。

未来正式 T2 使用新的明确版本/清单生成，不以最新文件时间混选配置；当前表保留为 development pilot。最新值来自重新计算的冻结结果时，再逐项更新实测表，不将本文的设计说明当成已完成实验。
