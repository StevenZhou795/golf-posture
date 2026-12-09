# T1 数据组成与工作流输出核对

> [!NOTE] 历史快照说明（2026-12-06）
> 本文件保留 **2026-11-20** 对本地 29 个源视频（23 个字节级唯一文件）的历史库存盘点。已冻结的外部基准（GolfDB `official_1`、GolfSwing CUDA FP32）正式汇总表请见 [paper_results_tables.md](paper_results_tables.md)，论文总纲见 [paper_outline.md](paper_outline.md)。

按仓库原始文件名、扩展名、字段名和字段值整理。链接指向原始 CSV、JSON 和视频文件。


## 文档用途与时间口径（2026-11-20 更新）

本文件是数据来源与历史产物库存，用于说明评估材料的来源；不是正式事件准确率主结果。研究主线为“提出提高挥杆阶段定位精度的方法流”，见 [研究规划](paper%20planning.md) 与 [数据依据](dataset%20description.md)。本次不重跑审计、不修改下面的原始统计值或导出清单。

下面“四条共同覆盖 0 个”属于该轮历史导出核对口径，不代表当前最新尝试集合。后续 [T2 更新](paper%20T2%20data.md) 已记录五视频×四方法尝试，010/w03 有四者完整输出；失败样本仍保留。历史导出次数、当前试验任务数和独立测试挥杆数分别统计，不能混算。

正式 T1 还需补充：swing_id/source_group、开发暴露与 split、独立球手/场次、事件可评价数量及双人标注一致性。空间标注数量仅在有对应子集时列出；文件去重数量不证明独立性。产物完整不等于事件正确，程序失败也不自动意味着输入原片缺阶段。

## T1-A 源视频库存

| source_domain | 源文件数 | SHA256 唯一文件数 | 重复组数 | 去重后 frames_reported 求和 |
| --- | --- | --- | --- | --- |
| `pro_refs` | 21 | 20 | 1 | 6480 |
| `user_swings` | 8 | 3 | 2 | 488 |
| `Total` | 29 | 23 | 3 | 6968 |

完整哈希及名义元数据见 [benchmarks\paper_audit\video_manifest.csv](../benchmarks/paper_audit/video_manifest.csv)。SHA256 唯一文件数仅反映文件去重。用户视频 1785648828688618000_swing.mp4 已观察到解码后端间的帧数差异，原清单的名义帧数照录。

## T1-B 四工作流输出覆盖

| Workflow | 通过核对的导出次数 | 对应源路径数 | SHA256 唯一源文件数 | 源文件原名 |
| --- | --- | --- | --- | --- |
| YOLO26n | 13 | 5 | 5 | `008.mp4`, `009.mp4`, `010.mp4`, `w01.mp4`, `w03.mp4` |
| GolfPose joint | 8 | 3 | 3 | `005.mp4`, `010.mp4`, `w09.mp4` |
| BlazePose GHUM | 7 | 3 | 3 | `005.mp4`, `006.mp4`, `008.mp4` |
| RTMW-X 2D + SwingTrace YOLO11m | 11 | 6 | 6 | `005.mp4`, `007.mp4`, `008.mp4`, `010.mp4`, `w03.mp4`, `w07.mp4` |

四条工作流各有成功导出。至少一条工作流覆盖 **10** 个 SHA256 唯一源文件。四条共同覆盖 **0** 个。重复运行和重导出计入导出次数，各源文件按 SHA256 去重后计数。历史运行配置可能不同。

核对项目包括 P1–P10 的十个严格递增源帧号、与配套 JSON 或 NPZ 的一致性、阶段 JPG 存在、渲染视频首帧可解码。RTMW 额外核对 batch_summary.json 的 rtmw-x-2d 与 swingtrace-yolo11m、run_status.json 的 success、133 点数组及球杆输出。成功指输出完整性。阶段准确性、P7 评分资格另有评价口径。

## 源视频明细

| clip_id | path | sha256 前 12 位 | frames_reported | fps_reported | width | height | duration_nominal_s | 导出次数（YOLO / GolfPose / BlazePose / RTMW） |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `001` | [pro_refs/001.mp4](../pro_refs/001.mp4) | `13183580bd52` | 569 | 30.0 | 720 | 1280 | 18.967 | 0 / 0 / 0 / 0 |
| `002` | [pro_refs/002.mp4](../pro_refs/002.mp4) | `c347eb965a3f` | 1220 | 30.0 | 718 | 952 | 40.667 | 0 / 0 / 0 / 0 |
| `003` | [pro_refs/003.mp4](../pro_refs/003.mp4) | `792e5f3e1371` | 615 | 30.0 | 720 | 1280 | 20.5 | 0 / 0 / 0 / 0 |
| `004` | [pro_refs/004.mp4](../pro_refs/004.mp4) | `e9866164bf3a` | 788 | 30.0 | 720 | 1280 | 26.267 | 0 / 0 / 0 / 0 |
| `005` | [pro_refs/005.mp4](../pro_refs/005.mp4) | `0251a3623eb5` | 573 | 29.94773519163763 | 720 | 1280 | 19.133 | 0 / 2 / 5 / 3 |
| `006` | [pro_refs/006.mp4](../pro_refs/006.mp4) | `13183580bd52` | 569 | 30.0 | 720 | 1280 | 18.967 | 0 / 0 / 1 / 0 |
| `007` | [pro_refs/007.mp4](../pro_refs/007.mp4) | `d2c400a46798` | 610 | 30.0 | 720 | 1280 | 20.333 | 0 / 0 / 0 / 1 |
| `008` | [pro_refs/008.mp4](../pro_refs/008.mp4) | `47c627e5b9be` | 322 | 30.0 | 592 | 1280 | 10.733 | 4 / 0 / 1 / 2 |
| `009` | [pro_refs/009.mp4](../pro_refs/009.mp4) | `bf16623f0520` | 509 | 29.941176470588236 | 720 | 1280 | 17.0 | 1 / 0 / 0 / 0 |
| `010` | [pro_refs/010.mp4](../pro_refs/010.mp4) | `8d68cad0c2b6` | 252 | 29.18918918918919 | 592 | 1280 | 8.633 | 4 / 2 / 0 / 1 |
| `8b83acf159769157da0baa709a1fe55b` | [pro_refs/8b83acf159769157da0baa709a1fe55b.mp4](../pro_refs/8b83acf159769157da0baa709a1fe55b.mp4) | `b9dfec230d25` | 156 | 30.0 | 244 | 480 | 5.2 | 0 / 0 / 0 / 0 |
| `b85ed0b4db566e63bce190824c2f2196` | [pro_refs/b85ed0b4db566e63bce190824c2f2196.mp4](../pro_refs/b85ed0b4db566e63bce190824c2f2196.mp4) | `58872e3e664e` | 364 | 30.0 | 320 | 568 | 12.133 | 0 / 0 / 0 / 0 |
| `w01` | [pro_refs/w01.mp4](../pro_refs/w01.mp4) | `a25b5dd6dc76` | 58 | 28.524590163934427 | 592 | 1280 | 2.033 | 2 / 0 / 0 / 0 |
| `w02` | [pro_refs/w02.mp4](../pro_refs/w02.mp4) | `0e2ab168facc` | 59 | 29.016393442622952 | 592 | 1280 | 2.033 | 0 / 0 / 0 / 0 |
| `w03` | [pro_refs/w03.mp4](../pro_refs/w03.mp4) | `499f7a2bcc0f` | 52 | 27.36842105263158 | 592 | 1280 | 1.9 | 2 / 0 / 0 / 2 |
| `w04` | [pro_refs/w04.mp4](../pro_refs/w04.mp4) | `c5136cadb270` | 58 | 27.61904761904762 | 592 | 1280 | 2.1 | 0 / 0 / 0 / 0 |
| `w05` | [pro_refs/w05.mp4](../pro_refs/w05.mp4) | `de996bac3ee7` | 56 | 29.473684210526315 | 592 | 1280 | 1.9 | 0 / 0 / 0 / 0 |
| `w06` | [pro_refs/w06.mp4](../pro_refs/w06.mp4) | `8b152ff6aefb` | 59 | 29.5 | 448 | 960 | 2.0 | 0 / 0 / 0 / 0 |
| `w07` | [pro_refs/w07.mp4](../pro_refs/w07.mp4) | `90edce3f9034` | 53 | 29.444444444444443 | 592 | 1280 | 1.8 | 0 / 0 / 0 / 2 |
| `w08` | [pro_refs/w08.mp4](../pro_refs/w08.mp4) | `7a4582ac32ae` | 61 | 30.0 | 448 | 960 | 2.033 | 0 / 0 / 0 / 0 |
| `w09` | [pro_refs/w09.mp4](../pro_refs/w09.mp4) | `f21cd3c59196` | 46 | 28.163265306122447 | 592 | 1280 | 1.633 | 0 / 4 / 0 / 0 |
| `1785642572528296000_swing` | [user_swings/1785642572528296000_swing.mov](../user_swings/1785642572528296000_swing.mov) | `0bd400b14abf` | 331 | 30.0 | 720 | 1280 | 11.033 | 0 / 0 / 0 / 0 |
| `1785642665848083000_swing` | [user_swings/1785642665848083000_swing.mov](../user_swings/1785642665848083000_swing.mov) | `0bd400b14abf` | 331 | 30.0 | 720 | 1280 | 11.033 | 0 / 0 / 0 / 0 |
| `1785648136831667000_swing` | [user_swings/1785648136831667000_swing.mp4](../user_swings/1785648136831667000_swing.mp4) | `0bd400b14abf` | 331 | 30.0 | 720 | 1280 | 11.033 | 0 / 0 / 0 / 0 |
| `1785648274128019000_swing` | [user_swings/1785648274128019000_swing.mp4](../user_swings/1785648274128019000_swing.mp4) | `0bd400b14abf` | 331 | 30.0 | 720 | 1280 | 11.033 | 0 / 0 / 0 / 0 |
| `1785648828688618000_swing` | [user_swings/1785648828688618000_swing.mp4](../user_swings/1785648828688618000_swing.mp4) | `e1c3b782a056` | 90 | 24.31337235479514 | 720 | 1280 | 3.702 | 0 / 0 / 0 / 0 |
| `1785648997934879000_swing` | [user_swings/1785648997934879000_swing.mp4](../user_swings/1785648997934879000_swing.mp4) | `7d94033274f0` | 67 | 30.18018018018018 | 406 | 724 | 2.22 | 0 / 0 / 0 / 0 |
| `1787044930565515000_swing` | [user_swings/1787044930565515000_swing.mp4](../user_swings/1787044930565515000_swing.mp4) | `7d94033274f0` | 67 | 30.18018018018018 | 406 | 724 | 2.22 | 0 / 0 / 0 / 0 |
| `1787048162743920000_swing` | [user_swings/1787048162743920000_swing.mp4](../user_swings/1787048162743920000_swing.mp4) | `7d94033274f0` | 67 | 30.18018018018018 | 406 | 724 | 2.22 | 0 / 0 / 0 / 0 |

导出次数归到实际读取的源文件路径。001.mp4 和 006.mp4 内容相同，BlazePose 的运行读取 006.mp4。

## 成功导出明细

原样列出 metadata 的 view 与 handedness 供复核。空值显示为 —。

### YOLO26n

| 源路径 | 运行目录（链接至 identified_frames.json） | 原始 metadata | 输出视频 | frames | fps | view | handedness | pose_backend.pose_backend | from_run |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `pro_refs/008.mp4` | [runs/workflows/videos/008](../runs/workflows/videos/008/identified_frames.json) | [008_3d.json](../runs/workflows/videos/008/008_3d.json) | [008_3d.avi](../runs/workflows/videos/008/008_3d.avi) | `322` | `30.0` | `face_on` | `left` | `yolo26n-pose` | — |
| `pro_refs/008.mp4` | [runs/workflows/videos/008_20261106_094100_122096](../runs/workflows/videos/008_20261106_094100_122096/identified_frames.json) | [008_3d.json](../runs/workflows/videos/008_20261106_094100_122096/008_3d.json) | [008_3d.avi](../runs/workflows/videos/008_20261106_094100_122096/008_3d.avi) | `322` | `30.0` | `face_on` | `left` | `yolo26n-pose` | — |
| `pro_refs/008.mp4` | [runs/workflows/videos/008_20261110_111204_195895](../runs/workflows/videos/008_20261110_111204_195895/identified_frames.json) | [008_3d.json](../runs/workflows/videos/008_20261110_111204_195895/008_3d.json) | [008_3d.avi](../runs/workflows/videos/008_20261110_111204_195895/008_3d.avi) | `322` | `30.0` | `face_on` | `right` | `yolo26n-pose` | — |
| `pro_refs/008.mp4` | [runs/workflows/videos/008_20261110_114648_534888](../runs/workflows/videos/008_20261110_114648_534888/identified_frames.json) | [008_3d.json](../runs/workflows/videos/008_20261110_114648_534888/008_3d.json) | [008_3d.avi](../runs/workflows/videos/008_20261110_114648_534888/008_3d.avi) | `322` | `30.0` | `face_on` | `right` | `yolo26n-pose` | — |
| `pro_refs/009.mp4` | [runs/workflows/videos/009_20261109_172715_471620](../runs/workflows/videos/009_20261109_172715_471620/identified_frames.json) | [009_3d.json](../runs/workflows/videos/009_20261109_172715_471620/009_3d.json) | [009_3d.avi](../runs/workflows/videos/009_20261109_172715_471620/009_3d.avi) | `407` | `29.941` | `down_the_line` | `left` | `yolo26n-pose` | — |
| `pro_refs/010.mp4` | [runs/workflows/videos/010](../runs/workflows/videos/010/identified_frames.json) | [010_3d.json](../runs/workflows/videos/010/010_3d.json) | [010_3d.avi](../runs/workflows/videos/010/010_3d.avi) | `252` | `29.189` | `face_on` | `right` | `yolo26n-pose` | — |
| `pro_refs/010.mp4` | [runs/workflows/videos/010_20261106_104229_145157](../runs/workflows/videos/010_20261106_104229_145157/identified_frames.json) | [010_3d.json](../runs/workflows/videos/010_20261106_104229_145157/010_3d.json) | [010_3d.avi](../runs/workflows/videos/010_20261106_104229_145157/010_3d.avi) | `252` | `29.189` | `face_on` | `right` | `yolo26n-pose` | — |
| `pro_refs/010.mp4` | [runs/workflows/videos/010_20261106_140223_323114](../runs/workflows/videos/010_20261106_140223_323114/identified_frames.json) | [010_3d.json](../runs/workflows/videos/010_20261106_140223_323114/010_3d.json) | [010_3d.avi](../runs/workflows/videos/010_20261106_140223_323114/010_3d.avi) | `252` | `29.189` | `face_on` | `right` | `yolo26n-pose` | — |
| `pro_refs/010.mp4` | [runs/workflows/videos/010_20261110_124645_499963](../runs/workflows/videos/010_20261110_124645_499963/identified_frames.json) | [010_3d.json](../runs/workflows/videos/010_20261110_124645_499963/010_3d.json) | [010_3d.avi](../runs/workflows/videos/010_20261110_124645_499963/010_3d.avi) | `252` | `29.189` | `face_on` | `right` | `yolo26n-pose` | — |
| `pro_refs/w01.mp4` | [runs/workflows/videos/w01](../runs/workflows/videos/w01/identified_frames.json) | [w01_3d.json](../runs/workflows/videos/w01/w01_3d.json) | [w01_3d.avi](../runs/workflows/videos/w01/w01_3d.avi) | `58` | `28.525` | `down_the_line` | `right` | `yolo26n-pose` | — |
| `pro_refs/w01.mp4` | [runs/workflows/videos/w01_20261106_170309_020725](../runs/workflows/videos/w01_20261106_170309_020725/identified_frames.json) | [w01_3d.json](../runs/workflows/videos/w01_20261106_170309_020725/w01_3d.json) | [w01_3d.avi](../runs/workflows/videos/w01_20261106_170309_020725/w01_3d.avi) | `58` | `28.525` | `down_the_line` | `right` | `yolo26n-pose` | — |
| `pro_refs/w03.mp4` | [runs/workflows/videos/w03](../runs/workflows/videos/w03/identified_frames.json) | [w03_3d.json](../runs/workflows/videos/w03/w03_3d.json) | [w03_3d.avi](../runs/workflows/videos/w03/w03_3d.avi) | `52` | `27.368` | `face_on` | `right` | `yolo26n-pose` | — |
| `pro_refs/w03.mp4` | [runs/workflows/videos/w03_20261109_155257_745976](../runs/workflows/videos/w03_20261109_155257_745976/identified_frames.json) | [w03_3d.json](../runs/workflows/videos/w03_20261109_155257_745976/w03_3d.json) | [w03_3d.avi](../runs/workflows/videos/w03_20261109_155257_745976/w03_3d.avi) | `52` | `27.368` | `face_on` | `right` | `yolo26n-pose` | — |

### GolfPose joint

| 源路径 | 运行目录（链接至 identified_frames.json） | 原始 metadata | 输出视频 | frames | fps | view | handedness | pose_backend.pose_backend | from_run |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `pro_refs/005.mp4` | [runs/golfpose_workflow/videos/005](../runs/golfpose_workflow/videos/005/identified_frames.json) | [005_3d.json](../runs/golfpose_workflow/videos/005/005_3d.json) | [005_3d.avi](../runs/golfpose_workflow/videos/005/005_3d.avi) | `573` | `29.948` | `down_the_line` | `right` | `golfpose-golfer-vitpose-huge` | — |
| `pro_refs/005.mp4` | [runs/golfpose_workflow/videos/005_20261104_154021_433343](../runs/golfpose_workflow/videos/005_20261104_154021_433343/identified_frames.json) | [005_3d.json](../runs/golfpose_workflow/videos/005_20261104_154021_433343/005_3d.json) | [005_3d.avi](../runs/golfpose_workflow/videos/005_20261104_154021_433343/005_3d.avi) | `573` | `29.948` | `down_the_line` | `right` | `golfpose-golfer-vitpose-huge` | — |
| `pro_refs/010.mp4` | [runs/golfpose_workflow/videos/010_17plus2_20261104](../runs/golfpose_workflow/videos/010_17plus2_20261104/identified_frames.json) | [010_3d.json](../runs/golfpose_workflow/videos/010_17plus2_20261104/010_3d.json) | [010_3d.avi](../runs/golfpose_workflow/videos/010_17plus2_20261104/010_3d.avi) | `252` | `29.189` | `face_on` | `right` | `golfpose-golfer-vitpose-huge` | — |
| `pro_refs/010.mp4` | [runs/golfpose_workflow/videos/010_roi_20261104](../runs/golfpose_workflow/videos/010_roi_20261104/identified_frames.json) | [010_3d.json](../runs/golfpose_workflow/videos/010_roi_20261104/010_3d.json) | [010_3d.avi](../runs/golfpose_workflow/videos/010_roi_20261104/010_3d.avi) | `252` | `29.189` | `face_on` | `right` | `golfpose-golfer-vitpose-huge` | — |
| `pro_refs/w09.mp4` | [runs/golfpose_workflow/videos/w09_20261105_165247_165509](../runs/golfpose_workflow/videos/w09_20261105_165247_165509/identified_frames.json) | [w09_3d.json](../runs/golfpose_workflow/videos/w09_20261105_165247_165509/w09_3d.json) | [w09_3d.avi](../runs/golfpose_workflow/videos/w09_20261105_165247_165509/w09_3d.avi) | `46` | `28.163` | `down_the_line` | `right` | `golfpose-golfer-vitpose-huge` | — |
| `pro_refs/w09.mp4` | [runs/golfpose_workflow/videos/w09_autoroi_20261105](../runs/golfpose_workflow/videos/w09_autoroi_20261105/identified_frames.json) | [w09_3d.json](../runs/golfpose_workflow/videos/w09_autoroi_20261105/w09_3d.json) | [w09_3d.avi](../runs/golfpose_workflow/videos/w09_autoroi_20261105/w09_3d.avi) | `46` | `28.163` | `down_the_line` | `right` | `golfpose-golfer-vitpose-huge` | — |
| `pro_refs/w09.mp4` | [runs/golfpose_workflow/videos/w09_box_20261104](../runs/golfpose_workflow/videos/w09_box_20261104/identified_frames.json) | [w09_3d.json](../runs/golfpose_workflow/videos/w09_box_20261104/w09_3d.json) | [w09_3d.avi](../runs/golfpose_workflow/videos/w09_box_20261104/w09_3d.avi) | `46` | `28.163` | `down_the_line` | `right` | `golfpose-golfer-vitpose-huge` | — |
| `pro_refs/w09.mp4` | [runs/golfpose_workflow/videos/w09_club_20261104](../runs/golfpose_workflow/videos/w09_club_20261104/identified_frames.json) | [w09_3d.json](../runs/golfpose_workflow/videos/w09_club_20261104/w09_3d.json) | [w09_3d.avi](../runs/golfpose_workflow/videos/w09_club_20261104/w09_3d.avi) | `46` | `28.163` | `down_the_line` | `right` | `golfpose-golfer-vitpose-huge` | — |

### BlazePose GHUM

| 源路径 | 运行目录（链接至 identified_frames.json） | 原始 metadata | 输出视频 | frames | nominal_fps | view | handedness | detection.model |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `pro_refs/005.mp4` | [runs/blazepose_workflow/videos/005_20261110_104447](../runs/blazepose_workflow/videos/005_20261110_104447/identified_frames.json) | [005_pose.json](../runs/blazepose_workflow/videos/005_20261110_104447/005_pose.json) | [005_blazepose.mp4](../runs/blazepose_workflow/videos/005_20261110_104447/005_blazepose.mp4) | `573` | `29.948` | `face_on` | `right` | `pose_landmarker_heavy` |
| `pro_refs/005.mp4` | [runs/blazepose_workflow/videos/005_20261110_105239](../runs/blazepose_workflow/videos/005_20261110_105239/identified_frames.json) | [005_pose.json](../runs/blazepose_workflow/videos/005_20261110_105239/005_pose.json) | [005_blazepose.mp4](../runs/blazepose_workflow/videos/005_20261110_105239/005_blazepose.mp4) | `573` | `29.948` | `down_the_line` | `right` | `pose_landmarker_heavy` |
| `pro_refs/005.mp4` | [runs/blazepose_workflow/videos/005_20261110_110134](../runs/blazepose_workflow/videos/005_20261110_110134/identified_frames.json) | [005_pose.json](../runs/blazepose_workflow/videos/005_20261110_110134/005_pose.json) | [005_blazepose.mp4](../runs/blazepose_workflow/videos/005_20261110_110134/005_blazepose.mp4) | `573` | `29.948` | `down_the_line` | `right` | `pose_landmarker_heavy` |
| `pro_refs/005.mp4` | [runs/blazepose_workflow/videos/005_20261110_142902](../runs/blazepose_workflow/videos/005_20261110_142902/identified_frames.json) | [005_pose.json](../runs/blazepose_workflow/videos/005_20261110_142902/005_pose.json) | [005_blazepose.mp4](../runs/blazepose_workflow/videos/005_20261110_142902/005_blazepose.mp4) | `573` | `29.948` | `down_the_line` | `right` | `pose_landmarker_heavy` |
| `pro_refs/005.mp4` | [runs/blazepose_workflow/videos/005_20261110_160522](../runs/blazepose_workflow/videos/005_20261110_160522/identified_frames.json) | [005_pose.json](../runs/blazepose_workflow/videos/005_20261110_160522/005_pose.json) | [005_blazepose.mp4](../runs/blazepose_workflow/videos/005_20261110_160522/005_blazepose.mp4) | `573` | `29.948` | `down_the_line` | `right` | `pose_landmarker_heavy` |
| `pro_refs/006.mp4` | [runs/blazepose_workflow/videos/006_20261110_142352](../runs/blazepose_workflow/videos/006_20261110_142352/identified_frames.json) | [006_pose.json](../runs/blazepose_workflow/videos/006_20261110_142352/006_pose.json) | [006_blazepose.mp4](../runs/blazepose_workflow/videos/006_20261110_142352/006_blazepose.mp4) | `569` | `30.0` | `down_the_line` | `right` | `pose_landmarker_heavy` |
| `pro_refs/008.mp4` | [runs/blazepose_workflow/videos/008_20261110_110626](../runs/blazepose_workflow/videos/008_20261110_110626/identified_frames.json) | [008_pose.json](../runs/blazepose_workflow/videos/008_20261110_110626/008_pose.json) | [008_blazepose.mp4](../runs/blazepose_workflow/videos/008_20261110_110626/008_blazepose.mp4) | `322` | `30.0` | `face_on` | `right` | `pose_landmarker_heavy` |

### RTMW-X 2D + SwingTrace YOLO11m

| 源路径 | 运行目录（链接至 identified_frames.json） | 原始 metadata | 输出视频 | frames | fps | view | handedness | pose_backend.pose_backend | status | validation_status | impact_assessment.status | scoring_eligible |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `pro_refs/005.mp4` | [rtmw_workflow/outputs/20261111_163948_992230/005](../rtmw_workflow/outputs/20261111_163948_992230/005/identified_frames.json) | [005_3d.json](../rtmw_workflow/outputs/20261111_163948_992230/005/005_3d.json) | [005_3d.avi](../rtmw_workflow/outputs/20261111_163948_992230/005/005_3d.avi)<br>[rtmw_2d.mp4](../rtmw_workflow/outputs/20261111_163948_992230/005/rtmw_2d.mp4) | `573` | `29.948` | `down_the_line` | `right` | `rtmw-x-2d` | `success` | `passed` | — | — |
| `pro_refs/005.mp4` | [rtmw_workflow/outputs/20261112_103540_117830/005](../rtmw_workflow/outputs/20261112_103540_117830/005/identified_frames.json) | [005_3d.json](../rtmw_workflow/outputs/20261112_103540_117830/005/005_3d.json) | [005_3d.avi](../rtmw_workflow/outputs/20261112_103540_117830/005/005_3d.avi)<br>[rtmw_2d.mp4](../rtmw_workflow/outputs/20261112_103540_117830/005/rtmw_2d.mp4) | `573` | `29.948` | `down_the_line` | `right` | `rtmw-x-2d` | `success` | `passed` | — | — |
| `pro_refs/005.mp4` | [rtmw_workflow/outputs/20261112_170413_908542/005](../rtmw_workflow/outputs/20261112_170413_908542/005/identified_frames.json) | [005_3d.json](../rtmw_workflow/outputs/20261112_170413_908542/005/005_3d.json) | [005_3d.avi](../rtmw_workflow/outputs/20261112_170413_908542/005/005_3d.avi)<br>[rtmw_2d.mp4](../rtmw_workflow/outputs/20261112_170413_908542/005/rtmw_2d.mp4) | `573` | `29.948` | `down_the_line` | `right` | `rtmw-x-2d` | `success` | `passed` | — | — |
| `pro_refs/007.mp4` | [rtmw_workflow/outputs/20261113_150813_447446/007](../rtmw_workflow/outputs/20261113_150813_447446/007/identified_frames.json) | [007_3d.json](../rtmw_workflow/outputs/20261113_150813_447446/007/007_3d.json) | [007_3d.avi](../rtmw_workflow/outputs/20261113_150813_447446/007/007_3d.avi)<br>[rtmw_2d.mp4](../rtmw_workflow/outputs/20261113_150813_447446/007/rtmw_2d.mp4) | `518` | `30.0` | `down_the_line` | `right` | `rtmw-x-2d` | `success` | `passed` | `unconfirmed` | `false` |
| `pro_refs/008.mp4` | [rtmw_workflow/outputs/20261111_162017_138561/008](../rtmw_workflow/outputs/20261111_162017_138561/008/identified_frames.json) | [008_3d.json](../rtmw_workflow/outputs/20261111_162017_138561/008/008_3d.json) | [008_3d.avi](../rtmw_workflow/outputs/20261111_162017_138561/008/008_3d.avi)<br>[rtmw_2d.mp4](../rtmw_workflow/outputs/20261111_162017_138561/008/rtmw_2d.mp4) | `322` | `30.0` | `face_on` | `right` | `rtmw-x-2d` | `success` | `passed` | — | — |
| `pro_refs/008.mp4` | [rtmw_workflow/outputs/20261112_164846_282477/008](../rtmw_workflow/outputs/20261112_164846_282477/008/identified_frames.json) | [008_3d.json](../rtmw_workflow/outputs/20261112_164846_282477/008/008_3d.json) | [008_3d.avi](../rtmw_workflow/outputs/20261112_164846_282477/008/008_3d.avi)<br>[rtmw_2d.mp4](../rtmw_workflow/outputs/20261112_164846_282477/008/rtmw_2d.mp4) | `322` | `30.0` | `face_on` | `right` | `rtmw-x-2d` | `success` | `passed` | — | — |
| `pro_refs/010.mp4` | [rtmw_workflow/outputs/20261113_150320_085302/010](../rtmw_workflow/outputs/20261113_150320_085302/010/identified_frames.json) | [010_3d.json](../rtmw_workflow/outputs/20261113_150320_085302/010/010_3d.json) | [010_3d.avi](../rtmw_workflow/outputs/20261113_150320_085302/010/010_3d.avi)<br>[rtmw_2d.mp4](../rtmw_workflow/outputs/20261113_150320_085302/010/rtmw_2d.mp4) | `252` | `29.189` | `face_on` | `right` | `rtmw-x-2d` | `success` | `passed` | `bracketed_between_frames` | `false` |
| `pro_refs/w03.mp4` | [rtmw_workflow/outputs/20261113_144425_116500/w03](../rtmw_workflow/outputs/20261113_144425_116500/w03/identified_frames.json) | [w03_3d.json](../rtmw_workflow/outputs/20261113_144425_116500/w03/w03_3d.json) | [w03_3d.avi](../rtmw_workflow/outputs/20261113_144425_116500/w03/w03_3d.avi)<br>[rtmw_2d.mp4](../rtmw_workflow/outputs/20261113_144425_116500/w03/rtmw_2d.mp4) | `52` | `27.368` | `face_on` | `right` | `rtmw-x-2d` | `success` | `passed` | — | — |
| `pro_refs/w03.mp4` | [rtmw_workflow/outputs/20261113_145419_693452/w03](../rtmw_workflow/outputs/20261113_145419_693452/w03/identified_frames.json) | [w03_3d.json](../rtmw_workflow/outputs/20261113_145419_693452/w03/w03_3d.json) | [w03_3d.avi](../rtmw_workflow/outputs/20261113_145419_693452/w03/w03_3d.avi)<br>[rtmw_2d.mp4](../rtmw_workflow/outputs/20261113_145419_693452/w03/rtmw_2d.mp4) | `52` | `27.368` | `face_on` | `right` | `rtmw-x-2d` | `success` | `passed` | `bracketed_between_frames` | `false` |
| `pro_refs/w07.mp4` | [rtmw_workflow/outputs/20261112_171313_100180/w07](../rtmw_workflow/outputs/20261112_171313_100180/w07/identified_frames.json) | [w07_3d.json](../rtmw_workflow/outputs/20261112_171313_100180/w07/w07_3d.json) | [w07_3d.avi](../rtmw_workflow/outputs/20261112_171313_100180/w07/w07_3d.avi)<br>[rtmw_2d.mp4](../rtmw_workflow/outputs/20261112_171313_100180/w07/rtmw_2d.mp4) | `53` | `29.444` | `down_the_line` | `right` | `rtmw-x-2d` | `success` | `passed` | — | — |
| `pro_refs/w07.mp4` | [rtmw_workflow/outputs/20261113_143548_004755/w07](../rtmw_workflow/outputs/20261113_143548_004755/w07/identified_frames.json) | [w07_3d.json](../rtmw_workflow/outputs/20261113_143548_004755/w07/w07_3d.json) | [w07_3d.avi](../rtmw_workflow/outputs/20261113_143548_004755/w07/w07_3d.avi)<br>[rtmw_2d.mp4](../rtmw_workflow/outputs/20261113_143548_004755/w07/rtmw_2d.mp4) | `53` | `29.444` | `down_the_line` | `right` | `rtmw-x-2d` | `success` | `passed` | — | — |

## RTMW 失败记录

| video | run_status.json | status |
| --- | --- | --- |
| `pro_refs/w07.mp4` | [rtmw_workflow/outputs/20261112_170139_978359/w07](../rtmw_workflow/outputs/20261112_170139_978359/w07/run_status.json) | `failed` |
| `pro_refs/w07.mp4` | [rtmw_workflow/outputs/20261112_170947_686203/w07](../rtmw_workflow/outputs/20261112_170947_686203/w07/run_status.json) | `failed` |
| `pro_refs/009.mp4` | [rtmw_workflow/outputs/20261113_151410_625911/009](../rtmw_workflow/outputs/20261113_151410_625911/009/run_status.json) | `failed` |

## 待人工确认的字段

独立挥杆数、来源组数、已确认球手数、人工视角分布、完整和部分挥杆数、可评价事件、人体和球杆人工标注，以及仅能给出 P7 区间的样本数，按本次范围待人工确认后填写。
