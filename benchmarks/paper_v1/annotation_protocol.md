# P1–P10 与 P7 触球证据（T6）人工盲标操作手册（`paper_v1`）

版本：v1.0（2026-12-07）  
上位规范：[FRAME_RECOGNITION.md](../../FRAME_RECOGNITION.md) · [paper planning.md](../../results/paper%20planning.md) · [paper figures and tables guide.md](../../results/paper%20figures%20and%20tables%20guide.md)

本手册用于冻结 **P0-3 全分辨率 P1–P10 与 T6（P7 证据确认与评分资格）** 的人工真值。所有标注均须在**完全盲标**状态下进行，冻结前禁止对照模型输出调标。

---

## 1. 盲标纪律与双人仲裁流程

1. **严格盲标**：标注员只看原始视频或 `inspect_video.py` 导出的**纯原片编号抽帧图**（仅带 0-based `frame_index` 与 `timestamp_ms`），**严禁查看**任何工作流的骨架叠图、球杆框、`identified_frames.json`、历史开发日志或 `development_seed_labels.json`。
2. **零基帧号**：全部帧号统一从 **0** 开始（与 OpenCV 解码帧序号及 `timestamps/<clip_id>.csv` 一致）；若使用其他 1-based 播放器，导出时必须减 1 换算。
3. **双人独立标注**：
   - **Annotator A** 独立填写 `annotations/annotator_A_events.csv` 与 `annotations/annotator_A_p7.csv`；
   - **Annotator B** 独立填写 `annotations/annotator_B_events.csv` 与 `annotations/annotator_B_p7.csv`；
   - **禁止**在完成独立提交前互相核对或修改。
4. **一致性计算与仲裁冻结**：
   - 运行 `adjudicate.py` 自动计算逐事件及总体 **Cohen's $\kappa$**、状态一致率、±0/±1/±2 帧一致率（**同时检查 P7 区间边界一致性**，任一状态、区间存在性或端点不一致均进入 `disagreements.csv` 且不静默合并冻结）。
   - 两人对所有分歧条目共同复核原片并形成最终仲裁文件，再由 `adjudicate.py` 自动关联 `timestamps/<clip_id>.csv` 生成冻结的 `events_gt.csv` 与 `p7_gt.csv`。

---

## 2. 视频级自然属性与划分复核规范（`manifest.csv`）

在标注 P1–P10 前，先核对 `manifest.csv` 中每段视频的客观自然属性（**必须基于原片，严禁根据模型成败改写难度或删除视频**）：

| 字段 | 允许值 | 判定标准 |
|---|---|---|
| `source_group` | 字符串（如 `yt_pro_01`、`user_A_session1`） | 同一原始视频、同一场次连续剪辑、转码/缩放版本必须共用同一 `source_group`，防止集群抽样或划分泄露。 |
| `golfer_id` / `session_id` | 字符串或 `unknown` | 已知球手/场次如实填写；不知道时填 `unknown`，**不可按文件名猜测独立球手**。 |
| `complete_swing` | `true` / `false` | 完整包含起杆（P1）至收杆（P10）记 `true`；缺少上杆/收杆、仅半程截断或无法构成单次挥杆记 `false`。 |
| `view` | `face_on` / `down_the_line` / `oblique` / `unknown` | 正面（双肩与靶线基本平行）为 `face_on`；正后方（沿击球方向）为 `down_the_line`；明显斜角为 `oblique`。 |
| `handedness` | `right` / `left` / `unknown` | 站在球左侧、向画面右（FO）或背向相机右侧挥杆为右手球手 `right`；反之 `left`。 |
| `people` | `single` / `background_people` / `overlap` | 画面仅有球手为 `single`；有旁观者但未遮挡球手为 `background_people`；他人与球手身体/球杆发生重叠为 `overlap`。 |
| `occlusion` | `none` / `partial_body` / `club_occluded` / `out_of_frame` | 关键身体部位或球杆在挥杆关键段被遮挡或出画时如实标记。 |
| `blur` | `low` / `moderate` / `severe_club_blur` | P5–P8 高速段杆头严重拖影不可辨记 `severe_club_blur`。 |
| `impact_observability` | `captured_candidate` / `between_frames` / `unobservable` / `absent` | 与 `p7_gt.csv` 保持一致（见第 5 节）。 |
| `development_exposure` | `dev_reviewed` / `unreviewed` | `005, 007, 008, 009, 010, w01, w03, w07, w09` 曾用于开发调参，固定标为 `dev_reviewed`。 |
| `split` | `development_retrospective` / `independent_test` | 现有 23 个本地唯一视频为 `development_retrospective`；**后续新采集未调参视频**通过 `--extra-dir` 导入为 `independent_test`。 |

---

## 3. P1–P10 精确操作定义与歧义仲裁规则

参照 [FRAME_RECOGNITION.md](../../FRAME_RECOGNITION.md)（HackMotion 体系），**若某事件跨越相邻 2 帧难以二选一（如 30 fps 下的 P5/P6/P8），允许填写合理紧致区间 `[frame_lo, frame_hi]`（建议宽度 ≤ 2–3 帧）**；确定单帧时 `frame_lo == frame_hi`。

| 阶段 | 名称 | 核心视觉判据 | 常见歧义与硬性仲裁规则 |
|---|---|---|---|
| **P1** | 准备站位（Address / Takeaway Boundary） | **杆头静止在球后的最后时刻**（紧贴起杆开始前一帧） | 1. 若球手有预备摆动（waggle），取**最终正式起杆前**最后一次静止帧，不取早先 waggle。<br>2. **与 GolfDB §3 定义的关系**：[GolfDB §3](https://arxiv.org/html/1903.06528#S3) 将 Address 定义为正式上杆动作开始可见前一帧，与本项目“起杆前最后静止帧”定义相近（GolfDB 实测 `+14 f` 偏移成因待抽样盲审原片核验，严禁随意把标尺放宽至任意站姿中早期）。 |
| **P2** | 起杆（Takeaway） | 上杆过程中**杆身与地面平行** | 若连续两帧一帧略低、一帧略高，可标 `[lo, hi]` 2 帧区间；杆头严重模糊时看握把与可见杆身延伸线。 |
| **P3** | 上杆半程（Mid-backswing） | 上杆过程中**前导臂与地面平行** | 右手球手看**左臂**（肩-腕连线水平），左手球手看右臂；DTL 视角注意身体遮挡前臂时结合腕-肩相对高度判断。 |
| **P4** | 上杆顶点（Top） | **球杆停止向后转动并开始向下杆回转**的瞬间 | **优先看杆身回转停顿帧，而非仅看双手最高点**（双手往往早于杆头到达顶点，或顶点后手先下沉而杆头仍短暂后摆）。 |
| **P5** | 下杆初段（Mid-downswing） | 下杆过程中**前导臂下落经过地面水平**的代表帧 | **严格区分单帧事件 P5 与早期下杆区间 P4→P6**：本字段只标前导臂经过水平（~0°）的瞬间，不填整个下杆段。 |
| **P6** | 击球前（Pre-impact / Delivery） | 下杆过程中**杆身与地面平行**（杆头接近球位高度） | 30 fps 下常在 1–2 帧间快速扫过，允许标 2 帧区间 `[lo, hi]`；若两帧间杆身从 >30° 直接跨过水平至接近地面，标 `between_frames` `[before, after]`。 |
| **P7** | 击球瞬间（Impact） | **杆头触球 / 球离开原位瞬间** | 1. 若某一帧拍到杆头贴球或刚触球瞬间，标 `visible` 单帧。<br>2. 若前一帧球仍在原位、下一帧球已离位且杆头已过，**必须标 `between_frames`** `[last_at_ball, first_departed]`，**严禁**凭插值伪造不存在的触球姿态帧。 |
| **P8** | 释放（Release） | **第一优先级：双臂伸直；第二优先级：杆身与地面平行** | **不可替换为 GolfDB 杆身水平定义**：必须先满足双臂处于送杆伸直状态，再取其中杆身接近平行地面之帧。 |
| **P9** | 收杆半程（Mid-follow-through） | **P3 的反面：前导臂在前导侧首次向上穿过水平** | 只取击球后**第一次**向上穿过水平，**不取**收杆后放杆下落时再次经过水平的帧。 |
| **P10** | 结束（Finish） | **双手举高、停在前导侧耳旁/最高稳定收杆位** | 若视频末尾球手已开始放杆走动，取放杆前**稳定收杆姿态**的最后一帧或代表帧；若视频在到达稳定收杆前截断，标 `absent`。 |

---

## 4. 事件状态枚举与区间误差口径

1. **四类 `status` 枚举**（不允许发明其他值）：
   - `visible`：原片存在明确可视帧（可为单帧或紧致区间 `[frame_lo, frame_hi]`）。
   - `between_frames`：事件确定发生在两连续帧之间（例如 P6/P7 30 fps 跨帧），填写跨越两帧 `[frame_lo, frame_hi]`（`frame_hi = frame_lo + 1`）。
   - `absent`：因视频截断、未做完整挥杆等原因，该事件在输入视频中**客观不存在**（不进入 PCE 分母，仅在拒绝/部分输入分析中使用）。
   - `unobservable`：事件虽在时间上可能发生，但因出画、他人完全遮挡或严重模糊，**人眼无法给出可靠帧区间**（`frame_lo/frame_hi` 留空，不进入 PCE 分母）。
2. **未标注 ≠ `absent`**：尚未看完的视频保持空行或跳过，绝不可填 `absent`。
3. **单调递增检查**：同一挥杆内，所有 `visible` / `between_frames` 事件的中点必须严格递增（`P1 < P2 < ... < P10`）。
4. **区间误差公式**：预测整数帧 `f` 相对人工区间 `[frame_lo, frame_hi]` 的帧误差定义为  
   $$\text{err} = \max(\text{frame\_lo} - f,\; 0,\; f - \text{frame\_hi})$$

---

## 5. T6 专项：P7 触球证据与评分资格独立人工真值（`p7_gt.csv`）

T6 旨在检验工作流**是否会把“未拍到真实触球的近似帧”误报为“可评分的真实触球姿态”**。人工真值独立于任何算法 `scoring_eligible` 字段：

| `gt_p7_status` | 人工判定标准 | `bracket_lo / bracket_hi` 填写要求 | 是否支持触球姿态评分（`gt_supported`） |
|---|---|---|---|
| `captured_candidate` | 原片**某一单帧确实捕获了**杆头与球近距离接触的可见候选画面（仍非高速摄影物理碰撞真值） | 可填该单帧 `[f, f]` 或留空 | **是（`true`）** |
| `between_frames` | 原片仅拍到接触前最后停留帧与接触后离位帧，两帧之间杆头已扫过球位，**未拍到实际接触瞬间** | **必填** `[t_before, t_after]`（通常相差 1–2 帧） | **否（`false`）**（仅可评价时间定位区间，不可评分触球姿态） |
| `unobservable` | 球不可见、被遮挡、出画或严重模糊，人眼无法确认触球或区间 | 留空 | **否（`false`）**（模型应拒绝确认） |
| `absent` | 截断片段未包含击球段（例如 `S6_Swing_01`） | 留空 | **否（`false`）**（模型应拒绝确认） |

### T6 正式汇总指标口径（由 `evaluate_p1_p10_t6.py` 自动计算）
- **BlazePose 处理**：无 `impact_assessment` / `impact_contact` 机制，全部 T6 确认/资格指标固定输出 **`NA (unsupported)`**，绝不记作“错误确认率 0%”。
- **Supported candidates / Confirmed outputs（`confirmation_precision`）**：模型输出 `scoring_eligible == true` 且 `status == "observed_contact_candidate"` 中，人工真值确为 `captured_candidate` 的数量与比例（另报告在 `captured_candidate` 真值上的确认召回率 `confirmation_recall_on_captured`）。
- **Unsupported confirmations / Confirmed outputs**：模型确认但人工真值为 `between_frames` / `unobservable` / `absent` 的误确认率（若 `confirmed == 0`，输出 **`NA`**）。
- **Confirmation coverage**：分子分母统一限定在可评价真值集合 `evaluable_gt`（`captured_candidate` + `between_frames`）内，即 `confirmed_within_evaluable_gt / n_evaluable_gt`，严格界定在 `[0, 1]`。
- **Correct rejection on unobservable/absent**：在 `unobservable` + `absent` 样本上，**仅统计程序成功完成、产物完整且显式输出不确认/拒绝（`decision_outcome == "explicit_rejection"`）的比例**；运行失败（`runtime_failure`）与产物缺失（`missing_artifact`）单列统计，绝不计入“正确拒绝”（分母为 0 时输出 **`NA`**）。
- **Interval coverage & Median width (ms)**：在 `between_frames` 样本上，模型 `impact_assessment.contact_between` 完整包含人工 `[bracket_lo, bracket_hi]` 的比例及预测区间中位宽度（ms）。
- **Qualified assessment rate**：完整挥杆且 P1–P10 全可评价集合上，**同时满足**“10 事件严格递增且均在 ±2 帧内”与“P7 评分资格与人工支持状态一致”的比例。

---

## 6. 实操命令清单

```powershell
# 1. 去重本地 23 个唯一视频、提取统一 PTS 时间轴、生成 manifest 与空白盲标模板
.\.venv\Scripts\python.exe -m benchmarks.paper_v1.prepare_local

# （可选）后续导入新采集的独立测试视频（自动去重并标为 split=independent_test，不覆盖已填标注）
.\.venv\Scripts\python.exe -m benchmarks.paper_v1.prepare_local --extra-dir F:\Golf_Posture\new_test_videos --extra-split independent_test --preserve-manifest

# 2. 生成纯原片带 0-based 帧号/时间抽帧表用于盲标（输出至 E:\ 节省 F:\ 空间）
.\.venv\Scripts\python.exe -m benchmarks.paper_v1.inspect_video --all
# 对某视频 P6-P8 高速段做逐帧放大抽帧（例如 005 的第 200-260 帧）
.\.venv\Scripts\python.exe -m benchmarks.paper_v1.inspect_video --clip 005 --range 200 260 --step 1

# 3. 计算双人标注一致性 (IAA) 并导出分歧表；仲裁后生成冻结 events_gt.csv 与 p7_gt.csv
.\.venv\Scripts\python.exe -m benchmarks.paper_v1.adjudicate

# 4. 在 RTX 4080 CUDA FP32 上串行运行四条工作流（输出至 E:\Golf_Posture_runs\paper_v1_cuda_v1）
.\.venv\Scripts\python.exe -m benchmarks.external_eval.run `
  --manifest benchmarks/paper_v1/manifest.csv `
  --out E:\Golf_Posture_runs\paper_v1_cuda_v1 `
  --rtmw-device cuda --torch-device cuda --config-id paper_v1_cuda_fp32 --execute

# 5. 运行 P1-P10 全 10 事件 + T6 证据门控统一评测
.\.venv\Scripts\python.exe -m benchmarks.paper_v1.evaluate_p1_p10_t6 `
  --manifest benchmarks/paper_v1/manifest.csv `
  --events-gt benchmarks/paper_v1/events_gt.csv `
  --p7-gt benchmarks/paper_v1/p7_gt.csv `
  --runs E:\Golf_Posture_runs\paper_v1_cuda_v1\runs.csv `
  --out runs/paper_v1_cuda_v1_tables
```
