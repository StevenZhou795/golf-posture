# P5/P6 识别与评分补充

依据：[HackMotion P-system](https://hackmotion.com/golf-swing-positions/) 的 P5/P6 描述，以及用户提供的说明；背景参考：[击球时翻腕](https://hackmotion.com/flipping-wrists-at-impact/)。2026-11-13 接入。下列数值容差和公式是本项目可复核的工程启发式，**不是 HackMotion 发布的标准，也未经过教练评分校准**。

## 识别条件

| 项目 | 可计算规则 | 证据与限制 |
| --- | --- | --- |
| P5 区间 | 从 P4 上杆顶点到 P6 杆身水平边界，即 `[P4, P6]`；不把整个区间当作一张姿势 | 边界包含 P6 检查点；阶段内部的代表图严格在 P4、P6 之间 |
| P5 代表帧 | 在下杆窗口内、前导臂仰角正在下降时，按原有联合选帧代价选取最接近水平的帧 | 是十帧图的取样约定；不是 HackMotion 将整个 P5 阶段唯一定位到这一帧 |
| P6 候选 | `P4 < P5 < P6 < P7`，前导臂已降至肩高或以下；防止把顶点附近的水平杆身误当击球前水平 | 正确的动作阶段仍应被识别，即使动作质量低 |
| P6 杆身证据 | 有效观测掩码通过，未被跟踪拒绝；用该帧未平滑的 3D 球杆代理方向计算 `tilt = asin(abs(d_y)/norm(d))`；`tilt <= 15°` 才进入水平观测候选 | 15° 是项目容差。RTMW 的杆身/杆头框中心仍只是代理点，状态为 `observed_proxy_near_parallel`，不称为物理标定确认 |
| P6 缺测/角度不合格 | 保留前导臂进度估计，状态为 `estimated_checkpoint`、来源 `lead_arm_progress`；不因模型预测有限或选帧 margin 高就宣称看到了水平杆身 | 不把缺测帧的预测杆身参与平滑后传播至相邻观测；不跨缺测邻帧插值“水平时刻” |

动态规划置信度仍表示候选代价的区分程度，**不等于定义符合度，也不等于动作质量分**。P6 的状态必须与 confidence 一起读取。30 fps 视频可能跳过真实水平瞬间；不能通过放宽规则伪造该观测。

## 补充动作质量 criteria

统一输出到 `downswing_criteria.json`，并嵌入 `identified_frames.json.supplementary_downswing`；标准姿态比较器的 `score.json.supplementary_downswing` 也会携带此报告。它们独立于原有 14 角度等权总分。无证据的项目输出 `score=null`，不按零分处理。

| criterion | 测量与计分 | 不能推出的结论 |
| --- | --- | --- |
| `lower_body_sequence` | 在 P4→P6 连续观测上，髋线和肩线在水平面朝 P7 姿态的方向转过 5°、且连续两帧达到阈值，分别记为 `t_hip`、`t_chest`；双手相对胸部位移达 0.10 躯干长、持续两帧，记 `t_hands`。`late_ms=max(t_hip-t_chest,t_hip-t_hands)*1000/fps`，`score=100*clip(1-max(0,late_ms)/100,0,1)` | 仅是从 P4 开始的运动学先后代理；不能测得脚底压力、重心转移、力量或 P4 前已经开始的下肢启动。任何启动未被观测到则不评分 |
| `arms_connected` | 左右肘分别到髋中心—胸部线段的距离，以 P4→P6 的中位躯干长归一化。各侧取相对 P4 的最大增量，再取较大值 `g`；`score=100*clip((0.40-g)/(0.40-0.10),0,1)`，即增量 ≤0.10 得 100，≥0.40 得 0，中间线性 | 肘部远离躯干的代理，不能证明手臂贴身接触，也不把双手正常向前运动当成错误 |
| `club_on_plane` | 需要外部标定、与骨架同坐标系的参考平面法向 `n`；全区间有效杆身方向 `d` 的偏离角 `asin(abs(dot(d,n)))` 取第 90 百分位 `e`。`score=100*clip((30-e)/(30-10),0,1)` | 不能把杆身水平当“在平面内”；不能用本次杆路自身拟合平面再给自己打分。当前无标定平面时为 `null`。3D 框代理不等于精确杆身标记 |
| `p6_clubface` | 要求可读杆面几何、标定参考方向或可靠传感器；当前三个检测框没有杆面法向，固定 `score=null` | 不从杆头框长宽、框中心连线、手腕—杆身夹角推断开/闭杆面，不直接诊断翻腕；手腕伸屈也不是现有 17+2 骨架能测量的量 |

补充质量项目不参与选帧代价。否则程序会挑选“看起来做得好”的相邻帧，掩盖球手在真正 P5/P6 时的动作问题。`lower_body_sequence` 和 `arms_connected` 使用完整序列及原始观测掩码；只有十张静态参考图时，不补算动态启动顺序。

若髋与肩或手在同一帧达到启动阈值，记录 `temporal_resolution_limited` 并不评分；当前帧率不能证明谁先启动，不能据此打“下肢先启动”满分。

## 结果字段

- `checkpoint_selection.downswing_identification`：P5 区间、P6 原始 3D 代理倾角、容差和观测/估计状态。
- `downswing_criteria.json.identification`：实际 P5 代表帧、P6 来源与状态。
- `downswing_criteria.json.criteria`：每项的原始测量、`status`、`score` 及限制。模型置信度、选帧置信度和质量分保持独立含义。

历史输出不会自动改变。重新运行产生新的批次目录；旧结果的 P6 没有新增状态时标为 `not_verified`，不能事后自动升级为已观测。
