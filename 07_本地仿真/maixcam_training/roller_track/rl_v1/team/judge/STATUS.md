# STATUS — judge 子任务（整圈独立验收）

> 第三轮返工见 `ACK3.md` / `REVIEW3.md`：实测唯一失败是真实赛道巡航 PTP=1.96 m/s，
> 根因是自交/环岛喉部的直线弦长塌缩 + 末帧短间隔。巡航/P10/波动改用沿路线投影
> 进度速度 `Δp/Δt`（阈值不变），`lap_data` 改等间隔采样并保留端点/反例断言。
> 仍**未执行**测试，由主控运行。

> 第二轮返工见 `ACK2.md` / `REVIEW2.md`：严格视觉声明 + 逐帧有效性；边界项
> （路面/走廊/跌倒/视觉）在起终点早退之前判定，避免漏报越界；二维 49.415546 m
> 采样与终点差分加固。仍**未执行**测试，由主控运行。

> 接单：已读 `team/judge/TASK.md`。工作区 `rl_v1`，本组只写 `team/judge/`。
> 约束遵守：未用 pwsh / shell / 进程 / 联网；仅用内建 read/glob/grep/write/edit；
> 未读其他组目录、未改上级文件、未改旧基线（`baseline_gates.json`、`replay_baseline.py`、
> `HANDOFF.md`、`course.json` 等一律只读）。

## 本轮目标

实现一个**独立**的整圈验收模块 `judge.py`：读取
`../../unity_track/unity_track0_lap.npz` + `unity_track0_lap.json` 作为真实路线与
28 检查点基准，对一条候选整圈轨迹做逐项判定并输出 JSON 报告；用伪轨迹单测覆盖
通过/失败两侧，不虚报实测结果（本会话不能执行 Python，测试由主控集成运行）。

## 交付物

| 文件 | 作用 | 状态 |
|---|---|---|
| `team/judge/STATUS.md` | 本文件，接单/进度/风险 | 完成 |
| `team/judge/judge.py` | 独立整圈验收：轨迹/元数据加载、路线投影、28 检查点、终点、路面、跌倒、逆行、防跳点切弯、有效计时、真实地面里程、均速>=2 m/s、1 s 巡航窗口/P10/波动、JSON 报告 | 完成（未执行） |
| `team/judge/test_judge.py` | 合成赛道 + 伪轨迹单测（正常通过、慢速、逆向、跳点、切弯越野、跌倒、缺帧、无视觉、运动学动力学、未到终点、P10/波动、CLI、真实赛道集成） | 完成（未执行） |
| `team/judge/README.md` | 输入契约（轨迹 npz/json 字段）、判定项与默认阈值、CLI、退出码、限制 | 完成 |

## 设计要点（与 TASK 对应）

1. **真实路线**：`route` 折线 + `checkpoint_indices`，弧长参数化；JSON 的
   `lap_length_m` 必须与重算弧长一致（2%），否则判定基准损坏。
2. **28 检查点顺序**：把每个采样位姿投影到路线得到弧长进度，检查 28 个检查点按序
   首次通过、逐点时间严格递增、且都在终点前；检查点横距超限即失败。
3. **过终点**：进度必须再次到达起跑线（一圈弧长），并对起终点做时间/位置插值，
   不允许“日志第一帧到最后帧”冒充整圈计时。
4. **全程路面掩码**：整圈每个采样（含起终点插值点附近）都必须落在 `road` 掩码内。
5. **跌倒**：`fallen` / `upright` / 四元数倾角（>60°）任一证据；没有任何跌倒证据
   按“数据缺失”拒绝。
6. **逆行**：逐帧路线进度回退累计与单帧回退双阈值。
7. **防跳点切弯**：单帧位移速度上限、单帧进度跳变上限、路线横向走廊上限、
   路面掩码、里程一致性、检查点不得跳过，共同拒绝瞬移与抄近路。
8. **有效计时**：时间戳严格递增、无超过阈值的帧间隔；起终点跨线插值。
9. **真实地面里程**：整圈三维（有 z）或二维（无 z）逐点折线长度，和基准路线长度
   比较（97%–115%），不是位移、不是轮速积分。
10. **速度**：`lap_length_m / lap_s >= 2.0`；稳定巡航另查 1 s 滑动窗口（均值与标准差）、
    巡航段 P10 速度、变异系数与峰峰值。
11. **诚实性拒绝**：必须显式声明视觉控制（否则失败）；必须声明刚体/物理动力学、
    低摩擦路面摩擦系数；拒绝 kinematic/teleport/scripted/oracle 等伪动力学；
    拒绝把仿真声明成真机（`hardware_approved=true` 等）。
12. **缺数据拒绝**：缺 `t/pos`、缺参考文件、缺路面掩码、缺检查点、缺跌倒证据、
    轨迹过短、时间/数值非有限等均失败。

## 进度

- [x] 读 TASK、真实赛道构建脚本 `build_track_lap.py`、`evaluate_track_camera.py`、
      `unity_track0_lap.json`、`unity_track0_source.json`，确认 npz 实际字段：
      `road/height/origin/step/route/checkpoint_indices`（只读）。
- [x] 写 STATUS.md（本文件）。
- [x] 写 `judge.py`、`test_judge.py`、`README.md`。
- [x] 第二轮返工（ACK2/REVIEW2）：严格视觉声明 + 逐帧有效性；路面/走廊/跌倒/视觉
      在起终点早退之前判定；二维水平弧长与终点差分加固；新增对应回归测试。
- [ ] 运行单测 / 用真实 npz 做集成验收：**本会话无 shell，未执行**，由主控负责。

## 关键口径说明

- `build_track_lap.py` 里 JSON 的 `lap_length_m` 是**水平**弧长（对 `xy` 求折线长，
  不含 z），所以 judge 也以水平弧长作为“整圈路线长度”，三维弧长另在报告
  `reference.lap_length_3d_m` 给出；两者在本赛道相差约 0.08 m（坡道 0.155 m 高）。
- `route` 起点就是检查点 0（`checkpoint_indices[0] == 0`），终点即再次回到该点；
  28 个检查点用 `checkpoint_indices` 的累计弧长偏移检查顺序。
- 验收器只读参考 npz/json 和候选轨迹；不写参考、不写旧基线。默认只在 `--out`
  指定时写报告，否则 JSON 打到 stdout。

## 集成入口（主控用）

```bash
cd "/mnt/d/资料/MicroDuck/07_本地仿真/maixcam_training/roller_track/rl_v1"
# 参考赛道默认 ../../unity_track/unity_track0_lap.npz + json
python team/judge/judge.py --run <候选整圈轨迹.npz> --out team/judge/judge_report.json
# 单测（合成赛道 + 真实 npz 集成；真实文件存在时自动启用）
cd team/judge && python -m unittest -v test_judge
```

轨迹/元数据字段契约见 `README.md`。若日志字段名不同，先按 README 规范转换，
不要放宽 `frame_gaps`/`anti_jump` 去掩盖缺帧或瞬移。

## 风险与说明

- 本组**没有实测数据**，报告里不会写任何实测速度；只交付可执行判定代码与伪轨迹单测。
- 验收模块假定轨迹采样率约 50 Hz（默认 0.12 s 最大帧间隔、0.50 m 最大单帧进度跳变）；
  若主控日志采样率不同，用 `--set key=value` 覆盖阈值并在报告中留痕。
- 判定默认阈值（走廊 0.40 m、检查点半径 0.60 m、巡航 P10 1.60 m/s 等）是保守的
  验收假设，不是从某次实测拟合出来的；README 逐条列出，便于主控按赛道实际宽度复核。
- 没有修改任何旧基线或旧报告。
