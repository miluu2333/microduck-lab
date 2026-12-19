# judge — 整圈独立验收模块

`judge.py` 是 MaixCAM Duck 被动轮滑「低摩擦 Unity 原赛道整圈均速 ≥ 2 m/s 并稳定巡航」
的**独立验收器**。它只读参考赛道和一条候选轨迹，不改任何旧基线、不跑仿真、不联网。
所有判定结果输出为 JSON，退出码 `0` = 通过，`1` = 验收失败，`2` = 输入缺失/损坏。

> 本目录代码由 judge 子任务编写；本会话无 shell，**单测尚未执行**，由主控集成运行。
> 报告里的数字来自被判定的轨迹本身，不会把“代码通过”当成“实车/仿真已达标”。

## 1. 文件

| 文件 | 说明 |
|---|---|
| `judge.py` | 验收主模块（仅依赖 numpy + 标准库） |
| `test_judge.py` | 合成赛道 + 伪轨迹单测；含真实 `unity_track0_lap.npz` 集成用例（文件存在时自动运行） |
| `STATUS.md` | 接单、进度、风险 |
| `README.md` | 本文件：输入契约、判定项、默认阈值、CLI |

## 2. 参考赛道（真实路线与 28 检查点）

默认读取（相对 `rl_v1` 工作目录）：

```
../../unity_track/unity_track0_lap.npz
../../unity_track/unity_track0_lap.json
```

即 `maixcam_training/unity_track/`。也可用 `--track-npz/--track-json` 显式指定。

`unity_track0_lap.npz`（由 `build_track_lap.py` 生成）实际字段：

| key | 形状 | 含义 |
|---|---|---|
| `route` | `(N, 3)` | 真实参考路线折线，闭合并按 28 检查点顺序排列，单位 m；`x,y,z`（Unity `(x,z,y)` 已映射为 MuJoCo `(x,y,z)`） |
| `checkpoint_indices` | `(28,)` | 28 个检查点在 `route` 中的下标，必须严格递增 |
| `road` | `(H, W)` bool | 全程可行驶路面掩码 |
| `origin` | `(2,)` | 栅格原点 `(x0, y0)`，米 |
| `step` | 标量 | 栅格步长，米/像素；`col=(x-x0)/step`，`row=(y-y0)/step` |
| `height` | `(H, W)` float | 可选高度场 |

`unity_track0_lap.json` 至少需要：

```json
{"checkpoints": 28, "lap_length_m": 49.415546358738936}
```

加载时校验：28 个检查点、下标严格递增、路线闭合且无重复点、参考路线全部在路面掩码内、
JSON 的 `lap_length_m` 与 `route` 重算的**水平**弧长一致（默认 2%）。任何一项不满足
直接判输入损坏。验收用的“整圈路线长度”就是这条水平弧长（与项目
`build_track_lap.py` 生成 `lap_length_m` 的口径一致）；三维弧长另在报告里给出。

## 3. 候选整圈轨迹契约

支持 `.npz` 或 `.json`。推荐 `.npz`（50 Hz，约 25 s = 1250 帧）。

### 3.1 轨迹字段

| 字段 | 必需 | 形状 / 单位 | 说明 |
|---|---|---|---|
| `t` | 是 | `(M,)` 秒 | 严格递增；缺帧由最大帧间隔检查 |
| `pos` | 是 | `(M, 2/3)` 米 | 世界系 `x,y[,z]`；也可用 `x`/`y`/`z` 分开给。若给 z，应为真实高度（坡道高度会被检查）；只有 2 列的轨迹不做高度检查 |
| `fallen` | 见下 | `(M,)` bool | 整圈是否跌倒；与 `upright`、`quat`、`roll/pitch` 至少给一种 |
| `upright` | 否 | `(M,)` bool | `False` 视为跌倒 |
| `quat` | 否 | `(M, 4)` | 默认 `w,x,y,z`；`meta.quat_order="xyzw"` 可改；倾角 >60° 视为跌倒 |
| `roll` / `pitch` | 否 | `(M,)` rad | 也可用 `roll_deg` / `pitch_deg`；|角度|>60° 视为跌倒 |
| `vision_ok` | 是 | `(M,)` bool | 逐帧相机是否有效；也可给 `vision_lost`（语义相反）。缺逐帧标志按数据缺失失败 |
| `meta` | 是* | JSON 字符串或对象 | 见 3.2；可用 `--meta extra.json` 外挂并深合并 |

\* 没有 `meta` 会因“无法证明视觉控制/真机刚体动力学”而失败，这是刻意的。

`.npz` 中 `meta` 存为 JSON 字符串最稳妥（例如 `np.savez(..., meta=json.dumps(meta))`）。
`.json` 轨迹可以是 `{"meta": {...}, "t": [...], "pos": [[...]], ...}`，也接受
`lap`/`run`/`trace`/`data` 包一层。

### 3.2 `meta` 必需声明

```json
{
  "vision": true,
  "vision_hz": 25,
  "control_source": "vision",
  "dynamics": "unity_rigidbody",
  "friction_coefficient": 0.30,
  "hardware_approved": false
}
```

- **视觉**：必须显式 `vision=true`，或 `control_source`/`control_input` 含 `vision`/`camera`；
  仅给 `vision_hz` 不算视觉声明。逐帧必须给 `vision_ok`（或 `vision_lost`）。
  `ground_truth` / `oracle` / `route` / 已知位姿等控制来源会被拒绝。
- **动力学**：`dynamics`（或 `physics`/`simulator`/`engine`/`collision_model`）必须体现
  刚体/接触/摩擦/Unity/MuJoCo 等真实物理；含 `kinematic`、`teleport`、`scripted`、
  `spline`、`replay`、`oracle`、`open_loop` 等伪动力学 token 会被拒绝。
- **低摩擦**：`friction_coefficient`（或 `ground_friction`/`mu` 等）必须在
  `[0.10, 0.50]`；缺失或不在此范围失败。
- **不得冒充真机**：`hardware_approved` / `real_machine` / `real_robot` /
  `deployed_hardware` 为真 → 失败。验收对象是 Unity 仿真，不是实车实测。
- 可选外部声明 `lap_s`、`avg_speed_mps`、`ground_mileage_m`：会与轨迹实测交叉核对，
  偏差超过 2% 判 `declared_metrics` 失败（防止“报告虚报”）。

## 4. 判定项（全部通过才算 `passed=true`）

| check | 规则 | 默认阈值 |
|---|---|---|
| `vision_declared` | 必须声明视觉/相机控制，且非真值控制 | — |
| `ground_truth_control` | 不得使用真值/路线位姿作为控制输入 | — |
| `dynamics_declared` | 必须是刚体/接触动力学声明 | — |
| `friction_declared` | 路面摩擦系数必须声明且在低摩擦带 | `[0.10, 0.50]` |
| `simulation_only` | 不得声明真机/上机 | `false` |
| `samples_present` | 采样数下限 | `>= 40` |
| `timestamps_valid` | 时间戳有限且严格递增 | — |
| `frame_gaps` | 整圈最大帧间隔 | `<= 0.12 s` |
| `start_crossing` | 轨迹必须从起跑线前/线上开始，或跨线可插值 | 起点在线后 `<= 0.05 m` |
| `finish_crossing` | 进度必须再次到达起跑线（一圈弧长），且终点位置在检查点半径内 | 距起终点 `<= 0.60 m` |
| `effective_timing` | 起终点跨线插值得到正的有效计时 | `> 0 s` |
| `checkpoint_count` | 28 个检查点全部按序通过 | `28/28` |
| `checkpoint_order` | 通过时间严格递增且都发生在终点前 | — |
| `checkpoint_proximity` | 过检查点时离检查点位置不能太远 | `<= 0.60 m` |
| `road_mask` | 整圈路径（采样点 + 帧间 2 cm 插值）都在 `road` 掩码内 | `0` 个越野路径点 |
| `lateral_corridor` | 每个采样到参考路线横距上限 | `<= 0.40 m` |
| `anti_jump` | 单帧地面速度上限 + 单帧路线进度跳变上限（防瞬移/跳点） | `<= 4.5 m/s`，`<= 0.50 m` |
| `reverse_motion` | 累计回退与单帧回退上限（防逆行） | `<= 0.15 m`，`<= 0.10 m` |
| `height_consistency` | 有 z 时，扣除常数安装高度后的高程偏差（坡道高度 0.155 m，平轨迹会被抓出） | `<= 0.10 m` |
| `fall_evidence` | 必须提供跌倒证据（`fallen`/`upright`/`quat`/`roll-pitch`） | — |
| `falls` | 整圈跌倒采样数（`fallen` / `upright=false` / 四元数倾角>60° / roll,pitch>60°） | `0` |
| `vision_frames` | 逐帧视觉有效率与最长连续丢线 | `>= 0.90`，`<= 2` 帧 |
| `ground_mileage` | 真实地面里程（逐点水平折线长度，坡道高度另由 `height_consistency` 检查）与路线长度之比 | `[0.97, 1.15]` |
| `lap_average_speed` | `lap_length_m / lap_s`（起跑加速计入） | `>= 2.0 m/s` |
| `cruise_window` | 1 s 滑动窗口均值与标准差（巡航段，起跑后 2 s 起算） | `mean >= 2.0`，`std <= 0.15 m/s` |
| `p10_speed` | 巡航段逐帧地面速度 P10 | `>= 1.60 m/s` |
| `speed_fluctuation` | 巡航段变异系数与峰峰差 | `CV <= 0.20`，`PTP <= 0.80 m/s` |
| `declared_metrics` | 轨迹外声明的时间/均速/里程与实测一致 | 相对误差 `<= 2%` |

说明（重要，不虚报）：

- **有效计时**不是“日志首帧到末帧”，而是起跑线/终点线跨线点的线性插值；
  起点在线后超过 5 cm 直接失败，因为无法证明那段计时。
- **路线进度**把每个位姿投影到真实路线，并做连续性约束，避免环岛处跳到另一条匝道。
- **真实地面里程**是整圈轨迹逐点水平折线长度（不取 z 抖动；坡道高度由高度一致性单独检查），
  不是位移、不是轮速积分；下限 97% 防抄近路，上限 115% 防绕路/刷里程。
- **巡航/P10/波动用的速度**是沿真实路线投影进度的地面速度 `Δp/Δt`，不是相邻位姿的
  直线弦长。真实赛道有自交/环岛喉部，两个分支在 2D 上靠近时直线弦长会瞬时塌缩，
  产生“某一帧几乎静止”的假波动（本轮实测 ptp≈1.96 m/s 的根因）；阈值
  `CV<=0.20`、`PTP<=0.80`、`P10>=1.60` 不变。
- 起终点/计时失败时不会立刻丢报告：`road_mask`、`lateral_corridor`、高度、
  跌倒和逐帧视觉会先在可用轨迹段上判定并写入 `failed_checks`，避免“没到终点”
  把越野或跌倒掩盖掉；但整圈均速/巡航结论仍需完整有效的一圈。
- 平均速度分母包含起跑加速（与 README 中“起步包含在统计内”一致）；
  稳定巡航指标则从起跑后 2 s 起算，专门衡量巡航段。
- 所有阈值都可用 CLI 覆盖并写进报告，便于主控按赛道实际宽度复核。

## 5. 用法

在 `rl_v1` 目录：

```bash
# 默认参考赛道（../../unity_track/...），报告写 JSON
python team/judge/judge.py --run path/to/lap.npz --out team/judge/judge_report.json

# 位置参数写法等价
python team/judge/judge.py path/to/lap.npz --out team/judge/judge_report.json

# 显式参考路径 + 外挂 meta
python team/judge/judge.py \
  --run logs/lap_candidate.npz \
  --track-npz ../../unity_track/unity_track0_lap.npz \
  --track-json ../../unity_track/unity_track0_lap.json \
  --meta team/judge/lap_meta.json \
  --out team/judge/judge_report.json

# 覆盖阈值（可重复；键名即 Thresholds 字段）
python team/judge/judge.py --run lap.npz \
  --set target_speed_mps=2.0 --set corridor_m=0.45
```

- 不加 `--out` 时只把 JSON 打到 stdout。
- Python 退出码：`0` 通过，`1` 验收失败，`2` 输入/配置错误。
- 报告顶层：`schema`、`passed`、`verdict`、`reasons`、`failed_checks`、`metrics`、
  `checks`、`reference`、`inputs`、`thresholds`；每个 check 含 `ok/detail/value/limit`。
- 模块自身不写参考文件、不写旧基线；`--out` 指向哪里由调用方决定。

## 6. 单测

```bash
cd team/judge
python -m unittest -v test_judge
# 或
python test_judge.py
```

`test_judge.py` 不依赖仿真器：

1. 合成椭圆赛道（真实路面栅格 + 28 检查点 + `lap_length_m`）；
2. 沿参考路线按恒定弧速生成“完美整圈”，验证**通过**且 28/28 检查点、里程/均速正确；
   另有“自交/折返处直线弦长塌缩、但沿路线速度恒定”的估计器反例，
   确保巡航波动使用 `Δp/Δt` 而不是会被几何混叠的直线弦长；
3. 逐项构造失败轨迹：慢速、巡航忽快忽慢（P10/波动）、逆向、瞬移跳点、抄近路越野、
   整体越野、缺终点、起点越线、缺帧、采样过少、跌倒、缺跌倒证据、四元数跌倒、
   视觉连续丢帧、无视觉声明、只有 hz 不算视觉、缺逐帧视觉、真值控制、运动学伪动力学、
   缺摩擦、声明真机、外部指标虚报；
   另含“越野 + 无终点仍必须报 `road_mask`”的早退回归；
4. 参考赛道自检：检查点数量/顺序错误必须抛 `JudgeInputError`；
5. CLI：JSON 落盘、退出码 0/1/2、`--set` 覆盖；
6. 真实 `unity_track0_lap.npz/json` 集成：加载 28 检查点，并让 2.05 m/s 的完美
   整圈通过（文件存在时自动启用，缺失则 skip）。

单测覆盖的是**判定逻辑**，不是训练结果；通过单测 ≠ 策略达标。

## 7. 边界与未做项

- 本模块不做仿真、不生成轨迹、不训练；候选轨迹由主控/其他组产出。
- 默认阈值是保守的验收假设（例如走廊 0.40 m、P10 1.60 m/s），不是从某次实测拟合；
  若赛道更窄或采样率不同，请用 `--set` 明确覆盖并在报告中留痕。
- 默认面向约 50 Hz 日志；更低采样率会因 `frame_gaps` / `anti_jump` 失败，这是有意的
  “缺帧拒绝”，不应通过放宽阈值来掩盖。
- 视觉只验证“声明的控制来源 + 逐帧有效标志”；无法从轨迹本身证明相机图像内容，
  因此要求诚实声明，并对真值/路线控制、伪动力学、真机冒充做显式拒绝。
- 未修改 `baseline_gates.json`、`replay_baseline.py`、`HANDOFF.md`、`course.json`
  等任何旧文件；未运行、未实测。
