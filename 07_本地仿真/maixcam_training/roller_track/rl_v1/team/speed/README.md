# speed — 高速推进课程模块（团队 speed 子任务）

MaixCAM Duck 被动轮滑，在低摩擦 Unity 原赛道把整圈均速推到 **2 m/s 并稳定巡航** 的
推进课程模块。**独立模块、纯 torch、无仿真依赖**，由主控决定如何并入
`roller_env.py`。所有内容均在 `team/speed/` 内，未改动主目录任何文件。

> **未实测声明**：本模块没有任何一次仿真/实机运行。下文的数值（编码表、限速、时间线）
> 是**解析计算**结果，不是实测；`DragModel` 的四个参数是显式**占位假设**。
> 占位映射只能经 `placeholder_speed()` 显式取得，`evaluate/decode_speed/
> encode_levels` 不再有隐式默认值，`encode_levels` 默认拒绝给占位映射出"合格"报告，
> `SpeedCourse.from_model` 默认拒绝用占位映射建课程——"0.6 → 2.60 m/s"不可能被当成实测。

> **第二轮返工**：修复了 `analytic()` 建表缺少 `drive=0` 起点导致的
> `ValueError: the table must start at drive 0`（主控 18 个失败）。现在表里显式含有
> `(0, 0)` 与死区节点 `(deadband, 0)`，死区之后速度严格递增。详见 `REVIEW2.md`。

## 文件

| 文件 | 作用 |
|---|---|
| `speed.py` | 课程、编码、限速、奖励项、阶段/推进判据（唯一交付模块） |
| `test_speed.py` | 纯 torch 单测（13 个测试类，84 个用例，不需要 mjlab / GPU / 文件） |
| `ACK2.md` / `REVIEW2.md` | 第二轮返工的接单与交付（实际改动、复现方式、剩余风险） |
| `STATUS.md` | 接单与进度 |
| `README.md` | 本文件 |

运行单测（需要主控或本机有 torch）：

```bash
cd team/speed && python test_speed.py        # 或 python -m unittest -v
```

## 1. 硬约束（模块自己保证，并有单测锁住）

- **观测仍是 61 维**：`OBS_DIM=61`，模块只写 `obs[..., 48:51]`，不新增通道，
  其余 58 维归原任务配置。`check_obs()` 对任何非 61 宽输入直接报错。
- **命令槽语义不变**：`[drive, 0, clip(wrap(目标角−实际角), ±0.5)]`，
  左正右负、弧度。`cmd3()` 保证第 2 槽恒为 0，第 3 槽截断到 ±0.5。
- **不发负推进**：负推进是倒滑不是刹车，`evaluate()` 的 `drive` 恒在
  `[0, 0.6]`，有全档位 × 直线/左右弧的单测覆盖。
- **不用 0.6 推进量当物理速度**：`obs[48]=0.6` 是推力满量程，默认假设模型下
  对应 ≈ **2.60 m/s**。`DriveSpeed.speed(0.6) > 2.2` 是单测断言。

## 2. 与实际观测一致、唯一的物理速度目标编码

`SPEED_TARGETS_MPS` 是**参考梯子**（9 级，0.15 → 2.20 m/s）；真机档位不写死，
由 `SpeedCourse.from_model` 按实测映射推导（见 2.5）。参考梯子的编码如下：

| 目标 m/s | 0.15 | 0.25 | 0.40 | 0.60 | 0.85 | 1.15 | 1.50 | 1.85 | 2.20 |
|---|---|---|---|---|---|---|---|---|---|
| 推进码 | .049 | .066 | .091 | .127 | .175 | .236 | .314 | .397 | .488 |

编码规则：`drive = model.drive(target)`，解码规则：`target = model.speed(drive)`，
**编码与解码共用同一张 `DriveSpeed` 表**（而不是各自一套假设），所以策略看到的
`obs[48]` 反解出来就是课程要求的那个物理目标。

`encode_levels()` 每次都会重新验证三件事，并把结果写成 `EncodedLevels` 报告：

1. 目标在推进量夹紧范围内可达（`reachable`）；
2. `speed(drive(target))` 与目标之差 ≤ `ROUNDTRIP_TOL=1e-3 m/s`；
3. 相邻目标的推进码间隔 ≥ `MIN_DRIVE_GAP=0.01`（默认表最小间隔 ≈ 0.0164），
   即两个目标在观测量上确实可分，不是"看起来有 9 级、实际只有 6 级"。

任一条不满足 → `unique=False` 并把不可达/过近的档位报出来，**不会偷偷合并档位**。
单测里用一张弱推力表（`v(0.6)≈0.74 m/s`）验证模块会如实报告 `unique=False`。

`DriveSpeed` 有两种来源，另有一张**必须显式点名**的占位表：

```python
MAP = DriveSpeed.measured([                     # 实测对，verified=True
    (0.0, 0.0), (0.10, 0.0), (0.35, 1.05), (0.60, 2.05),
], source="calibrate_drive.py run <date>")

placeholder_speed()                             # 解析假设，verified=False，只能显式调用
```

实测表要求：推进量严格递增、速度非递减、`speed(0)=0`、推进量不超过 0.6；
前导的零速节点就是**死区**（滚动阻力吃掉的那段推量），死区之后必须严格递增，
冲突/越界直接抛 `ValueError`。正向表恒含 `(0, 0)` 与 `(deadband, 0)`：

```python
model.levels[0], model.speeds[0]      # (0.0, 0.0)   —— obs[48]==0 有定义
model.deadband_drive                  # 最后一个零速节点，默认假设下 ≈ 0.0256
model.drive(torch.zeros(1))           # 0.0           —— 零目标不会发出死区推力
```

**没有隐式默认映射**：`evaluate(plan, state, model=...)`、`decode_speed(cmd, model)`、
`encode_levels(model, ...)` 必须显式传表，否则直接报错；`encode_levels` 对
`verified=False` 的表默认抛 `UnmeasuredSpeedMap`，需要形状检查时显式
`allow_placeholder=True`，而 `report.certified` 恒为 `False`：
占位报告永远不是"合格证"。

## 2.5 对齐真实数据的课程接口

硬编码的 9 档只作参考。真机标定后，档位要按**实测映射**推导：

```python
map = DriveSpeed.measured(points, source="ledger run 7")
course = SpeedCourse.from_model(map)            # 默认拒绝占位映射
course.describe()                               # targets / drives / verified / stages
plan = course.make_plan(n, "walk", device)      # 用推导出的档位出计划
```

推导规则（`from_model`）：

1. 上限 `min(实测最高速, TOP_TARGET_MPS=2.20)`，下限 `MIN_CRUISE_MPS=0.15`；
2. 在上下限之间取对数等距候选，**只保留**可达、往返误差 ≤1e-3 m/s、
   且与上一档推进码间隔 ≥ `MIN_DRIVE_GAP` 的档位 —— 实测能分出几档就是几档；
3. 不足 2 档直接报错要求重新标定（不猜、不合并）；
4. 阶段表由 `course_stages(level_count)` 生成，形状与参考课程一致：
   6 个速度阶段（前沿上移且保留上一前沿）+ `curve/stop/unity`。

占位映射只有在 `allow_placeholder=True` 时才允许建课程，且
`course.describe()["verified"]` 为 `False`、`course.report().certified` 为 `False`。

## 3. 奖励：推进要被验证，刷分要被扣

`terms()` 返回 12 项，均落在 `[0, 1]`，权重 `WEIGHTS` 正负分开（与 `rewards.py`
同约定：管理器再乘一次 `dt`）：

| 项 | 权重 | 含义 / 防刷 |
|---|---|---|
| `speed` | +2.0 | `quality(vx − target, 0.08)`，且乘以前进比例门控：**零速跟踪拿不到分** |
| `progress` | +1.5 | `clamp(vx/target, 0, 1)`，**超过目标不再加分**，杜绝"越快越赚" |
| `stop_ref` | +2.0 | 减速段跟踪 `speed_ref = max(v0 − a t, 0)` |
| `stopped` | +2.5 | 停稳段（`stop_ref≤0.04`）速度质量，停住才给 |
| `slip` | −1.2 | 轮速接地点与机身速度不匹配（打滑），未知时返回 0 不假装没打滑 |
| `stall` | −1.5 | 已按名义推进量的 ≥75% 推、但 `v<0.06 m/s`：原地空转/卡住 |
| `overspeed` | −2.5 | `v > target + 0.10`，每多 0.25 m/s 加满：超速没有"均速更高"的收益 |
| `corner` | −2.0 | `v²·κ > reserve·μ·g`：弯道摩擦超限（打滑/甩出） |
| `overdrive` | −1.0 | 已经到/超过目标（或减速段）还多给推进，扣掉多余推力 |
| `stop_overrun` | −2.0 | 减速段里程超出 `v0²/(2a)+5cm` 预算 |
| `stop_residual` | −1.5 | 该停的时候还在动 |
| `fall` | −20.0 | 真实跌倒（不是超时），末端冲量，`/dt` 补偿 |

抗刷分设计要点：

- **零速零奖励**：`speed` 门控 = 前进比例，`progress` 同理；站着不动的总分是 0，
  不是奖励，`rewards.py` 里 `upright/stand` 的生存分在速度阶段应由主控压低/关闭。
- **超速不划算**：目标 0.6 却跑到 2.6 m/s 时，
  `overspeed=−2.5`、`overdrive≈−0.79`，净收益 −1.79，远低于正常跟踪的 +3.5。
- **原地空转扣分**：`stall` 与 `slip` 同时命中，不推也不动、推了也不动都拿不到分。
- **重置/减速起点豁免**：`discontinuity` 步内 `slip/stall` 归零，避免把起步瞬态当故障。

## 4. 弯道：按曲率与摩擦可行限速

```
v_cap = sqrt(reserve · μ · g / |κ|),   reserve = 0.70
target = min(课程目标, v_cap)
```

- `κ = 1/|r|`，直线 `κ≈0` → 不设限（`STRAIGHT_CAP_MPS`）。
- `μ` 是**地面摩擦**，与 `course.json` 的 `wheel_friction_nm`（轴承阻力）不是一回事，
  必须由调用方按实测传入 `State.mu`，缺省 0.35 只是占位。
- 若 `v_cap < MIN_CRUISE_MPS(0.15)`，该弯在这个摩擦下**任何**课程速度都不可行：
  `feasible=False`，目标与推进同时置 0（不硬冲），并把 `curve_ok=False` 报出来。
  单测用 `κ=50, μ=0.05`（cap≈0.083）覆盖。
- 即使策略自己冲快了，`corner` 项按 `v²·κ` 超出储备摩擦的比例扣分，
  与限速是"前馈 + 反馈"两层。

## 5. 主动减速到停（不靠反向推进）

命令契约里 `drive<0` 是倒滑，**不是刹车**。所以本模块的"主动减速"定义为：

```
推 → 在 t_brake 把推进置 0 → 按 max(v0 − A_STOP·t, 0) 的参考滑停 → 原地保持 0
```

- `v0` 在减速起点由实测速度冻结（`State.v0`），之后不再用当前速度重算；
- 停距预算 `stop_budget = v0²/(2·A_STOP) + 0.05 m`，`A_STOP=0.45`（取自
  `course.json max_decel_mps2`），超出即 `stop_overrun` 扣分；
- 时间线 `stop_timeline(target)`：`t_brake = 1.0 + 1.5·target`，
  减速段 `target/0.45`，再加 1.8 s 停稳；2.20 m/s 合计 10.99 s < 12 s 回合，**放得下**；
- 真正的减速度靠姿态/轮阻（策略用 14 维动作实现），奖励只核对"参考是否被跟上"，
  所以不会出现"物理上刹不住却给满分"。

## 6. 课程阶段：逐级推进 + 保留历史

| 阶段 | 类型 | 采样档位 (m/s) | 弯道 | 停车 |
|---|---|---|---|---|
| creep | speed | 0.15 | – | – |
| walk | speed | 0.15–0.25 | – | – |
| cruise | speed | 0.15–0.60 | – | – |
| brisk | speed | 0.15–0.85 | – | – |
| fast | speed | 0.25–1.50 | – | – |
| sprint | speed | 0.40–2.20 | – | – |
| curve | skill | 0.25–0.85 | ✓ | – |
| stop | skill | 0.60–1.15 | – | ✓ |
| unity | skill | 0.15–2.20（全部） | ✓ | ✓ |

- 速度阶段边界单调上移，且**新阶段一定保留上一阶段的最高档**
  （`walk⊃0`、`cruise⊃1`、`brisk⊃3`、`fast⊃4`、`sprint⊃6`），单测锁死；
- `stage_mix()` 是阶段内档位混合（历史档位权重恒 >0），
  `stage_weights(current)` 是**跨阶段**混合（近端 0.55^k 衰减，早期阶段永不清零）；
- `make_plan(n, stage)` 用最大余数法**精确**分配档位数量，再按序号循环半径，
  三分之一直线、其余左右弧交替——两个方向都必然被覆盖，且**每回合只定一次**，
  绝不逐帧重采；
- `allocate()` 是确定性分配，不靠采样，64 环境也不会漏掉某个档位；
- **阶段的边界由梯子决定，不由阶段自己决定**：`SpeedStage` 只持有索引，
  `check_stages(stages, n_levels)` 在知道梯子长度的地方校验
  （参考阶梯在导入时校验一次，`course_stages(n)` 与 `SpeedCourse` 各自再校验）；
  `course_stages` 的最后一个速度阶段必含最高档 `n-1`。第三轮实测里
  `n=12` 报 `level 9 outside SPEED_TARGETS_MPS` 就是这条写死上限导致的，已修正。

### 推进判据（`SpeedTracker` 判定，`Progress` 放行）

每个环境每回合累计：

- `best_hold`：在 `|v − target| ≤ 0.05 + 0.05·target`（上限 0.15）内**连续**保持多久；
- `overspeed_frac` / `stall_frac` / `slip_mean`：三类的占比或均值；
- `best_stop`：减速后速度 ≤ 0.08 m/s 的连续时长。

通过条件：`best_hold ≥ 0.8 s`、超速占比 ≤ 10%、停滞占比 ≤ 2%、滑移均值 ≤ 0.30、
有减速段的回合 `best_stop ≥ 1.0 s`、全程无跌倒。`reasons()` 列出是**哪几条**没过，
方便主控只修一条而不是盲调。

`Progress(window=10, min_rate=0.8)` 汇总整批回合的通过率，滚动窗口内跌倒超过
`max_falls`（默认 0）就不放行；`next_stage()` 一次只前进一级、到顶不再动、
未达标原阶段**继续保留**（配合 `stage_weights` 的历史采样，不会学新忘旧）。

## 7. 接入建议（给主控）

```python
import speed as spd

MAP = spd.DriveSpeed.measured(pts, source="calibration run")   # 实测量；必须显式
COURSE = spd.SpeedCourse.from_model(MAP)                       # 档位跟着实测走
plan = COURSE.make_plan(n, "unity", device)
# 每个控制步：
out = spd.evaluate(plan, spd.State(t=t, v0=v0, speed=planar_speed, mu=mu),
                   model=MAP)                                  # 缺 model 直接报错
cmd = spd.cmd3(out, true_heading_error)                        # 写进 obs[48:51]
term = spd.WEIGHTS  # 或 spd.terms(Batch(...)) 加到奖励里
```

- `SpeedCourse.from_model` 默认拒绝占位映射；只有形状检查才用
  `allow_placeholder=True`，且 `describe()["verified"]` 与 `report().certified`
  都会是 `False`，别拿它的数字写报告。
- 与 `rewards.py` 的 `speed/progress` 项**语义重叠**：并入时必须二选一或降权，
  否则等于双倍计分（本模块只给建议权重，没有替主控做合并决策）。
- `Batch.wheel` 用驱动轮接地点线速度；拿不到时传 `None`，`slip` 项为 0
  并明确不算"无打滑"，不要用机身速度冒充。
- `mu` 必须来自实测地面摩擦；`0.35` 是占位，不是结论。
- 阶段推进只在**整批回合结束后**调一次 `Progress.observe()`，不要逐帧推进。

## 8. 已知未做 / 风险

1. 没有一次仿真运行；本文件与单测都未经执行验证（主控负责跑）。
2. `DragModel` 的 `0.05 N / 0.30 N·s/m / 0.05 N·s²/m² / 1.95 N per drive`
   是**假设**，`drive→2.60 m/s` 只是这套假设的推论。它只能经
   `placeholder_speed()` 显式取得，三条对外路径都不再有隐式默认值。
   换上实测表后编码表、课程档位会自动跟着变，但**别把本文档的数字当实测**。
3. 地面摩擦 μ、轮子接地点速度、真实 v0 都需要环境侧提供；本模块不猜。
4. 12 秒回合对 2.2 m/s 的停走课程余量只有约 1 s（10.99 s / 12 s），
   若主控延长回合或改 `A_STOP`，请重跑 `stop_timeline()` 断言。
5. `SpeedCourse` 推导的档位数由实测决定（可能多于或少于 9）。若某次标定
   只能分出 <2 档，`from_model` 会报错而不是降级——这是有意的，宁可拒绝。
