# team/gait — 滑行步态与稳定性奖励模块

给 MaixCAM Duck 被动轮滑课程用的**步态塑形奖励**：不负责“往哪走/走多快”
（那是 `rewards.py` 的 progress/speed/heading/coast），只负责“这一步步态是否干净”：

* 奖励：有效蹬滑（轮子真正把机身滚出去）、双轮组支撑滑行（左右两组轮胎都受力、腿安静）；
* 惩罚：轮子空转/抱死滑行、双脚同时腾空（蹦跳）、接地时上下弹跳、支撑状态高频抖动、
  机身横滚/俯仰高频晃动、相机（头部）抖动；
* 摔倒或翻倒时本模块**恒为 0**，不能靠摔倒刷正分（`rewards.py` 的 -20 冲量仍由它自己负责）。

模块是纯 PyTorch、无 mjlab 依赖、无 I/O、无随机数，可直接在 `roller_env.py` 的
`RollerCourseCommand.reward()` 里叠加。**没有实测数据**，本文件所有数值都是设计值，
`test_gait.py` 由主控执行。

> 512/1024 世界：`fast_gait.py` 是签名相同的零同步等价实现（无逐环境循环、
> 每步一次快照、零权重项不折进总奖励），`test_fast_gait.py` 与 `gait.py` 逐步对拍；
> 热路径审查与剩余风险见 `REVIEW2.md`。

---

## 1. 接口

```python
import gait

total = gait.gait_reward(env, batch)        # FloatTensor [N]，每控制步
parts = gait.gait_breakdown(env, batch)     # dict[str, FloatTensor [N]]，未加权
total, parts = gait.gait_eval(env, batch)   # 一次快照拿两样（日志推荐）
weighted = gait.contributions(parts)        # 每项 × 权重，加起来等于 total
gait.reset_state(env)                       # 清掉该 env 的滤波器状态
gait.probe(env)                             # 只读自检：实际关节/传感器/形状
gait.describe()                             # 静态说明 dict
```

* `env`：`ManagerBasedRlEnv`，实际用到
  `env.scene["robot"].data`、`env.scene["feet_ground_contact"].data`、
  `env.device`、`env.step_dt`、`env.episode_length_buf`、`env.common_step_counter`。
* `batch`：`rewards.Batch`。只读 `vx, vy, up, speed_ref, brake, fallen` 六个字段；
  缺失时用安全默认值（`up=1`、其余 0/False），所以也可以在单测里用 `SimpleNamespace`。
* **量纲**：和 `rewards.reward` 一样是“每控制步值”。管理器只乘一次 `dt`，
  本模块**不再乘/除 dt**，也没有摔倒冲量。
* 同一步内先调 `gait_reward` 再调 `gait_breakdown` 不会让滤波器走两步：
  两者共享按 `common_step_counter`（无则 `episode_length_buf`）缓存的快照。

## 2. 奖励项

所有项先归一化到 `[0, 1]`，再乘权重（`WEIGHTS`，有符号）。

| 项 | 权重 | 含义 | 防止/鼓励 |
| --- | ---: | --- | --- |
| `glide` | +1.2 | 支撑质量 × 移动 × 轮滚动一致 × 腿安静 | 鼓励双轮组支撑滑行 |
| `push` | +0.8 | 有推进指令 + 有支撑 + 轮子沿机身速度方向滚动 | 鼓励有效蹬滑（倒滑也认） |
| `slip` | -1.5 | 轮速与机身速度不匹配（超过 3 cm/s 死区） | 防轮子空转、原地空转、抱死滑行 |
| `airborne` | -2.5 | 两组支撑同时离地超过 60 ms | 防双脚同时腾空、蹦跳 |
| `bounce` | -1.2 | 接地时根节点垂向速度的高频残差 | 防接地弹跳 |
| `chatter` | -0.8 | 支撑状态每秒切换超过 4 次 | 防触点高频抖动 |
| `shake` | -1.5 | 机体横滚/俯仰角速度的高频残差（偏航不算） | 防机身晃动，允许稳态转弯/侧倾 |
| `camera` | -1.0 | neck/head 四个关节速度的高频残差 | 防相机抖动（相机刚性装在头部） |
| `fallen` | 0.0 | 摔倒/翻倒标志 | 默认不计费，避免和 `rewards.py` 重复；保留用于单独统计 |

单步正向最多 `+2.0`，全错时最多约 `-8.5`；`rewards.py` 的每步正向大约 1~8。
如果总奖励量级对不上，先看 breakdown 分布再调，不要直接改总权重。

## 3. 设计上刻意“允许”的行为

| 行为 | 模块的处理 |
| --- | --- |
| 换重心、单侧支撑 | `glide` 从 1.0 降到 0.6，**不判腾空**；`airborne` 只看两组同时离地 |
| 自然左右不对称 | 没有任何左右对比项；`slip` 按“受力的那一侧”加权，左右镜像奖励相同 |
| 加速时前倾、转弯时侧倾 | `shake` 用高通残差，稳态俯仰/横滚被滤掉，只罚高频晃动 |
| 稳态转弯（偏航角速度） | 完全不进入 `shake`；偏航振荡也不罚（转向是任务本身） |
| 倒滑（负推进） | `push`/`slip` 带符号，`vx<0` 且轮反转时和正向对称 |
| 站住不动 | 本模块不给正分（`glide/push` 都要求速度或推进），但也不额外罚 |

## 4. 集成

`roller_env.py` 在 rl_v1 根目录，`team/gait` 是它的子目录；训练脚本把 rl_v1 放进
`sys.path` 时（`train_roller.py` 直接 `import roller_env` 即满足），命名空间包可用：

```python
from team.gait import gait as gait_shaping
```

如果启动器没把 rl_v1 加进 `sys.path`，用：

```python
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent / "team" / "gait"))
import gait as gait_shaping
```

### 方式 A（推荐）：叠加进现有单个 roller 奖励项

在 `RollerCourseCommand.reward()` 里：

```python
def reward(self, env) -> torch.Tensor:
    b = self.batch(env)
    out = roller_rewards.reward(b, env.step_dt)
    self.prev_error = b.error.detach().clone()
    self.prev_action = env.action_manager.action.detach().clone()
    return out + gait_shaping.gait_reward(env, b)
```

### 方式 B：作为独立 RewardTermCfg（便于分项看曲线）

```python
cfg.rewards["gait"] = RewardTermCfg(func=gait_shaping.gait_term, weight=1.0)
```

`gait_term(env)` 自己从 `env.command_manager.get_term("roller").batch(env)` 取快照，
所以命令项必须仍叫 `"roller"`。两种方式都只让管理器乘一次 `dt`。

### 日志

训练循环里想单独记录各项，`env.step()` 之后直接：

```python
total, parts = gait_shaping.gait_eval(env, env.command_manager.get_term("roller").batch(env))
for name, value in parts.items():
    logger.log(f"gait/{name}", float(value.mean()), step=...)
```

同一步重复调用不会推进滤波器（命中缓存）。局部 reset 只会重置对应 world 的
历史，不会污染其他 world。

### 接入后先跑一次接口自检

```python
import gait
print(gait.probe(env))
# {'n_joints': 18, 'wheel_joints': ['passive_LF_wheel', ...],
#  'leg_joints': [...10...], 'head_joints': ['neck_pitch', ...4...],
#  'contact_sensor': 'feet_ground_contact', 'contact_shape': (64, 2, 1)}
```

`probe` 只读，不改状态；如果 `contact_sensor` 为 `None` 或关节分组数量不对，
说明模型/传感器和本模块的假设不一致，先别开训。

## 5. 调参

`WEIGHTS` 是模块级 dict，可在训练脚本里 `gait.WEIGHTS["airborne"] = -3.5`
或调用时 `gait_reward(env, b, weights={...})` 覆盖（覆盖时未给的项按 0 处理）。

| 症状 | 先调 |
| --- | --- |
| 训练早期就学会“弹跳前进” | `airborne` 更负；`BOUNCE_SCALE_MPS` 调小 |
| 一直在原地抖腿不前进 | `slip` 更负；`PUSH_MOTION_SCALE_MPS` 调大（要求真速度） |
| 支撑触点高频开关 | `chatter` 更负，或 `CHATTER_HZ` 降到 3 |
| 头部/相机一直抖 | `camera` 更负，或 `CAMERA_SCALE_RADPS` 调小 |
| 想更强调双支撑滑行 | `glide` 调到 2.0；但别把单支撑改成 0（会禁止换重心） |
| 想在 2 m/s 高速下更严 | `MOTION_SCALE_MPS` 调大（如 0.5），让 `glide` 在高速才饱和 |

`gait.py` 顶部常量都有注释；`describe()` 会把关键常量带出来，便于日志对齐。

## 6. 已核实的实体接口与已知限制

已核对（见 `STATUS.md` 的表格）：

* `feet_ground_contact`：primary `ankle_l_v1|ankle_r_v1` 子树、secondary `terrain`、
  `reduce=netforce`、**槽 0=左、槽 1=右**（参考
  `microduck_velocity_rollers_env_cfg.py:124-140`）。
* 被动轮名 `passive_LF_wheel` / `passive_LR_wheel` / `passive_RF_wheel` /
  `passive_RR_wheel`（解析器按名字含 `wheel`+`passive_` 取，额外数字也能识别）、
  半径 0.0175 m、全部正转=前进（参考 `mdp.py:1084-1117` 与
  `robot_allcollisions_rollers.xml`）。
* 传感器 `found`/`force` 有 `(N,2)`、`(N,2,1)`、`(N,2,3)` 几种历史写法，
  `_slots()` 都兼容；`force` 形状和 `found` 对不上时抛带形状信息的 `ValueError`。
* `root_link_ang_vel_b` 不存在时回退 `root_link_ang_vel_w`；
  `joint_vel` 缺失时 `slip` 直接关闭，不会拿“看不见的量”罚运动。

限制（如实写明）：

1. 传感器把每个 ankle 子树（同侧两个轮胎）并成一个净力槽，所以只能判
   “左右两组轮胎是否各有支撑”，**判不到单条轮胎**；`glide` 的“双轮支撑”
   指的是左右两组都受力。
2. 相机抖动是代理量：相机刚性装在头上，用 neck/head 关节速度高通残差 +
   机身角速度高通残差近似，没有直接读相机位姿。
3. 轮子是被动轮（腿蹬、轮滚），所以“有效蹬滑”用“接地 + 滚动与机身速度一致 +
   有推进指令”度量，不假设轮上有驱动转矩。
4. 本模块只塑形，不设速度目标；任务书里的 2 m/s 稳态由主奖励/课程负责。

## 7. 测试

```bash
python -m unittest team.gait.test_gait -v     # 仓库根目录
python team/gait/test_gait.py                  # 或直接跑
```

`test_gait.py` 是纯 CPU 假 env（无 mujoco/mjlab/GPU），覆盖：接口形状与有限性、
权重叠加一致性、滑行 vs 空转/抱死、双脚腾空与短暂卸载、弹跳/触点抖动、
稳态侧倾/转弯不罚、相机抖动、摔倒归零、倒滑对称、左右镜像、局部 reset 隔离、
同一步重复调用幂等、NaN、无传感器/无关节速度回退、以及真实 `rewards.Batch` 契约。

**注意：本会话没有运行过这些测试**（任务要求禁用 shell），结果以主控实际执行为准。
