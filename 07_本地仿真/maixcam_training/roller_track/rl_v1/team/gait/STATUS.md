# gait 子任务状态

状态：**已接单，代码已写完，未运行**（本会话按任务约定禁用 pwsh/shell，只做静态源码核对；
`test_gait.py` 由主控在真实环境执行，我不虚报实测结果）。

> 第二轮（512/1024 世界热路径）：见 `ACK2.md`、`fast_gait.py`、`test_fast_gait.py`、
> `REVIEW2.md`。`gait.py` 只改过 `_tag()` 的 GPU 同步回退，奖励语义未变。

只写了 `team/gait/` 下的新文件，没有改动任何上级文件、其他组目录、`rewards.py`、
`roller_env.py`、`course.json`。

## 交付物

| 文件 | 作用 |
| --- | --- |
| `gait.py` | 主模块：`gait_reward(env, batch) -> [N]`、`gait_breakdown(env, batch)`、`gait_eval()`、`probe(env)`、`WEIGHTS` |
| `test_gait.py` | 纯 CPU 单测（假 env / 假传感器），不依赖 mujoco、mjlab、GPU |
| `README.md` | 接口、奖励项、调参、集成方式、已知限制 |
| `STATUS.md` | 本文件 |

`gait.probe(env)` 是只读接口自检：打印实际的关节名分组（4 轮 / 10 腿 / 4 头）、
`feet_ground_contact` 是否存在及其 `found` 形状、关节总数。主控在真实 env 里跑一次
即可核对本模块的假设，不需要改代码。

## 已核对的真实实体接口（不是猜的）

| 接口 | 出处 | 用法 |
| --- | --- | --- |
| 奖励项只接一个 `RewardTermCfg(weight=1.0)`，管理器只乘一次 dt | `roller_env.py:355`、`roller_env.py:273-283` | `gait_reward` 返回值与 `rewards.reward` 同量纲：**每控制步值，不再除 dt** |
| `Batch` 字段：`vx, vy, speed_ref, error, up, brake, fallen ...` | `rewards.py:12-30` | 只用已存在字段：`vx, vy, up, speed_ref, brake, fallen`；缺失字段有安全默认值 |
| `roller_env.RollerCourseCommand.batch(env)` 每步构造一次快照 | `roller_env.py:250-271` | 集成时把同一个 `b` 同时喂给 `rewards.reward` 和 `gait_reward` |
| 4 个被动轮关节名 `passive_LF_wheel/LR/RF/RR`（`robot_allcollisions_rollers.xml:175,186,351,362`），正转=前进，半径 0.0175 m | `mdp.py:1084-1117`、`wheel_speed_reward` | 用 `joint_vel` 求滚动线速度，和机身速度比对，查空转/抱死滑行；解析器按名字取，不依赖关节顺序 |
| 轮子不是电机驱动的（腿蹬、轮被动滚） | `microduck_velocity_rollers_env_cfg.py:247-257` | “有效蹬滑”用“接地 + 轮滚动与机身速度一致 + 有推进指令”度量，不假设轮上有力矩 |
| 接触传感器 `feet_ground_contact`：primary=`ankle_l_v1|ankle_r_v1` 子树，secondary=`terrain`，`reduce=netforce`，**左槽在前** | `microduck_velocity_rollers_env_cfg.py:124-140`、`mdp.py:1478-1484` | `sensor.data.found[:, :2]`、`data.force[:, :2]` + 力阈值判“支撑”；槽 0=左、槽 1=右 |
| 每个 ankle 子树把同侧两个轮胎并成一个净力槽 | 同上 cfg 注释 | 只能判“左右两组轮胎是否各有支撑”，判不到单条轮胎；README 已写明该限制 |
| 接触数据形状：`found` 可能是 `(N,2)` 或 `(N,2,1)`，`force` 是 `(N,2,3)` | `mdp.py:303-310,7334-7338` | `_slots()` 兼容 2D/3D/末尾单维；本模块不读 `current_contact_time/air_time`，只用 `found` + `force` 阈值 |
| `asset.data.root_link_ang_vel_b`（机体角速度）、`root_link_lin_vel_w`、`root_link_pos_w`、`joint_vel` | `mdp.py:5964-6015,927,1000` | 抖动用高频残差、弹跳用垂向速度高频残差；无 `*_b` 时回退世界系 |
| `env.common_step_counter`（整数）、`env.episode_length_buf <= 1` 判重置 | `mdp.py:183,4866` | 同一步内重复调用不重复推进滤波器；局部 reset 只重置对应 world |
| `obs[48:51]` 头/身命令先归零 | `roller_env.py:337-344` | 因此惩罚 neck/head 关节抖动不会和头部跟踪任务打架 |

## 设计（防什么、奖什么）

正向：`glide`（左右双支撑 + 轮滚动匹配 + 腿安静 + 在动 = 双轮支撑滑行）、
`push`（有推进指令且轮子真正把机身滚出去；带符号，倒滑同样算）。

负向：`slip`（轮速与机身速度不匹配：原地空转、空中空转、抱死滑行）、
`airborne`（两支撑同时离地超过 60 ms = 蹦跳/腾空）、`bounce`（接地时垂向速度高频分量）、
`chatter`（支撑状态每秒切换超过 4 次）、`shake`（机身横滚/俯仰角速度高频残差，
**稳态侧倾和稳态转弯不罚**）、`camera`（neck/head 关节速度高频残差，相机刚性装在头上）、
`fallen`（默认权重 0，摔倒已由 `rewards.py` 的 -20 冲量负责；本模块把所有项乘 alive，
摔倒时本模块得分恒为 0，不能靠摔倒刷正分）。

允许的行为：单侧支撑（换重心）只把 `glide` 降到 0.6 而不是判腾空；左右不对称不罚；
稳态加速俯仰、转弯侧倾、稳态偏航角速度都不进高频残差，所以不罚。

## 未执行 / 待主控验证

1. 没跑过 `python test_gait.py`（无 shell），所以**没有任何实测数字**。
2. 没在真实 `ManagerBasedRlEnv` 里跑过一步；`found/force` 形状、`root_link_ang_vel_b`
   是否存在、`common_step_counter` 的行为都按参考源码写，已做 2D/3D 兼容和属性回退。
3. 权重是按 `rewards.py` 现有量纲（每步正项大约 1~8、管理器再乘 dt=0.02）手调的初值：
   本模块每步正向最多 +2.0、负向最坏约 -8.5，不会盖过主奖励。集成后应按
   `README.md` 的“调参”一节看 breakdown 分布再压/放。
4. 任务书里的 2 m/s 稳态目标不在本模块内（本模块只塑形，不给速度目标）；
   `course.json` 的参考速度目前只有 0.1~0.4 m/s，两者口径不同的地方由主控决定。

## 集成方式（两行）

`roller_env.py` 在 rl_v1 根目录，`team/gait` 是它的子目录。训练脚本把 rl_v1 放进
`sys.path` 时（`train_roller.py` 直接 `import roller_env` 即满足），命名空间包可用：

```python
from team.gait import gait as gait_shaping     # roller_env.py 顶部

# RollerCourseCommand.reward() 内：
b = self.batch(env)
out = roller_rewards.reward(b, env.step_dt) + gait_shaping.gait_reward(env, b)
```

若启动器没有把 rl_v1 放进 `sys.path`，在 `roller_env.py` 顶部换成：

```python
import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent / "team" / "gait"))
import gait as gait_shaping
```

若想单独成一个 `RewardTermCfg`（便于在 tensorboard 里分开看），见 `README.md` 的
“集成”一节；两种方式都只让管理器乘一次 dt，不要自己再乘。

## 下一步

主控跑 `test_gait.py` 与 `test_roller_env.py`；若 `feet_ground_contact` 的实际
`force` 形状和参考实现不同，`gait.py::_contact_support` 会抛带形状信息的
`ValueError`，按报错改 `_slots()` 即可，不影响其他项。
