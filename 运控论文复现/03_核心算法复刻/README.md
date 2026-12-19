# 03_核心算法复刻 — 说明

对 Rudin 2021《Learning to Walk in Minutes》的**机制复刻**：MuJoCo + PyTorch，Windows 本机 CPU 直接跑。

## 文件

| 文件 | 作用 |
|---|---|
| `env_a1.py` | 四足环境：PD 位置目标动作空间、48 维观测、官方奖励项、终止条件 |
| `ppo.py` | PPO（actor-critic、GAE、观测归一化、自适应 lr），数学形式对齐 rsl_rl |
| `train.py` | 训练入口：多环境循环 + 指令课程 + 日志 + 曲线 + 保存权重 |
| `record.py` | 用训练好的策略渲染 GIF |
| `test_env.py` | 环境冒烟测试 |
| `assets/unitree_a1/` | Unitree A1 模型（MuJoCo Menagerie） |

## 跑法

```powershell
cd 03_核心算法复刻
py test_env.py                       # 先验证环境
py train.py --num_envs 32 --iters 900 --num_steps 48 --stand_iters 150
py record.py --policy runs_a1/policy.pt --cmd 0.6 0 0
```

`--stand_iters` 之前指令置零（先学会站稳），之后指令幅度从 0.3 线性放大到 1.0（简易课程）。

## 与官方代码的对应

| 机制 | 官方位置 | 本目录位置 |
|---|---|---|
| PD 力矩计算 | `legged_gym/envs/base/legged_robot.py::_compute_torques` | `env_a1.py::A1Env.step` |
| 观测构造 | `legged_robot.py::compute_observations` | `env_a1.py::_observations` |
| 奖励项与权重 | `legged_robot_config.py::rewards.scales` + `a1_config.py` | `env_a1.py::_reward` |
| PPO 更新 | `rsl_rl/rsl_rl/algorithms/ppo.py` | `ppo.py::PPO.update` |
| 策略网络 | `rsl_rl/rsl_rl/modules/actor_critic.py` | `ppo.py::ActorCritic` |
| 观测归一化 | `rsl_rl/rsl_rl/utils/utils.py::EmpiricalNormalization` | `ppo.py::RunningMeanStd` |

## 已知差异（写报告时必须如实交代）

1. **规模**：官方 4096 环境（Isaac Gym GPU）→ 这里 32 环境（MuJoCo CPU），样本量差 2 个量级
2. **无特权信息**：官方的 critic 额外看地形高度图，这里 actor/critic 同观测
3. **地形**：只有平地，没有高度场课程
4. **机器人模型**：MuJoCo Menagerie 的 A1 与官方 URDF 的关节阻尼、惯量略有差异
5. **学习率**：官方 1e-3 + KL 自适应；这里 3e-4（小批量下 1e-3 会一步就把策略打崩，实测 KL > 11）

## 产出

训练结束后看 `runs_a1/reward_curve.png` 与 `runs_a1/log.csv`，
视频在 `05_数据与图表/`。
