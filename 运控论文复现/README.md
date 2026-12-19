# 运控 / 具身论文复现工作区

这是给"复试 + 科研能力"准备的论文复现工作区。目标不是跑通别人的 demo，而是能讲清**问题、方法、公式与代码的对应关系、以及我自己做了什么对比实验**。

## 目录结构

```
运控论文复现/
├─ 01_论文原文/          四篇论文 PDF（可直接用 Read 工具按页阅读）
├─ 02_官方代码/          legged_gym / rsl_rl 官方仓库 + 关键单文件备份
├─ 03_核心算法复刻/      我自己写的复刻代码（MuJoCo + PyTorch，Windows 本机可跑）
├─ 04_笔记与报告/        论文拆解、复刻路线图、实验记录、复试讲稿
└─ 05_数据与图表/        训练曲线、视频、实验数据
```

## 四篇论文（难度由易到难）

| 论文 | 方向 | 复刻难度 | 官方代码 |
|---|---|---|---|
| Rudin 2021, *Learning to Walk in Minutes Using Massively Parallel Deep RL* | 四足 RL 运控 | ★★☆ 入门首选 | legged_gym + rsl_rl |
| Di Carlo 2018, *Dynamic Locomotion in the MIT Cheetah 3 Through Convex MPC* | 模型式运控（凸 MPC） | ★★★★ | Cheetah-Software |
| Lee 2020, *Learning Quadrupedal Locomotion over Challenging Terrain* | 复杂地形 RL | ★★★★ | Raisim 私有引擎，复刻成本高 |
| Chi 2023, *Diffusion Policy* | 具身操作（模仿学习） | ★★★ | real-stanford/diffusion_policy |

## 关键结论：规模 vs 机制的差别

论文的核心实验依赖 **Isaac Gym 的 GPU 并行仿真**（4096 个环境、单卡 20 分钟学会走）。
本机（Windows + RTX 3070 Laptop）拿不到 Isaac Gym 的授权安装包，所以：

- **能做**：用 MuJoCo 复刻同样的算法机制（PD 动作空间、48 维观测、官方奖励项、PPO + GAE + 观测归一化），跑出真实的学习曲线
- **做不到**：论文里的 4096 并行规模与"20 分钟"指标；步数少 2~3 个量级
- **正确的表述**：面试时说"我复刻了算法机制并做了小规模验证"，而不是"我复现了论文指标"

## 怎么开始

```powershell
cd 03_核心算法复刻
py train.py --num_envs 32 --iters 1500
```

细节见 `03_核心算法复刻/README.md`，论文要点见 `04_笔记与报告/01_论文拆解_Rudin2021.md`。
