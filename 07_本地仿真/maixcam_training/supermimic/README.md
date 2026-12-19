# MaixCAM Pro 背装 MicroDuck 的 SuperMimic 实验

**2026-12-12**：[6.3A 世界系轨迹奖励与评估](https://github.com/miluu2333/engineering-knowledge-base/blob/main/MicroDuck/03_文档与链接/2026-12-12_步态与模仿学习架构6.3A.md)。从上级训练目录执行 `bash run_63a.sh mimic`。不带 `--architecture 6.3A` 的训练沿用旧实现。旧主检查点仍为 `residual_908/00400`。

## 带扰动的残差训练

在冻结的 `velstand.onnx` 输出上叠加 SuperMimic 动作修正，每路修正限幅 ±0.045 rad。原版 ONNX 与 FP32 PyTorch 实现已在 37 帧参考观测上做输出一致性检查。世界模型从背装 MuJoCo 仿真的闭环样本学习，策略通过世界模型反向传播优化参考动作跟踪。训练每隔 1.1–2.3 s 随机改变躯干横向速度、纵向速度及滚转角速度。

在种子 907 的第 200 轮保存权重后，并行运行评估时 WSL 内存和交换空间耗尽，两个进程均停止输出。用本地保留的第 200 轮检查点重新串行运行，在种子 908 下热恢复。热恢复载入 actor、world model、critic 权重并重新采样，优化器与回放缓冲区从空状态开始。

同条件闭环评估使用种子 1907。每种动作、每档摩擦分别跑 6 次。动作通过要求跑完参考片段。站立要求终点漂移小于 2 cm 且偏航小于 10°。慢走要求沿初始朝向前进至少 20 cm。左右弧线转要求向指定方向转至少 30°，沿机器人实时朝向累计前进至少 15 cm。

恢复测试在第 1.2 s 给躯干施加 ±0.12 m/s 的横向速度增量。要求在 1.5 s 内连续 10 个控制周期满足躯干倾角小于 15°、横向速度相对参考的误差小于 0.10 m/s，且最终通过该动作。左右扰动各占一半。

### 检查点对照

| 策略 | 无扰动动作通过（1907） | 侧推后动作通过（1907） | 侧推后达恢复标准（1907） |
|---|---:|---:|---:|
| 官方 `velstand.onnx` | 48/48 | 48/48 | 36/48 |
| 残差 `residual_908/00400` | 48/48 | 48/48 | 37/48 |
| 加训参考速度 `residual_909/00200` | 47/48 | 47/48 | 35/48 |

保留 `checkpoints/residual_908/00400` 作为本轮主检查点。独立种子 2907 下，主检查点侧推后动作通过 48/48、达到恢复标准 34/48，官方策略分别为 47/48 和 34/48。合计两个种子，恢复通过数为主检查点 71/96、官方策略 70/96。

摩擦系数 0.40 的左弧线转弯是主要失败组。主检查点在两个种子下侧推后均跑完整段，达到恢复标准为 0/12。主检查点无扰动左转的平均累计偏航为 42°（0.27）与 253°（0.40），参考片段约为 168°。无扰动行进片段的平面轨迹 RMSE 为 8.9–24.5 cm。记录使用模拟摩擦和背装组件估计质量，尚待真机复验。

每组的逐次结果、判据、检查点和参考数据的哈希保存在 `residual_evaluations/` 的 JSON 中。正式对照采用沿机器人实时朝向累计前进的门槛，避免用弧线转弯的起终点直线距离来判断前进量。

```bash
# 从零开始复跑到热恢复的起点
bash run.sh train --device cpu --envs 64 --steps 201 --seed 907 --residual

# 复跑本轮热恢复，从项目内已保存的第 200 轮检查点读取
bash run.sh train --device cpu --envs 64 --steps 401 --seed 908 --residual \
  --resume "/mnt/d/资料/MicroDuck/07_本地仿真/maixcam_training/supermimic/checkpoints/residual_907/00200"

# 闭环训练中的参考速度加训对照
bash run.sh train --device cpu --envs 64 --steps 201 --save-every 100 --seed 909 \
  --residual --root-velocity-reward \
  --resume "/mnt/d/资料/MicroDuck/07_本地仿真/maixcam_training/supermimic/checkpoints/residual_908/00400"

# 用最终检查点复跑评估。去掉 --push-test 可复跑无扰动组
bash run.sh evaluate --device cpu --envs 6 --seed 1907 --push-test \
  --run "/mnt/d/资料/MicroDuck/07_本地仿真/maixcam_training/supermimic/checkpoints/residual_908/00400" \
  --out "/mnt/d/资料/MicroDuck/07_本地仿真/maixcam_training/supermimic/residual_evaluations/recheck.json"

# 对照组。使用 2907 可复跑第二组随机种子
bash run.sh evaluate --device cpu --envs 6 --seed 1907 --push-test --teacher-baseline \
  --out "/mnt/d/资料/MicroDuck/07_本地仿真/maixcam_training/supermimic/residual_evaluations/recheck_stock.json"
```

## 前轮实验

使用 SuperMimic 上游 `5fb92297ab4fe3d86629d9f0c635334791bb0d5f` 的广义坐标世界模型和可微策略训练。模型使用当前背装装配惯量、14 路 HD1910M BAM 执行器、200 Hz 仿真和 50 Hz 控制。训练摩擦系数为 0.22–0.45，这是 PLA 脚掌的模拟范围，尚待实测。参考数据来自官方 `velstand.onnx` 在原版仿真里跑出的 1,400 帧。左右转片段为行进中的弧线转弯。

| 策略 | 跑完整段 | 每组平均跟踪时间 |
|---|---:|---:|
| SuperMimic，随机起点，25,664 个控制步样本 | 0/48 | 0.38–0.56 s |
| 仅用官方录制动作监督初始化 | 0/48 | 0.45–0.74 s |
| 监督初始化后用 SuperMimic 训练，6,464 个控制步样本 | 0/48 | 0.40–0.50 s |
| 官方 `velstand.onnx` 在相同背装模型上直接闭环运行 | 48/48 | 站立 3.96 s，其余 7.96 s |

使用种子 1907，在 0.27 和 0.40 两种摩擦下为每个片段各跑 6 次。完成指标为达到评估末尾且没有触发躯干高度或倾斜终止。官方策略通过完整性测试，慢走和弧线转弯对参考路线的平面位置 RMSE 为 7.8–22.5 cm。SuperMimic 的 RMSE 只汇总终止前的短窗口，官方策略的误差覆盖完整片段，两组的统计窗口不同。单独做监督初始化的版本 48 次都触发了倾斜阈值。

`posture_recordings` 中的蹲下与坐下试录，躯干下降均不到 1 mm，没有纳入训练。当前检查点只评估四个基础参考片段，缺少原地转向、蹲下、坐下、起身，以及停步的完整参考和闭环验证。检查点尚无真机验证。

## 复跑

使用原 MicroDuck WSL 环境与 `run.sh`。本次使用 CPU，WSL CUDA 驱动为 12.6，当前 Warp 构建要求驱动支持 CUDA 13.0。脚本把上游和指定版本运行库安装到独立目录。训练日志与检查点保存在 WSL 的 `~/microduck-supermimic/logs`。当前实验检查点也复制到了本目录。

```bash
bash run.sh train --envs 64 --steps 401 --device cpu
bash run.sh train --envs 64 --steps 101 --bc-steps 1000 --device cpu
bash run.sh evaluate --envs 6 --device cpu --seed 1907 --teacher-baseline
```

`evaluate` 的 `--run` 可指定 WSL 日志中的检查点目录或单个 actor 权重。`--out` 可指定报告路径。实验结果为本目录的 `tracking_*.json`。
