# 无头十轴 MicroDuck：任意倒地姿态起身并站定（仿真重训）

本目录把 2026-12-23 在 Codex/实机侧确认的状态固化为一条可复现的重训链路：机器人只剩双腿十颗 HD1910M，头颈四轴已拆；观察仍保持原板端 61 维，动作仍导出为 14 槽，但四个头输出严格为 0，只驱动十颗腿舵机。

## 当前状态

- 2026-12-24：已按本目录流程建立十轴无头全碰撞模型并开始 PPO 重训；**最终结果见下方「结果」**。仿真结论不等于实机通过。
- **2026-12-24 晚更新**：之前 16:38–19:12 的训练、演示和角度扫描是在旧近似模型（552.3 g，未加入 R6 后架/电池实体）上做的，**只保留为调试记录，不能作为实机改版后的验收结果**。此后模型已按 `3S-Flat-R6/CAD/Flat.stl` 和 `Visual/Pack.stl` 重建（见下表的 585.76 g），并在新模型上从 2500 轮检查点继续低占用训练。
- 原始进度依据：Codex 会话 `01a29e40-a522-7d82-b9d0-6997ad0dc3ef` 的 12 月 22–23 日记录（十轴回读、双腿编号 10–14 / 20–24、零位 2048、全轴方向 −1、旧 `guided_239` 无头实机试跑）以及当前实机文件 `D:\资料\2026-12-23\EasyDuck-UART1\clock-study\ground_policy.py`。

## 关键物理与契约

| 项 | 设定 |
|---|---|
| 机器人 | 10 个主动腿关节；neck/head 子树、4 个执行器和接触排除项全部删除 |
| 几何 | 上游全碰撞无头核心 + R6 `Flat.stl` 背板与 `Pack.stl` 电池网格（作为 trunk 的网格 geom，碰撞为 MuJoCo 凸包） |
| 质量 | R6 无头估算 **585.76 g**；躯干 327.67 g；模型及逐件质量见 `model_build.json` |
| 执行器 | Feetech HD1910M，公开 1910 M6 BAM 参数，`kp_fw=5`，7.2–7.8 V，7.10 V 下限，3–6 步延迟 |
| 控制/物理 | 50 Hz 策略，200 Hz 物理，默认 8 s 回合 |
| 策略观测 | 61 维：`3+3+14+14+14+13`，与原板端完全同槽；头相关槽恒 0 |
| 策略动作 | 10 个腿目标偏移（相对原 HOME）；导出时把 4 个已拆头槽补 0 成 14 输出 |
| 稳定站姿 | 相对于原 HOME：左 `hip_pitch +0.4, ankle −0.4`，右镜像；原生 BAM 实测躯干高 109.4 mm、倾角 1.3° |

HD1910 参数来自 LuwuDynamics 公开的 `1910_m6.json`，不是本项目自行辨识。R6 质量也不是实称：电池按文档标称 147 g，背板按 CAD 实体体积 × 实心 PLA 1.24 g/cm³ 计 20.47 g，四套 M3 铜柱/螺钉/螺母/垫圈按网格体积 × 黄铜/钢密度计 12.96 g；实际打印填充和电池批次会改变这些数，拿到实称后应替换。训练用域随机化覆盖质量/惯量 ±18%、质心 ±18 mm、电压、舵机延迟、编码器偏置、IMU 安装误差、摩擦和 0.30 m/s 级推力。

## 训练任务

任务 ID：`Mjlab-HeadlessGetUp-Flat-MicroDuck-HD1910`（本地源码 `12_复刻参考/microduck-replica/software/training/src/mjlab_microduck/tasks/microduck_headless_getup_env_cfg.py`）。

在官方 `Mjlab-StandUp-Flat-MicroDuck` 的奖励和课程框架上改：

1. 真正删除头颈关节/执行器，只用十轴重算质量、惯量、观测与动作；不再向缺失关节发包。
2. 重测稳定站姿并把奖励中的关节/高度/姿态目标改为无头 R6 的平衡点。
3. 重置姿态扩展到 7 类：站立、坐姿、深蹲、趴地、仰面、侧躺、**SO(3) 均匀随机朝向 + 关节随机**。课程从易到难逐步加入仰面和随机姿态。
4. 以原 `guided_239` 的站立反馈网络作热启动：复制三层隐层、观测归一化与腿输出行，并把输出偏置对齐到新稳定站姿，初始动作标准差 0.65 rad 供起身探索；critic 与优化器状态重新开始。

奖励主体：站姿关节高斯+L1、躯干高度高斯+两档尖锐度+L1、向上质心速度、直立线性+高斯、站定乘积分数、上升平顺、动作变化率、角速度、角动量、自碰撞与末期到达阻尼。没有 head/body 指令奖励。

## 复现

以下命令在 `D:\资料\MicroDuck\15_双形态具身控制\headless_getup` 下运行；GPU 解释器由 `D:\资料\MicroDuck\07_本地仿真\GPU_3070\` 下的 `quiet3070.cmd`（低占用，本机续训用它）或 `python3070.cmd` 提供。Python 的 `PYTHONPATH` 由 `launch.py` 在进程内设置，指向本地复刻训练源码（兼容 Windows PyPI BAM；源目录原 `vin_drop_gain_range` 仅存在于旧 BAM 分支，已在此本地版本移除）。

```powershell
$py = 'D:\资料\MicroDuck\07_本地仿真\GPU_3070\quiet3070.cmd'
# 1) 生成含 R6 Flat/Pack 网格与惯量的无头十轴 MJCF（需要 trimesh + MuJoCo）
& $py -B build_model.py
# 2) 冒烟
& $py launch.py train Mjlab-HeadlessGetUp-Flat-MicroDuck-HD1910 --env.scene.num-envs 16 --agent.max-iterations 2 --agent.logger tensorboard --agent.run-name smoke
# 3) 建立引导策略热启动
& $py make_warmstart.py --skeleton <刚生成的 model_1.pt>
# 4a) 早期热启动流程（workdir 为 runs/main_v1；warmstart 需位于其 logs/.../parent_warm/）
& $py launch.py train Mjlab-HeadlessGetUp-Flat-MicroDuck-HD1910 --env.scene.num-envs 1024 --agent.max-iterations 3000 --agent.logger tensorboard --agent.resume True --agent.load-run parent_warm --agent.load-checkpoint model_0.pt --agent.run-name main_v1
# 4b) 本次模型修正后的低占用续训（workdir 为 runs/main_v1；512 env，quiet3070 限 2 核/25% 显存/BelowNormal）
& $py launch.py train Mjlab-HeadlessGetUp-Flat-MicroDuck-HD1910 --env.scene.num-envs 512 --agent.max-iterations 500 --agent.logger tensorboard --agent.resume True --agent.load-run 2026-12-24_18-28-05_main_v8_quiet --agent.load-checkpoint model_2500.pt --agent.run-name main_v9_r6
# 5) 导出部署 ONNX（61→14，头输出补 0）与归一化一致性检查
& $py export_onnx.py --checkpoint <model_2600.pt> --out artifacts/headless_getup_r6_2600.onnx
# 6) GPU 并行评估与 CPU 原生 MuJoCo+BAM 独立复核
& $py eval_policy.py --checkpoint <model_xxx.pt> --num-envs 128 --steps 500 --out reports/gpu_eval.json
& 'D:\资料\MicroDuck\07_本地仿真\.venv312\Scripts\python.exe' -B verify_native.py --onnx artifacts/headless_getup_r6_2600.onnx --out reports/native_r6_2600.json --random-cases 64 --steps 500
# 7) 任意自然落地角度扫描（200 初态）与 6 段原生演示渲染
& 'D:\资料\MicroDuck\07_本地仿真\.venv312\Scripts\python.exe' -B verify_angle_sweep.py --policy runs/ck_r6_2600.npz --out runs/angle_sweep_r6_2600.json
& $py render_demo.py --policy runs/ck_r6_2600.npz --out-mp4 reports/demo_r6_2600.mp4 --out-poster reports/demo_r6_2600_poster.png --out-gif reports/demo_r6_2600.gif
```

## 文件

- `build_model.py` / `model_build.json`：从官方无碰撞完整模型构建十轴 R6 模型，加入 R6 `Flat.stl` 背板、`Pack.stl` 电池和紧固件质量；产物 `robot_headless_allcollisions.xml` 及 `assets/r6_meshes/` 位于训练源码的 `robot/microduck/`。
- `launch.py`、`make_warmstart.py`、`export_onnx.py`、`dump_policy_npz.py`、`eval_policy.py`、`verify_native.py`、`verify_angle_sweep.py`、`render_demo.py`：训练、迁移、导出、两套独立评估、角度扫描和原生渲染。
- `INTERFACE.md`：61 维观测 / 14 槽动作与现有板端 `ground_policy.py` 的逐槽对接表。
- `runs/`：冒烟结果、训练日志、检查点、评估 JSON；`artifacts/headless_getup_r6_2600.onnx` 和 `reports/demo_r6_2600.*`：当前 R6 模型候选与演示。

## 结果

### 当前交付：R6 实体网格候选（2026-12-24 晚）

**不是“任意姿态都能起身”的完成品。** 这版模型已修正为含 R6 背板和电池的十轴无头模型；当前策略可以在俯卧、深蹲和部分前倾姿态起身，但仰躺、侧躺仍未学会。

- **模型**：`Flat.stl` 背板、`Pack.stl` 电池、4 套 M3 铜柱/螺钉/螺母/垫圈均为实际 CAD 网格；总质量 **585.76 g**，其中电池按规格书 147 g（未实称），背板按 CAD 实体体积 × 实心 PLA 1.24 g/cm³ 估算 20.47 g（未实称、未计打印填充），紧固件 12.96 g。逐件质量见 `model_build.json`。这仍不是经称重的实机参数。
- **训练**：以旧无头策略第 2500 轮权重为起点，在 R6 新模型上从 iteration 2500 续训到约 2800（512 envs，`quiet3070.cmd` 低占用；停止时未再提升）。在 R6 新模型上第 2500、2600、2700、2800 轮的原生 20 初态通过数都是 **6/20**。最终选 **`model_2600.pt`**（该轮坐姿最接近站起），交给后续验收。
- **原生 20 初态**（独立原生 MuJoCo 4.0.1 + BAM-HD1910；每初态 8 s，末 2 s 持续满足 z≥85 mm、倾角≤20°、线速度≤0.15 m/s、角速度≤1.5 rad/s）：**6/20 通过**。通过：`stand_nominal`、`stand_tilt8`、`crouch`、`face_down`、`random_06`（前倾 43°）、`random_09`（前倾 35°）。`sit` 最终直立但只有 80.0 mm、倾角 2.5°，未达到 85 mm 门槛，计失败；`face_up`、`side_left`、`side_right` 失败；其余随机初态失败。报告：`runs/native_r6_2600.json`。
- **任意自然倾倒角度扫描**（从 0.16 m 以 13×8 个倾角/方向网格 + 96 个均匀 SO(3) 共 200 个初态释放，先被动落地稳定 0.8 s，再执行策略 8 s；用躯干重力方向分类）：**26/200 = 13.0% 通过**。其中直立 3/3；俯卧 21/41 = 51.2%；仰面 0/63；左侧 0/45；右侧 2/48 = 4.2%。网格部分 12/104 = 11.5%，均匀 SO(3) 14/96 = 14.6%。这是有限样本的估计，不是对连续所有角度的证明；报告：`runs/angle_sweep_r6_2600.json`。它直接说明**“任意角度”远未完成**。
- **ONNX**：`artifacts/headless_getup_r6_2600.onnx`（61→14，索引 5–8 的头输出严格为 0，归一化已烘焙）。ONNX 与 PyTorch 最大绝对差 1.76e-5；原生 ONNX 复测同为 6/20（`runs/native_r6_2600_onnx.json`）。
- **演示**：`reports/demo_r6_2600.mp4`、`reports/demo_r6_2600.gif`、`reports/demo_r6_2600_poster.png`；使用 R6 新模型渲染，青色为 R6 背板、橙色为电池。`reports/demo_ck2300.*` 是旧 552.3 g 近似模型的作废演示，不能作为实机结果使用。
- **旧近似模型**（552.3 g，未含 R6 背板/电池网格）的早期训练、视频和扫描仅保留为探索记录，已由上述 R6 结果取代。

### 主要文件

- `artifacts/headless_getup_r6_2600.onnx` / `.json`：候选部署格式与导出校验。
- [artifacts/model_2600.pt](artifacts/model_2600.pt)：候选检查点（原文件 `runs/main_v1/logs/rsl_rl/microduck_headless_getup/2026-12-24_19-28-45_main_v9_r6/model_2600.pt`；完整训练目录在原电脑）。
- `reports/demo_r6_2600.mp4` / `.gif` / `_poster.png`：R6 模型演示。
- `runs/native_r6_2600.json`、`runs/native_r6_2600_onnx.json`、`runs/angle_sweep_r6_2600.json`：最终原生评估。

## 局限

- 目前是仿真策略，**尚未在实物上验证**；尤其真实 IMU 滤波、总线丢帧、舵机实际电流与地面/线束接触均未包含在本次结果内。
- R6 头部已拆；模型已含 R6 背板、电池和其四套 M3 紧固件的真实网格/质量分布，但电池是标称 147 g、背板是实心 PLA 体积估算，仍未逐件称重；策略与原生复核只覆盖本目录声明的 585.76 g 名义模型及随机化范围。
- 「任意姿态」在训练/评估中指地面附近的随机朝向与关节姿态（站立、坐、蹲、俯、仰、侧、SO(3) 随机）；不是从空中、被抛起或带外力的任意状态开始。
- 未包含被动轮（轮滑形态）、摄像头或语音输入；步态/轮滑与起身是不同任务，不能把本策略直接当作行走策略。
