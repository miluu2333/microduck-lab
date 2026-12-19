# Micro Duck · MaixCAM Pro 装配训练

**2026-12-12**：[6.3A 训练方案与回归结果](https://github.com/miluu2333/engineering-knowledge-base/blob/main/MicroDuck/03_文档与链接/2026-12-12_步态与模仿学习架构6.3A.md)。WSL 下 `bash run_63a.sh check`，再分别选 `gait`、`posture`、`mimic`。这些是仿真候选，不替换默认权重。

FreeCAD 来源为 `06_MaixCAM/hardware/背部装配-FreeCAD/MicroDuck-MaixCAM-Pro-Rear-Mount.FCStd`。`cad_geometry.json` 记录文件指纹和世界坐标包络。`scene_maixcam.xml` 可直接在 MuJoCo 中打开，引用同目录的机器人和网格文件。mjlab 用 `assembly_model.py` 构建同一机器人并接入 HD1910 执行器。

`mass_audit.json` 记录原仿真 737.2 g、改版仿真 779.2 g；背部新增件按 62 g 估算，头部原两块控制板合计扣除 20 g。保留原电池和腿部惯量。改版黑色托架、舵机壳和头部相机差额待称重，尚未计入。主要背板与风扇用包络求碰撞。驱动基于复刻训练仓库中的 LuwuDynamics 1910 BAM M6 参数，模拟 5.7–6.15 V 输入、5.4 V 压降下限、10–30 ms 命令缓冲延迟。这些数字是建模设定。实物的质量、舵机响应、装配后的躯干 IMU 轴向均需测量。

## 策略接口

- 板端策略输入 61 个 `float32`。观测前 48 个值、14 个关节的次序、零位和动作尺度与既有 `velstand.onnx` 元数据逐项比对。周期 20 ms。
- 站定对应 `twist=0` 和 `body_pose=0`。原地转向把 `wz` 写到 `obs[50]`，正值左转、负值右转，评估用 ±0.6 rad/s。
- 下蹲对应 `twist=0`，把躯干高度偏移 `body_pose[2]` 写到 `obs[57]`，从 0 以每周期最多 0.0007 m 逐步降到 −0.025 m。起身沿原路径回到 0。
- 当前板端 `gait_input.py` 已能透传 13 个指令槽，其套接字入口尚未提供高度字段。板端联调需把高度写入这个入口，并在装配后核对 IMU 到躯干的旋转、真舵机方向与零位。

## 复现

在 WSL 中进入本目录，使用现有 `~/venvs/microduck_rl`。`run.sh` 自动指向本地复刻训练代码。

```bash
bash run.sh assembly_model.py
bash run.sh train_maixcam.py Mjlab-MicroDuck-MaixCAM-Posture --env.scene.num-envs 64 --agent.max-iterations 5 --agent.run-name smoke
bash run.sh train_maixcam.py Mjlab-MicroDuck-MaixCAM-Posture --env.scene.num-envs 512 --agent.max-iterations 300 --agent.run-name posture
bash run.sh evaluate.py logs/rsl_rl/microduck_maixcam_posture/*_posture/model_299.pt --out eval_299.json --export ppo_299_sim.onnx --trajectory ppo_299.npy
```

`MAIX_REFERENCE_GUIDANCE=1` 启用第二轮设置。先用双脚固定的逆运动学参考给姿态网络提供下蹲样例，再用 PPO 练平衡和转向。`squat_reference.py` 重新求关节参考。`guided_resume.log` 记录恢复自带参考的 `model_0.pt` 的运行。当前机器应串行执行完整训练和批量评估，曾在三进程并行时耗尽 WSL 内存。

## 首轮训练结果

`eval_299.json` 是训练 300 轮后的结果，固定 6 V、电机命令缓冲 20 ms、平地。每类 12 个环境并行，从轻微随机初始姿态执行一次 8 秒脚本。

| 指令 | 通过 | 观测 |
|---|---:|---|
| 站定 | 12/12 | 位移中位数 0.12 cm |
| 左转 | 0/12 | 5 秒转向中位数 +5.2°，通过要求同向至少 75°且位移小于 15 cm |
| 右转 | 0/12 | 5 秒转向中位数 −1.7°，同样通过标准 |
| 双脚下蹲 | 12/12 | 躯干下降中位数 21.5 mm |
| 起身 | 12/12 | 回站后高度误差中位数 4.8 mm |

`ppo_299_sim.onnx` 使用带归一化的 61→14 接口，和检查点推理的抽样最大绝对误差小于 3×10⁻⁷。`ppo_299_sim.npz` 已通过本地打包脚本。在 PC 上用板端同一份 C++ 推理源码对拍 64 组参考样例，最大绝对误差约 1.15×10⁻⁶。`posture_ppo_299.mp4` 是仿真回放。以上产物保存在本目录供仿真和上板联调使用，真机运动尚待验证。

## 第二轮训练结果

加入双脚固定的逆运动学下蹲参考和方向一致的转向奖励后，256 个环境训练 240 轮。下表为最终 `model_239.pt` 的两组随机初始姿态数据，每组每项 12 次。通过标准与首轮相同，转向通过标准衡量转向方向、最小角度和位移。

| 指令 | 通过合计 | 实测中位数（第一组 / 第二组） |
|---|---:|---|
| 站定 | 24/24 | 平移 0.1 / 0.2 cm |
| 左转 | 24/24 | +291.1° / +318.6°，平移 4.0 / 2.5 cm |
| 右转 | 23/24 | −259.9° / −261.6°，平移 11.3 / 10.6 cm |
| 双脚下蹲 | 24/24 | 躯干降 18.6 / 18.8 mm |
| 起身 | 24/24 | 回站后高度误差 2.1 / 2.2 mm |

左右转按 ±0.6 rad/s 持续 5 秒，目标转角约 172°。策略已能转向，角速度跟踪仍明显过量，右转有一次平移超过 15 cm。最新回放为 `posture_guided_239.mp4`，两组数值见 `eval_guided_final.json` 与 `eval_guided_239_second_seed.json`。输出为 `guided_239_sim.onnx` 与 `guided_239_sim.npz`。ONNX 和 PyTorch 最大绝对误差 4.77×10⁻⁷，板端同源 C++ 代码在 PC 上完成全部 64 组样例对拍，最大绝对误差 1.20×10⁻⁶。
