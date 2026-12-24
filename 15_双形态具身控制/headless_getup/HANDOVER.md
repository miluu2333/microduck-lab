# MicroDuck 无头十轴起身 · 开发交接文档

更新时间：2026-12-24 23:10（北京时间）  
交接范围：无头十轴（头颈四轴已拆）HD1910M 的起身策略、R6 后架/电池模型、仿真训练环境，以及实机侧的舵机编号和零位标定资料。  
仓库：<https://github.com/miluu2333/microduck-lab>（本地 clone：`D:\资料\microduck-lab`）

> **先看结论**：这条链路已经能训练、原生评估、导出 ONNX，模型也已经把 R6 背板和 3S 电池加进去；但当前策略**远没有学会任意姿态起身**，没有上实机。当前候选模型在 20 个原生初态里只通过 6 个，在 200 个自然倾倒角度初态里通过 26 个（13%）。接手后按第 4 节继续训练/评估，按第 5 节做标定，按第 6 节编号和上传。**任何时候不要把候选 ONNX 直接下发给实机。**

---

## 1. 当前状态（交接基线）

| 项目 | 当前情况 |
|---|---|
| 机器人 | MicroDuck，头颈四轴和头部已拆除，剩双腿十颗 HD1910M。观测仍为原板端 61 维，策略输出 10 个腿目标偏移；ONNX 导出时补四个严格为 0 的头槽成 14 输出。 |
| 当前仿真模型 | `12_复刻参考/microduck-replica/software/training/src/mjlab_microduck/robot/microduck/robot_headless_allcollisions.xml`。上游全碰撞无头核心，加上 R6 `Flat.stl` 背板、`Pack.stl` 电池网格。 |
| 模型质量 | **585.7648 g**；躯干 327.673 g，腿约 258.09 g。组成见 `model_build.json`。电池 147 g 是规格书标称、背板 20.47 g 是实心 PLA 体积估算、四套 M3 紧固件 12.96 g 是网格体积 × 黄铜/钢密度估算。**这三项都没有逐件实称。** |
| 训练任务 | `Mjlab-HeadlessGetUp-Flat-MicroDuck-HD1910`，定义在 `12_复刻参考/microduck-replica/software/training/src/mjlab_microduck/tasks/`。 |
| 当前候选 | 第 2600 轮检查点 `model_2600.pt`；ONNX 为 `artifacts/headless_getup_r6_2600.onnx`。 |
| 当前结果 | 原生 20 初态 **6/20**；自然落地角度扫描 **26/200（13.0%）**。详见第 4.6 节和 `README.md`。 |
| 训练执行情况 | R6 模型上从第 2500 轮权重复训到日志第 2809 轮，按 100 轮存盘（最后完整存盘为 `model_2800.pt`）。2500、2600、2700、2800 轮的 20 初态原生测试都为 6/20，因此停了低占用训练，选 2600 轮作候选。 |
| 实机状态 | 舵机编号 10/10、零位居中 10/10 已完成；`ground_policy.py` 曾在旧 `guided_239_sim.npz` 上做推理负载测试，约 9 分 30 秒时因 IMU 时间戳异常中止，未通过完整 10 分钟验收。**当前新策略没有在实机运行过。** |
| 重要旧数据 | 2026-12-24 16:38–19:12 的训练、视频、角度扫描是在旧的 552.3 g 近似模型上做的，**已作废**。不要把 `reports/demo_ck2300.*` 当当前结果用。 |

当前候选的通过/失败（原生 MuJoCo 4.0.1 + BAM-HD1910，每初态 8 s，末 2 s 持续满足高度/倾角/速度条件才算成功）：

- 通过：站立保持（`stand_nominal`、`stand_tilt8`）、深蹲 `crouch`、俯卧 `face_down`、随机前倾 43.1° `random_06`、随机前倾 35.2° `random_09`。
- 坐姿 `sit`：最后已直立，高度 80.0 mm、倾角 2.5°，但未过 85 mm 高度门槛，所以**计失败**。
- 仰躺 `face_up`、左/右侧躺 `side_left`/`side_right`：失败。
- 其余随机初态失败。

所以当前只能交付“可继续开发的候选”，不能写成“任意倒地自动起身已完成”。

---

## 2. 目录地图

工作根目录：`D:\资料\MicroDuck`（**不是 git 仓库**；不要在这个目录 `git init` 后把整棵资料树提交）。本任务的活跃目录：

`D:\资料\MicroDuck\15_双形态具身控制\headless_getup`

| 路径（相对 `headless_getup`） | 作用 |
|---|---|
| `README.md` | 详细实验记录、R6 结果、命令和局限；先读它再读本文件的其余部分。 |
| `HANDOVER.md` | 本文件。 |
| `INTERFACE.md` | 61 维观测/14 槽动作和板端 `ground_policy.py` 的逐槽对接。 |
| `build_model.py` / `model_build.json` | 从上游模型构建无头十轴 XML，改躯干质量/惯量/质心，加入 R6 背板和电池网格；JSON 是逐件质量台账。 |
| `launch.py` | 训练 CLI 包装；把本地复刻训练源码插到 `sys.path`，Windows 下不需要 WSL。 |
| `make_warmstart.py` | 从旧 14 轴 `guided_239` PPO 权重拷贝腿层并做站立偏置对齐；历史热启动工具。 |
| `dump_policy_npz.py` | 从 `.pt` 检查点导出 numpy 权重供原生验证用。 |
| `eval_policy.py` | GPU 并行环境的策略评估（训练配置里的 warp 环境）。 |
| `verify_native.py` | 独立原生 MuJoCo 4.0.1 + BAM 的 20 初态验收（NPZ 或 ONNX 均可）。 |
| `verify_angle_sweep.py` | 任意朝向自然释放扫描（默认 13×8 网格 + 96 个均匀 SO(3)，先落地再跑策略）。 |
| `export_onnx.py` | 导出 61→14 ONNX（补 4 个头零槽），烘焙归一化，自检。 |
| `render_demo.py` | 用原生物理离屏渲染 MP4/GIF/海报（R6 新模型带背板和电池网格）。 |
| `artifacts/` | 当前 R6 候选 ONNX 和导出校验 JSON。 |
| `reports/` | R6 演示 MP4/GIF/海报；`reports/README.md` 标明旧演示已作废。 |
| `environment/` | 三个本机 Python 环境的 `pip freeze` 清单。 |
| `runs/` | 历史训练输出、检查点、原生评估 JSON、演示渲染中间文件；体积大，通常不进 GitHub。 |
| `runs/main_v1/logs/rsl_rl/microduck_headless_getup/2026-12-24_19-28-45_main_v9_r6/` | **当前 R6 训练目录**：`model_2500.pt` 到 `model_2800.pt`、`params/agent.yaml`、`params/env.yaml`。 |
| `runs/ck_r6_2600.npz` | `model_2600.pt` 的 numpy 权重（原生验证用）。 |
| `runs/native_r6_2600.json` / `runs/native_r6_2600_onnx.json` / `runs/angle_sweep_r6_2600.json` | 当前候选评估结果。 |

本机仿真源码（需要一起交接）：

- 训练源码：`D:\资料\MicroDuck\12_复刻参考\microduck-replica\software\training\src\mjlab_microduck`
  - 自定义任务：`tasks/headless_mdp.py`（重置姿态、站姿、奖励/课程辅助）、`tasks/microduck_headless_getup_env_cfg.py`（任务配置）、`tasks/microduck_hd1910_env_cfg.py`、`tasks/__init__.py`（注册）。
  - 机器人常量：`robot/microduck_constants.py`（HD1910M / BAM 相关；为兼容本机 PyPI BAM，删去了不支持的 `vin_drop_gain_range` 参数）。
  - 模型和网格：`robot/microduck/robot_headless_allcollisions.xml`、`robot/microduck/assets/r6_meshes/r6_backplate.stl`、`r6_battery.stl`，以及 XML 引用的其他上游网格。
- 原始来源：`D:\资料\MicroDuck\01_官方仓库\microduck_rl`、`D:\资料\MicroDuck\12_复刻参考\microduck-replica`。
- R6 机械来源：`D:\资料\MicroDuck\06_MaixCAM\hardware\背部装配-FreeCAD\FT-20261216\3S-Flat-R6\`
  - 背板：`CAD/Flat.stl`（实体体积 16.51 cm³）
  - 电池：`Visual/Pack.stl`（77×34×30 mm 级，CAD 中心约 (−51.3, 0, 125) mm，躯干坐标 z=5 mm）
  - M3 紧固件：`Visual/PostL1.stl`、`ScrewRearL1.stl`、`NutBodyL1.stl`、`OuterWasherL1.stl` 等左右各两套。
- 零位支架：`D:\资料\MicroDuck\05_打印件\零位标定支架_lxm\README.md`。
- 实机/板端脚本：`D:\资料\2026-12-23\EasyDuck-UART1\clock-study\`；本地只读标定台：`D:\资料\2026-12-23\EasyDuck-Local\`。
- 本地 GPU/CPU 环境见第 3 节。

GitHub 归档仓库：`D:\资料\microduck-lab`（`origin` = `https://github.com/miluu2333/microduck-lab.git`，`main`）。它是**资料归档**，不是完整可运行工程；大环境、原始数据、所有中间权重按仓库说明留在原电脑。本次新增的入口在 `15_双形态具身控制/headless_getup/`。

---

## 3. 本地环境（照抄即可用，不要重装）

本机为 Windows 11 / PowerShell，NVIDIA GeForce RTX 3070 Laptop 8 GB（驱动 560.94）。所有运行都是本机，不需要 WSL。

| 环境 | 路径 | 关键内容 |
|---|---|---|
| GPU 训练环境 | `D:\mjlabwin`（Python 3.12.10） | torch 2.9.1+cu126（CUDA 12.6）、warp-lang 1.12.0、MuJoCo 4.0.1、mujoco-warp 3.8.1、mjlab 1.3.0、rsl-rl-lib 5.0.1、onnx 1.23.2、onnxruntime 1.32.0、trimesh 5.2.2、imageio 2.38.2、Pillow 13.0.0、tensorboard 2.21.0。`bam` 模块直接位于 `Lib\site-packages\bam`，没有发行版版本元数据；不要随意升级。目录约 8.8 GB。 |
| GPU 启动器（低占用） | `D:\资料\MicroDuck\07_本地仿真\GPU_3070\quiet3070.cmd` | 本机续训/渲染/导出用这个。它把进程限制为 2 个逻辑核、`BelowNormal` 优先级、GPU 低调度优先级、`torch.cuda.set_per_process_memory_fraction(0.25)`，并给 warp 启动加节流；512 env 实测约 2300–3000 steps/s。 |
| GPU 启动器（满负载） | 同目录 `python3070.cmd` | 之前占满机器的入口，**不要在别人还在用电脑时用**。要提速先和物主确认。 |
| 原生 CPU 验证环境 | `D:\资料\MicroDuck\07_本地仿真\.venv312\Scripts\python.exe`（Python 3.12.10，约 0.2 GB） | MuJoCo 4.0.1、numpy 2.5.5、onnxruntime 1.32.0、pyserial 3.5；适合 `verify_native.py`、`verify_angle_sweep.py`、`build_model.py` 的物理侧工作（`build_model.py` 现在需要 trimesh，改用 GPU 环境的 Python 运行）。 |
| 系统 Python | `C:\Users\LEGION\AppData\Local\Programs\Python\Python312\python.exe` | 有 paramiko、pyserial、mujoco、torch 2.15.0+cpu、numpy；`EasyDuck-UART1` 的 SSH/串口台架脚本用它。 |
| 板端 | MaixCAM Pro，主机名 `maixcam-d8d0` | SSH 默认 IP `192.168.137.205`，root 密码运行时交互输入、不落盘；`easyduck.py` 固定了主机指纹并检查板型/UART1 时钟。 |

- 三个环境的包清单在本目录 `environment/`：`gpu_win_py312_freeze.txt`、`native_cpu_venv312_freeze.txt`、`system_python_freeze.txt`。它们是记录，不是一键安装脚本；新电脑重建时优先复制整目录到**相同路径**，再按清单补包。GPU 环境若重建，torch 要装 cu126 对应版本，不能只从 PyPI 拿 CPU 轮子。
- **不要上传/提交** `D:\mjlabwin`、`.venv312`、`site-packages`、`__pycache__`、渲染缓存和大 `runs/`；它们体积大、与路径绑定，放原电脑或外置盘。GitHub 只放代码/文档/ONNX/少量证据和环境清单。
- 临时缓存路径：`runs/main_v1/__pycache__`、`MUJOCO_LOG.TXT`、`runs_smoke*`、`runs_bench*` 都是可删缓存/试验，不是交付物。
- 终端打印中文可先设置：

```powershell
$env:PYTHONIOENCODING='utf-8'
[Console]::OutputEncoding=[Text.Encoding]::UTF8
```

---

## 4. 怎么训练

### 4.1 先理解任务契约（不要改坏）

- 观测 61 维：`3 gyro + 3 gravity + 14 joint_pos + 14 joint_vel + 14 last_action + 13 command`；头相关关节/动作槽保持 0，command 全零（站立/起身任务不用头、body 指令）。
- Actor 真输出 **10** 个腿目标；ONNX 导出时补 4 个零头槽成 14。动作相对 HOME，`action_scale≈1`，50 Hz 控制、200 Hz 物理、每回合 8 s。
- HOME10：`[0, -0.0873, -0.4579, -0.0049, 0.4530, 0, 0.0873, 0.4579, 0.0049, -0.4530]`。当前平衡站姿是相对 HOME 的两腿 `hip_pitch ±0.4, ankle ∓0.4`（左 +/−，右镜像）；高度目标约 0.1095 m。
- `headless_mdp.py` 的重置模式：standing / sitting / crouch / face_down / face_up / side / random（含倾斜角课程）。`microduck_headless_getup_env_cfg.py` 定义了从站立、坐、深蹲到仰/侧/随机倾角的混合课程和奖励。
- 不要恢复头颈关节、不要删除 command 槽、不要把动作改成 10 通道输入给板端；`INTERFACE.md` 有逐槽说明。

### 4.2 先做一次 16-env 冒烟（不训练正式模型）

```powershell
$base = 'D:\资料\MicroDuck\15_双形态具身控制\headless_getup'
$gpu  = 'D:\资料\MicroDuck\07_本地仿真\GPU_3070\quiet3070.cmd'
$cpu  = 'D:\资料\MicroDuck\07_本地仿真\.venv312\Scripts\python.exe'
Set-Location "$base\runs\main_v1"

& $gpu "$base\launch.py" train Mjlab-HeadlessGetUp-Flat-MicroDuck-HD1910 `
  --env.scene.num-envs 16 --agent.max-iterations 2 --agent.logger tensorboard `
  --agent.run-name r6_smoke_20261225 *> "$base\runs\main_v1\r6_smoke_new.log"
Select-String -Path "$base\runs\main_v1\r6_smoke_new.log" -Pattern 'Learning iteration|Active Action Terms|nan_state|Mean reward' | Select-Object -Last 12
```

只有同时看到 **`Active Action Terms (shape: 10)`**、`nan_state False`、退出码 0，才继续正式训练。首轮可能编译 warp kernel 较慢，属正常。

### 4.3 低占用续训（本机推荐）

工作目录必须是 `headless_getup\runs\main_v1`，因为 `--agent.load-run` 是相对当前工作目录下 `logs\rsl_rl\microduck_headless_getup\` 的文件夹名。

```powershell
Set-Location "$base\runs\main_v1"

& $gpu "$base\launch.py" train Mjlab-HeadlessGetUp-Flat-MicroDuck-HD1910 `
  --env.scene.num-envs 512 --agent.max-iterations 500 --agent.logger tensorboard `
  --agent.resume True --agent.load-run 2026-12-24_19-28-45_main_v9_r6 `
  --agent.load-checkpoint model_2800.pt --agent.run-name main_v10
```

要点：

- `--agent.max-iterations` 在 `resume` 时是**新增迭代数**，不是总迭代上限：`load model_2800` 加 500 会跑到 3300。想跑满 3000 轮，可把 500 改成 200 或从更早检查点接。这个坑来自 rsl-rl 的 `total = start_it + num`。
- 续训输出按 100 轮存 `model_<iter>.pt`；本次 `2500→2809` 的日志在 `runs\main_v1\train_v9_r6_quiet.log`，完整参数在训练目录的 `params/env.yaml`、`params/agent.yaml`。
- 实际运行中只看日志里的 `Learning iteration`、`Steps per second`、`Mean reward`、`Episode_Reward/...` 以及 `nan_state`；不要被 `Metrics/twist/...` 的无效零指令误差误导（策略不学行走）。
- 如果 512 env 下想更省资源，减少 `--env.scene.num-envs`；不要把 `quiet3070` 下的 env 数往 1024 以上加，显存上限 25% 很可能 OOM 或让系统卡顿。需要停训练时先找 PID，再停 Python 进程（不要停错其他 Python 任务）。
- 从零训练可省略 `--resume/--load-run/--load-checkpoint`；`make_warmstart.py` 是旧 14 轴策略的站立热启动工具，仅在你想重建 `parent_warm` 时使用。

### 4.4 改模型/奖励后必须重做这些步骤

1. 改质量、几何或关节拓扑：先运行 `build_model.py`，看 `model_build.json` 的 `total_mass_g`、`trunk_mass_g`、`trunk_com_m`、`trunk_inertia`、`r6_geoms`。
2. 用原生 `verify_native.py` 先测站立保持；如果平衡站姿变了，先修 `STAND_Z`、`STAND_TARGET_OVERRIDES` 和奖励/重置，不要直接拿旧 checkpoint 当结果。
3. 之后至少做 16 env、2 iter 冒烟，再跑正式训练。
4. 旧检查点只用于初始化权重，不代表新模型已通过验收；旧模型上的结果文件不要覆盖或当成新结果引用。

### 4.5 常用评估和导出命令（在 `$base` 下）

```powershell
# 1) .pt -> numpy 权重（原生验算用）
$runDir = "$base\runs\main_v1\logs\rsl_rl\microduck_headless_getup\2026-12-24_19-28-45_main_v9_r6"
& $gpu "$base\dump_policy_npz.py" "$runDir\model_2600.pt" "$base\runs\ck_r6_2600.npz"

# 2) 原生 MuJoCo + BAM 20 初态（默认 500 控制步；本次结果用 400 = 8 s）
& $cpu -B "$base\verify_native.py" --policy "$base\runs\ck_r6_2600.npz" `
  --out "$base\runs\native_r6_2600.json" --steps 400

# 3) 任意朝向自然落地扫描（200 初态：13×8 倾角/方向网格 + 96 个均匀 SO(3)）
& $cpu -B "$base\verify_angle_sweep.py" --policy "$base\runs\ck_r6_2600.npz" `
  --out "$base\runs\angle_sweep_r6_2600.json"

# 4) 导出 61→14 ONNX（头槽 0；归一化烘焙）并检查
& $gpu "$base\export_onnx.py" --checkpoint "$runDir\model_2600.pt" `
  --out "$base\artifacts\headless_getup_r6_2600.onnx"
& $cpu -B "$base\verify_native.py" --onnx "$base\artifacts\headless_getup_r6_2600.onnx" `
  --out "$base\runs\native_r6_2600_onnx.json" --steps 400

# 5) 渲染演示（使用原生物理，不是训练画面的截图）
& $gpu "$base\render_demo.py" --policy "$base\runs\ck_r6_2600.npz" `
  --out-mp4 "$base\reports\demo_r6_2600.mp4" --out-poster "$base\reports\demo_r6_2600_poster.png" `
  --out-gif "$base\reports\demo_r6_2600.gif"
```

- 验收门槛写在 `verify_native.py`：最后 100 个控制步（2 s）都满足 `z ≥ 0.085 m`、倾角 `≤ 20°`、躯干线速度 `≤ 0.15 m/s`、角速度 `≤ 1.5 rad/s` 才算成功。坐姿停在 80 mm 时不算成功。
- `verify_angle_sweep.py` 是“从 0.16 m 处释放、被动落地 0.8 s、再跑策略 8 s”的 200 次扫描；它把落地后姿态按躯干重力方向分成直立/俯卧/仰面/左侧/右侧。2026-12-24 的 ck2600 结果：总 26/200；直立 3/3，俯卧 21/41，仰面 0/63，左侧 0/45，右侧 2/48。这是有限样本，不是连续角度的数学证明。
- GPU 评估用 `eval_policy.py --checkpoint <pt> --num-envs 128 --steps 400 --out ...`，会占用 GPU；运行前先看有没有训练在跑。
- `export_onnx.py` 会同时生成同名 `.json`（SHA-256、最大绝对误差、source checkpoint、metadata）；当前 R6 ONNX 的最大绝对误差 `1.76e-5`，头四槽输出 `0.0`。每次导出重新看这些值。

### 4.6 当前 R6 结果（便于交接对账）

- 模型：`model_2600.pt`，ONNX `artifacts/headless_getup_r6_2600.onnx`（794,384 bytes，SHA-256 `620a21895e53dcb5347a29aa692ee97a000e14bb3f878bf25ab72f3f31d0b2f4`）；checkpoint SHA-256 `58c2c832c08b69288567de6c031973b3ea170fcd032de2863934d425be23a5c1`。
- 20 初态：`runs/native_r6_2600.json` → 6/20；ONNX 复盘 `runs/native_r6_2600_onnx.json` → 6/20。通过项见第 1 节。
- 角度扫描：`runs/angle_sweep_r6_2600.json` → 26/200（13.0%）；网格部分 12/104，均匀 SO(3) 部分 14/96。
- 演示：`reports/demo_r6_2600.mp4` / `.gif` / `_poster.png`（青色为 R6 背板、橙色为电池）。`reports/demo_ck2300.*` 是已作废的 552.3 g 近似模型演示。

---

## 5. 怎么标定

实机目录：`D:\资料\2026-12-23\EasyDuck-UART1\clock-study`  
板端只读标定台：`D:\资料\2026-12-23\EasyDuck-Local`（`使用说明.md`）。它**只读**，不要用它写中位。

### 5.1 机械零位居中（已做，10/10）

状态：2026-12-23 21:57–22:00 用 `calibrate_zero.py` + `leg_center.py` 完成十颗的零位偏置写入，随后读回全部为 2048。  
证据：`clock-study\logs\jig_zero_20261223_215754\before.json`、`after.json` 和带 `center_ok=<id>` 的日志。

| 舵机 ID | 写入前位置 | 写入后位置 |
|---:|---:|---:|
| 10 | 53 | 2048 |
| 11 | 179 | 2048 |
| 12 | 3435 | 2048 |
| 13 | 2700 | 2048 |
| 14 | 3212 | 2048 |
| 20 | 3948 | 2048 |
| 21 | 3943 | 2048 |
| 22 | 2092 | 2048 |
| 23 | 3194 | 2048 |
| 24 | 148 | 2048 |

注意：较早的 `双腿编号实测.md` 最后更新时写的是“实物标定 0/10”，那是 21:57 之前的旧状态；以 `logs/jig_zero_20261223_215754/after.json` 为准。`calibrate_zero.py` 校验了 `center_ok=<id>`、`after` 在 2048±16，并且非 offset 参数和增益不变。

**这一步只是编码器零位居中，不等于方向、关节限位、站立姿态或 IMU 已校准。** 不要把它当成 HOME：HOME 是控制用的站立参考角度。

如果以后要重做（例如换了舵机、拆过舵盘/齿轮，或机械零位被改动）：

1. **断电、托稳机身**，按零位支架说明把机器人装到机械零位夹具；确认不会卡住运动关节。零位支架资料：`D:\资料\MicroDuck\05_打印件\零位标定支架_lxm\README.md`。当前标定脚本假设舵机已正确安装在该机械零位；如果只是随机摆一个姿势写 offset，得到的是错误的零位。
2. 给舵机供电但**不要有动作任务占用 UART1**。默认板子 IP `192.168.137.205`（变了就用 `--host` 改）。root 密码运行时输入，不保存。
3. 在 `clock-study` 目录先做只读备份，再写入（PowerShell here-string 调用系统 `python`）：

```powershell
Set-Location 'D:\资料\2026-12-23\EasyDuck-UART1\clock-study'
# 先 staging 板端目录（dry 不驱动舵机）
python ..\easyduck.py dry --host 192.168.137.205

@'
import easyduck as link, calibrate_zero as cz
host = '192.168.137.205'
with link.connect(host) as c:
    cz.calibrate(c, write=False)          # 只备份+预检，不写
    input('确认已在机械零位、供电正常、可立即断电后回车...')
    cz.calibrate(c, write=True)           # 写 offset 并逐颗读回复核
'@ | python -B -
```

   `calibrate_zero.py` 会先把 `leg_center`/`leg_center.py` 放到板端 `/tmp/easyduck_uart1_2312`，逐颗读 10 个 ID 的 `before` 快照并保存，再逐颗执行 `--center <id> <before_pos>`。输出目录为 `clock-study\logs\jig_zero_<时间戳>\`，`after.json` 应包含 10 个 ID 且都为 2048±16。脚本还在运行前后检查板型、主机指纹、UART 时钟、引脚恢复；不要绕过这些检查。
4. 写完后**断电重新上电**，只读重扫 10～14、20～24，确认每颗的锁为 1、扭矩为 0；把结果记录到 `legs_reboot.csv` / `legs_id_progress.csv`。
5. 确认没有需要时，回到 `guided_239`/当前已验收的旧程序前，先检查零点是否改变、方向是否正确。

### 5.2 舵机方向、可动范围和站立姿态

- 零位居中只保证机械零位读数 2048；**没有完成完整的“带载方向/限位/站立姿态”验收**。`ground_policy.py` 里的 HOME 和正负方向是按照官方 14 轴约定写的，板端实际腿方向和四头零槽还需要按 `INTERFACE.md` 逐项核对。
- 安全的小角度测试脚本是 `clock-study\hip_jog_safe.py` + `hip_jog_safe.c`（只针对被隔离的一颗/一个关节，小步进，带看门狗和恢复）；旧 `hip_jog.py` 已故意被禁用，**不要用**。已知的 12 月 23 日小角度/站立日志在 `clock-study\logs\hip_jog_*`、`stand_*`、`ground_stand_*`。
- 每次测试前：机身托稳/腿悬空、清除周围障碍、限流电源、手边可断电；先确认当前关节哪一颗、在什么位置，再发一个 ±3° 或 ±5° 的脉冲。观察机械方向、关节是否顶限位、发热/异响；不要以“复电位置”或“一帧回读”当 HOME。
- 当前实际经验：`ground_policy.py` 曾以旧 `guided_239_sim.npz` 在十轴上做过只读采集/推理台架测试，运行约 9 分 30 秒遇到 IMU 时间戳异常，未完成 10 分钟验收；没有做十颗真实动作或带载行走。新 R6 候选策略从未下发过实机。

### 5.3 IMU 与供电

- 本板是 QMI8658。官方工作台的原始 IMU 驱动不能直接套；`十轴PPO实测.md` 记录了 `n=260` 的计数跳跃和读取错误。`ground_policy.py` 里用 `shadow_imu.py` 等代码读和组合姿态，但**IMU 安装方向、滤波和长时间稳定性都需要先在台架复核**；不要把旧的 `04_板载IMU与麦克风评估.md` 的示例数据当实测。
- 供电：3S 电池满电 12.6 V，电调/板卡有各自的 7.4 V/5 V 降压；感觉/驱动参数按 `headless_getup` 里的 BAM 设置是 **仿真参数**。实机前读最新的 `上板前检查.md` / 硬件复核，不要用旧 2S 直供或未核实的限流值。当前交接没有授权在实机上写入配置或运行新策略。

### 5.4 仿真模型的质量/惯量“标定”（把估算换成实测）

当前质量是估算，不是称重。要改成实机测量值：

1. 用电子秤分别称：R6 背板打印件（含/不含四柱和螺钉需注记）、3S 电池本体（按规格文档为 147 g 标称，实际可能会不同）、四套 M3 铜柱/螺钉/螺母/垫圈，以及可能的线束/魔术贴。
2. 修改 `headless_getup/build_model.py`：
   - `R6_BATTERY_NOMINAL_MASS = 0.147`（第 48 行附近）改成实测 kg 数；
   - 背板目前用 `R6_PLASTIC_DENSITY = 1240.0` 乘以 `Flat.stl` 体积 16.51 cm³（实心 PLA 估算）；若得到实测质量 `m`，改为用该质量（等价于 `mesh.volume * density` 换成 `mass=m`），并注释称重日期；
   - 四套紧固件在 `_R6_HARDWARE` 用网格体积 × 黄铜 8500 / 钢 7850 kg/m³ 计算；如果有实称，按同样方式替换。
   - 质量不是唯一要改的：几何重心和惯量由网格质心计算；若实际有引线/胶带/胶壳等，需按实际位置增加或折算。**不要只改总质量而保留旧的 CoM/惯量。**
3. 重新构建并用 `model_build.json` 检查：

```powershell
& $gpu -B 'D:\资料\MicroDuck\15_双形态具身控制\headless_getup\build_model.py'
Get-Content 'D:\资料\MicroDuck\15_双形态具身控制\headless_getup\model_build.json' -Encoding UTF8 | Select-Object -First 80
```

   `model_build.json` 应更新 `checks.total_mass_g`、`trunk_mass_g`、`trunk_com_m`、`trunk_inertia` 和 `r6_components`。目前没有实称数据，因此不要声称仿真已等于实机。
4. 质量变化后必须重新测平衡站姿，重跑原生 20 初态和角度扫描，并重新训练（见第 4 节）。旧的 `weights_template.json`（在 `15_双形态具身控制\physics\ft_fit\`）是旧布局的称重模板，不是当前 R6 的自动输入；不要直接把数字填进去就以为完成标定。

---

## 6. 怎么编号、版本号和上传 GitHub

### 6.1 舵机 ID 编号（实机）

规则与嘉立创 EasyDuck 官方一致：机器人自身左侧对应 20–24，右侧 10–14。每颗舵机出厂通常都是 ID 1，所以多个未编号舵机同时接上会冲突。

| 关节 | 右腿 ID | 左腿 ID |
|---|---:|---:|
| hip_yaw 髋转向 | 10 | 20 |
| hip_roll 髋侧摆 | 11 | 21 |
| hip_pitch 髋前后 | 12 | 22 |
| knee 膝 | 13 | 23 |
| ankle 踝 | 14 | 24 |

目前 10 颗都已编号、复电确认 10/10。资料：`双腿编号实测.md`、`legs_id_progress.csv`、`legs_reboot.csv` 以及原始日志 `logs/j*a_*.log`。

以后换舵机/新增舵机时按以下顺序：

1. **断电**，每次只把一颗未编号（地址 1）舵机接到对应关节；已编号的舵机可以保留，但要保证没有第二个 ID1。目标 ID 必须空闲（例如 10–14、20–24 中缺的那一颗）。
2. 先用只读扫描确认总线只有预期的一颗 ID1 和已编号集合；读型号、锁状态、扭矩=0。可以先用 `legs_discover.py`/`legs_line.py` 的只读模式，或官方 EasyDuck 网页工作台。
3. 单颗、逐次编号：本项目验证过的板端入口是 `clock-study/leg_label.py`（与同目录 `leg_label` 二进制，需放在板端 `/tmp/easyduck_uart1_2312`），流程依次是 `--preflight <target>`（只读预检）→ 人工确认只有该颗未编号舵机后 `--confirmed-one <target>`（解锁→写新 ID→回锁；不广播、不发动作）→ `--verify-new <target>`。每一次只对一颗做，看到异常先断电，不要连写第二颗。板端时钟/引脚由脚本保存和恢复，不要在 UART1 被其他程序占用时运行。
4. 全部接回、断电再上电，扫描 0–253 应恰好出现 10–14 和 20–24，10 颗 `lock=1, torque=0, status=0`。把每颗目标、写入后位置、电压/温度、原始日志名记到 `legs_id_progress.csv`；用 `legs_audit.py` 离线审计。最后重新做第 5.1 节零位居中（换舵机后必须重做）。
5. 官方参考：[ID 分配](https://openkits-wiki.easyeda.com/zh-hans/tspi-rk3566/project-case/microduck/id-assignment.html)、[关节标定](https://openkits-wiki.easyeda.com/zh-hans/tspi-rk3566/project-case/microduck/steering-configuration.html)、[姿态标定](https://openkits-wiki.easyeda.com/zh-hans/tspi-rk3566/project-case/microduck/pose-configuration.html)。本地 `EasyDuck-Local` 是只读演练/查看工具，不是写入工具。

### 6.2 策略/模型的版本号（建议从当前起执行）

给模型文件和 Git tag 同一套编号，避免以后只看到 `model_2600.pt` 不知道是哪一版：

```
<平台>-<形态>-v<major>.<minor>.<patch>
例：hd10-r6-v0.1.0   （无头十轴 + R6 背板/电池仿真模型，候选）
```

- **major**：观测/动作契约、机器人拓扑、可部署接口发生变化（例如恢复头颈、改 61 维或动作槽）。破坏接口时不要复用旧编号。
- **minor**：任务/奖励/课程或模型物理参数变化（例如换成实称质量、换背板/电池、增加侧滚后仰技能）。
- **patch**：同一配置下继续训练、换种子、修复日志/导出/文档等，不改变接口和任务。
- **v1.0.0 门槛**：20 初态和任意落地角度扫描达到明确的高覆盖率（例如 20/20 且全部角度分层接近通过），并且有实机受控验收记录。**现在不能打 v1.0.0。**
- 当前候选记作 `hd10-r6-v0.1.0`（iteration 2600）。原始 rsl-rl 存盘仍保持 `model_<iter>.pt`（不要重命名 checkpoint 内文件，以免 resume 路径混乱）；发布目录/资产用：

```
hd10-r6-v0.1.0_iter2600.onnx
hd10-r6-v0.1.0_checkpoint.pt
hd10-r6-v0.1.0_manifest.json      # 质量、接口、来源、SHA-256、已知失败
hd10-r6-v0.1.0_eval_native20.json
hd10-r6-v0.1.0_eval_angle200.json
hd10-r6-v0.1.0_demo.gif / poster.png
```

本次实际文件映射：`headless_getup_r6_2600.onnx` = `hd10-r6-v0.1.0_iter2600.onnx`；`runs/ck_r6_2600.npz`、`model_2600.pt` 是该候选权重。发布前在 `manifest` 写明：总质量 585.76 g（未实称）、20 初态 6/20、角度扫描 26/200、仅仿真、未上机。

Git tag 用 `git tag -a hd10-r6-v0.1.0 -m "..."`，标题清楚写“仿真候选，未上机”。只在文件校验通过、结果有记录时打 tag。大文件不要硬塞进 git 历史：ONNX 很小（<1 MB）可放代码/Release；`.pt` 4.7 MB 可随 Release；视频/大包放 Release 或原电脑。仓库已有 `.gitignore`（`*.mp4`、`*.log`、`*.zip`、`.venv*/` 等被忽略）；不要为了上传大量日志/环境去改写或强制绕过规则。

### 6.3 上传到 GitHub（`microduck-lab`）

本机已有：

- 仓库 clone：`D:\资料\microduck-lab`，`origin=https://github.com/miluu2333/microduck-lab.git`，分支 `main`。
- 2026-12-24 交接前的 HEAD：`2f71381`（`补全机背与双传感器头部的 FreeCAD 总装、STEP 零件和装配图`）。git 全局身份：`miluu2333 <miluu2333@users.noreply.github.com>`。本机有 GitHub HTTPS 凭据（Windows Credential Manager），但凭据内容不要复制到文档/仓库里。
- `D:\资料\MicroDuck` 本身不是 git 仓库；不要在此执行 git add 整个目录。GitHub 归档只包含 `15_双形态具身控制/headless_getup/` 这份交接快照，不包含 `D:\mjlabwin`、`.venv312`、原始 `runs/`、视频和外部第三方模型。

以后更新（先拉取、拷入改动、核对 diff、提交、推送）：

```powershell
Set-Location 'D:\资料\microduck-lab'
git pull --ff-only
# 把更新后的 15_双形态具身控制/headless_getup/ 拷进来（不含 runs、venv、*.log、*.mp4）
git status --short
git diff --stat
git add '15_双形态具身控制/headless_getup'
git commit -m "更新无头十轴起身候选 hd10-r6-v0.1.0：模型/训练/标定交接与评估"
git push origin main
# 达到版本条件后（当前仅候选，不要先打正式 tag）：
# git tag -a hd10-r6-v0.1.0 -m "仿真候选，未上机；20初态6/20，角度扫描26/200"
# git push origin hd10-r6-v0.1.0
```

- 若把仓库换到别的机器/新的 GitHub 仓库：用 GitHub 网页或 `gh`（本机目前未安装 `gh`）创建空仓库；然后 `git remote add origin <URL>` 或修改 origin，再 `git push -u origin main --follow-tags`。HTTPS 认证用 Git Credential Manager/浏览器授权，不要用明文 token 写进脚本。若本机访问 GitHub 需要代理，当前 git 全局配置有 `http.https://github.com.proxy=http://127.0.0.1:7890`，确认代理在运行。
- GitHub Release（附件放 ONNX、checkpoint、manifest、评估 JSON、GIF/PNG）：在网页 Releases → “Draft a new release” → tag `hd10-r6-v0.1.0` → 上传附件 → 正文写清已知失败项和版本门槛。仓库没有配置 `gh` 时直接走网页即可。不要上传实机 SSH 密码、个人日志或别人许可不明的第三方 ONNX（`external/` 里的 HuggingFace 策略不在本仓库分发范围）。
- 本次交接文档/快照由 agent 于 2026-12-24 晚加入 `microduck-lab` 的 `15_双形态具身控制/headless_getup/`，以远端最新提交为准；上传时 `.mp4` 因仓库 `.gitignore` 被忽略，GitHub 用 GIF+PNG 演示，原 MP4 留在本机 `reports/demo_r6_2600.mp4`。
- 2026-12-24 快照包含：本目录的文档和脚本、`environment/*.txt`、`artifacts/headless_getup_r6_2600.onnx/.json`、`artifacts/model_2600.pt`（第 2600 轮原始 checkpoint）、`artifacts/ck_r6_2600.npz`、`reports/demo_r6_2600.gif` 和海报、`runs/native_r6_2600*.json`、`runs/angle_sweep_r6_2600.json`，以及 `training_overlay/`。`training_overlay/` 只是相对本机 `12_复刻参考/microduck-replica/software/training/src/mjlab_microduck/` 的改动片段（自定义任务、`robot_headless_allcollisions.xml`、R6 两片网格等），**不能单独运行**；完整可训练源码、完整 `runs/`、MP4 和两个 Python 环境仍在原电脑，需按第 3 节/第 6.4 节交接。历史 `demo_ck2300.*`、`external/` 第三方模型、`runs_smoke*` 和训练日志不放进 Git 仓库。

### 6.4 给对方的最小文件清单（不想整盘拷时）

必须给：

- 本目录（含 `README.md`、`HANDOVER.md`、脚本、`artifacts/headless_getup_r6_2600.*`、`reports/demo_r6_2600.{mp4,gif}` 和海报、`environment/*.txt`、当前 `runs/ck_r6_2600.npz`、三个当前评估 JSON、`model_build.json`）。
- 完整可训练源码：`D:\资料\MicroDuck\12_复刻参考\microduck-replica\software\training\src\mjlab_microduck`（至少第 2 节列出的自定义文件 + 整个 `robot/microduck/assets`，否则 XML 引用的网格会缺）；以及官方仓库 `01_官方仓库\microduck_rl`。
- 本机 GPU 环境 `D:\mjlabwin` 和 `.venv312`（整目录磁盘拷贝，或按 freeze 文件在新机器重建到相同路径）。
- 机械/标定资料：`06_MaixCAM\hardware\背部装配-FreeCAD\FT-20261216\3S-Flat-R6\`、`05_打印件\零位标定支架_lxm\`、`D:\资料\2026-12-23\EasyDuck-UART1\`（包含 `logs\jig_zero_20261223_215754\`）和 `EasyDuck-Local\`。
- 实机访问：板子 SSH root 密码、Wi-Fi/热点 SSID 与密码另走安全渠道；不要写入仓库。当前 `microduck-lab` 已包含部分机械/电子历史，但**不能替代**本机完整训练源码和运行环境。

---

## 7. 接手后建议的优先级

1. **先复测基线**：用本机 GPU 环境确认冒烟、20 初态和角度扫描能复现（6/20、26/200）。任何不是这组数字的“成功”先查模型/检查点是否用错。
2. **称重并修正模型**：称 R6 背板打印件、电池、紧固件，按第 5.4 节更新 `build_model.py` 后重建。质量误差会直接改变起身难度和站立点。
3. **继续攻克缺失姿态**：当前失败集中在仰躺、左侧躺、右侧躺、坐姿最后一程。`microduck_headless_getup_env_cfg.py` 已有倾斜角/混合课程（需要读代码里的 `param_stages`）；不要只修 20 个初态让数字变好看，角度扫描和自然落地仍是主验收。先保持低占用 512 env、quiet3070，训练日志和检查点分 run 保存。
4. **重新训练后再走 ONNX 导出与原生复核**，每次记录 `native20`、`angle200` 和 ONNX 最大误差；通过之前不要部署实机。
5. **实机只在小角度/托稳台架做单独验证**，按第 5 节备份/恢复；目前的候选不该上真机。

## 8. 关键安全边界（必读）

- 本文档只交接仿真/资料/台架脚本；没有给本次新策略任何实机运行授权。实机试验必须由物主在场并遵守 `上板前检查.md`、`十轴PPO实测.md`、`双腿编号实测.md` 的限定。
- 不要在未确认板子身份/指纹/主机名时发串口写入；`easyduck.py` 和 `leg_center.py` 的检查不要注释掉。不要让多个程序同时占用 UART1；不要带电插拔舵机线。
- 训练前先看有没有别人启动的 `launch.py train ...` 进程；`quiet3070.cmd` 也可能仍在跑（进程名下可见 `python.exe`），不要重复启动抢 GPU。需要停止时只停本任务的 PID。
- `D:\资料\MicroDuck` 不是 git 仓库；`D:\资料\microduck-lab` 才是 GitHub 归档。不要把完整盘路径、密码、凭据放进提交。
- 如果文档路径/数据与新的实际硬件不一致，以新的称重、标定和实机验收记录为准，并把旧记录标为历史。

---

### 交接签收最小检查表

- [ ] 能打开 `D:\资料\MicroDuck\15_双形态具身控制\headless_getup\README.md` 和本文件
- [ ] 能用 `D:\mjlabwin\Scripts\python.exe` 说出 torch/warp/mjlab/mujoco 版本，能运行 16-env 冒烟
- [ ] 知道当前模型是 585.76 g 的 R6 无头模型，且背板/电池未实称
- [ ] 能复现 `native_r6_2600.json` 的 6/20 和 `angle_sweep_r6_2600.json` 的 26/200
- [ ] 知道“舵机编号 10–14/20–24”和“零位居中 10/10”的证据位置
- [ ] 知道 `hd10-r6-v0.1.0` 只是仿真候选，不是 v1.0 或实机通过
- [ ] 能从 `D:\资料\microduck-lab` 提交并推送文档/模型，不误提交环境和个人凭据
