# 本地 MuJoCo 仿真环境

使用 MaixCAM Pro 背装版时，从 [背装训练](maixcam_training/README.md) 读取模型、策略和测试数据，按 [实验流程](https://github.com/miluu2333/engineering-knowledge-base/blob/main/MicroDuck/03_文档与链接/前沿技术实验流程.md) 选择下一项。

用途：在没有真机的情况下，验证策略、验证"云端动作块 → 50 Hz 执行"的时序、
以及做 sim2real 对照。环境已经配好，开箱即用。

## 1. 目录

```
07_本地仿真/
├─ .venv312/           Python 3.12 + mujoco + BAM 执行器模型（推荐，物理和训练一致）
├─ .venv/              Python 3.13 备用（BAM 不支持 3.13，只能 --no-bam）
├─ run_policy.py       官方 scripts/infer_policy.py 的 Windows 移植（+ 轨迹 dump 钩子）
├─ record_reference.py 录参考动作库 → 09_动作库
├─ mass_sensitivity.py 质量/质心敏感性实验（改造前必做）
├─ multi_robot.py      同一场景放 N 只鸭子（多机/并行代价实测）
├─ smoke_test.py       自检：模型 + 11 个 ONNX 的 61/14 契约
├─ run.bat             一键启动（自动选环境）
├─ smoke_test.bat      一键自检
├─ MuJoCo官方包/       官方 4.0.1 桌面版（simulate.exe / mujoco_studio.exe，已校验）
├─ MuJoCo官方_Simulate.bat / MuJoCo官方_Studio.bat   官方 GUI 启动器
├─ train_wsl.bat       在 WSL2 里跑 mjlab 训练（CUDA，3070）
├─ play_wsl.bat        在 WSL2 里跑 mjlab play（viser 网页查看器）
└─ wsl_rust_check.sh   WSL 里编译 microduck（cargo check/build，带镜像配置）
```

## 2. 跑起来

### 2.0 想要"一个软件"、双击就开的那种

| 入口 | 是什么 |
|---|---|
| **`mujoco_studio.bat`** | **MuJoCo Studio**（MuJoCo 官方图形界面），浏览器里开 http://localhost:8080：场景树、拖关节、看曲线 |
| `view_model.bat` | 经典 `mujoco.viewer`，只看模型 |
| `reward_gui.bat` | 奖励调参 GUI（滑块调权重 + 一键训练） |

**（2026-11-28 更新）官方桌面版已装好**：`MuJoCo官方包\mujoco-4.0.1\`（官网 4.0.1 发布包，SHA256 已校验）。
双击 `MuJoCo官方_Simulate.bat` / `MuJoCo官方_Studio.bat`，或桌面快捷方式 `MuJoCo Simulate` / `MuJoCo Studio`。
**官方版的 Studio 原生窗口在这台机器上不崩**（pip 自带的那个之前会 Filament `Target not found`，现在可以不管 `--gfx web` 了）。

> **Studio 打不开中文路径的模型**（`ParseXML: Error opening file`，中文被编码碾成乱码）。已建英文联接
> `D:\MicroDuckSim` → `07_本地仿真`、`D:\MicroDuck` → 项目根，`MuJoCo官方_Studio.bat` 默认就加载
> `D:\MicroDuckSim\_variants\model\scene.xml`；自己拖模型也请走英文联接路径。`simulate.exe` 不受影响。
>
> **Studio 没有中文界面**（8 个启动参数里没有任何 lang/locale，资源里也没有语言包），也没有 UI 插件机制。
> 想中文：用 `mujoco_studio.bat` 的网页版 + 浏览器"翻译此页"，或看 `环境安装记录.md` 1.1 节。

> 官方发布包 `mujoco-<版本>-windows-x86_64.zip` 里有 `bin\mujoco_studio.exe` 和 `bin\simulate.exe`，解压即用。
> 地址：https://github.com/google-deepmind/mujoco/releases （官网 https://mujoco.org → Downloads）。


```powershell
cd D:\资料\MicroDuck\07_本地仿真
.\smoke_test.bat      # 先自检，全 PASS 再继续
.\run.bat             # 启动 MuJoCo 窗口 + velstand 策略
```

窗口起来后，**点一下终端窗口再按键**（键盘事件读的是终端，不是 3D 窗口）：

| 键 | 作用 |
|---|---|
| ↑ / ↓ | 前进 / 后退（速度指令） |
| ← / → | 左右平移 |
| A / E | 左转 / 右转 |
| 空格 | 速度清零（站立） |
| T | 暂停/恢复策略推理（电机保持最后目标） |
| P | 随机推一下（测抗扰） |
| R / K / L / Y | 前滚翻 / 左踢 / 右踢 / 坐下（需要对应 `--` 参数） |

## 3. 换策略

```powershell
# 坐下-站起（需要 --new-cmd-obs）
.\run.bat --sitstand "..\04_预训练策略\alpha_sitstand.onnx"

# 前滚翻 + 踢球，一次加载多个
.\run.bat --roulade "..\04_预训练策略\roulade.onnx" ^
          --kick-left "..\04_预训练策略\ball_kick_left.onnx"

# 轮滑（会换成 roller 场景）
.\run.bat --roller --walking "..\04_预训练策略\roller.onnx"
```

完整参数：`.\.venv312\Scripts\python.exe run_policy.py --help`

## 4. 为什么要两个环境

`velstand.onnx` 这类策略是在 **BAM（BAM = Better Actuator Models）** 的 XL330
电压控制 + 摩擦模型下训练的。MUJOCO 自带的 position actuator 太弱，
用 `--no-bam` 跑出来的鸭子会"蹲下去"，步态也不对（我实测躯干高度掉到 0.037 m）。

- **`.venv312`（Python 3.12）**：装了 BAM，站立时质心高度 0.115–0.125 m，和真机一致。
- **`.venv`（Python 3.13）**：BAM 声明 `requires-python <3.13`，装不上，只能 `--no-bam`。
  仅用于"能加载、能出动作"的粗验证。

### BAM 版本兼容

官方锁的是 git 分支 `mjlab_frictionloss`，但当前网络拉不动 GitHub（代理不通），
所以装的是 PyPI 的 1.0.3。两者有两处 API 差异，`run_policy.py` 里已经打了兼容补丁：

| 差异 | 官方分支 | PyPI 1.0.3 | 补丁 |
|---|---|---|---|
| 压降参数名 | `vin_drop_gain` | `vin_drop_resistance` | try/except 换名 |
| `reset()` | `reset(qpos)` | `reset()` | 调用后手动写 `q_target` |

物理含义一致（压降 ∝ 负载力矩）。要 100% 对齐训练，等网络能通时换成：

```powershell
.\.venv312\Scripts\python.exe -m pip install --force-reinstall ^
  "better-actuator-models @ git+https://github.com/Rhoban/bam.git@mjlab_frictionloss"
```

## 5. 录参考动作（模仿学习的输入）

```powershell
python record_reference.py --preset all     # 录 6 个片段，约 1.5 分钟
```

它调用 `run_policy.py` 自己的控制循环（`--dump-npz`），所以观测拼装、BAM 更新顺序、
初始姿态和官方完全一致。**别在外面复刻循环**——我试过，初始化少一步
（`set_position_targets(default_pose)`）就会让"站立"跑出 0.9 m 的位移。

### 实测到的策略边界（velstand.onnx）

| 指令 | 结果 |
|---|---|
| 前进 ≥ 0.25 m/s | 正常行走（指令 0.25 时实际约 0.08 m/s） |
| 前进 ≤ 0.22 m/s | **不动**（死区；零指令就是站立） |
| 原地转向（vx=0） | **几乎不动**，转向必须配合前进 |
| 后退 / 横移 | 该策略不支持 |

所以动作库里只有：站立、慢走、快走、左转、右转、边走边转。要后退/横移/踢球/翻滚，
得换对应策略（`--sitstand`、`--roulade` 等），而那些是**事件触发**的，
当前录制器不注入按键，需要另做。

## 6. 奖励调参 GUI（浏览器里拖滑块）

```text
双击 reward_gui.bat      → 自动打开 http://127.0.0.1:8770
```

左边是每个奖励项的滑块（权重 + 参数），改完点"开始训练"；右边是实时的训练日志
和 Mean reward 曲线（每秒刷新）。底层是 UniLab 的 `reward.<项>.weight` 等 Hydra 覆盖项。

**它能做的 / 不能做的**：

| ✅ 能 | ❌ 不能 |
|---|---|
| 调已有奖励项的权重、参数 | 新增奖励项（要写 Python 函数） |
| 一键训练、停止、看曲线 | 在这台机器上训练出可用策略（CPU，只适合小规模调参） |
| 切换 UniLab 自带任务（Go2 / G1） | **调 MicroDuck**（需要那个被截断的适配包） |

## 7. 三种"并行"不是一回事

| 方式 | 做什么 | 实测 |
|---|---|---|
| **同场景 N 只**（`multi_robot.py`） | 一次 `mj_step` 推进全部，互相能撞、能传球 | 16 只 = 94 ms/仿真秒（10.6× 实时）；单只 5.1 ms（195×） |
| **N 个场景副本 × 多进程** | 批量评估、扫超参 | 吞吐随核心数线性提升 |
| **N 个场景副本 × GPU 批量** | **训练**（MuJoCo Warp / MJX） | 官方配方 4096 envs，1–2 h 出可用步态 |

关键区别：**同场景多机是线性变慢，不会加速训练**——它解决的是"机器之间互相影响"；
加速训练必须靠"每个 env 一个独立 world"的批量推进。

```text
python multi_robot.py --scan --seconds 3     # 出 1/2/4/8/16 的缩放表
python run_policy.py ... --headless          # 无窗口，批量跑策略用
```

## 8. 已知限制

- **训练**（`uv run train`）在 Windows 原生跑不了：mjlab 依赖 MuJoCo Warp + CUDA on Linux。
  **2026-11-28 更新：本机 WSL2（Ubuntu-22.04，已迁到 `D:\WSL`）已经装好并且 GPU 直通正常**，
  训练走 `train_wsl.bat Mjlab-Velocity-Flat-MicroDuck --env.scene.num-envs 1024`；
  安装脚本 `01_官方仓库\microduck_rl\setup_wsl_env.sh`。Windows 侧本目录只做**推理/回放**。
- `run_policy.py` 是从官方脚本复制的，官方更新后要重新复制再打补丁（补丁只有 3 处，见文件头）。
- 录屏/回放参数（`--record`、`--foot-friction` 等）未在 Windows 上逐个验证。
- 事件触发的策略（坐站、踢球、翻滚）还录不了，需要给 `run_policy.py` 加脚本化触发。
- 8 GB 显存：小 RL/跟踪策略够用，跑不动 3B VLA 的全量微调（LoRA 勉强）。
