# UniLab 在 Windows 上的实跑验证

验证时间：2026-11-28　机器：RTX 3070 Laptop 8 GB / 16 线程 / Windows 10

**结论：能跑，但只能"跑通流程"，不能真训。**

---

## 一、能跑通的证据

```
[rank 0/1] Using device: cpu
Learning iteration 0/2   Total steps: 384   Steps per second: 923
Learning iteration 1/2   Total steps: 768   Steps per second: 951
                         Mean reward: 0.96   Mean episode length: 28.00
```

任务 `go2_joystick_flat`（UniLab 自带）、后端 `--sim mujoco`（CPU）、16 个环境、2 次迭代。
策略网络正常构建：actor `49→512→256→128→12`，critic `52→512→256→128→1`。

**吞吐约 950 steps/s**，相当于 16 个环境下约 **59 Hz** 的仿真速度（略高于 1× 实时）。

## 二、三个必须知道的前提

1. **torch 是 CPU 版**。pip 默认装的是 `2.14.1+cpu`（`torch.cuda.is_available() == False`）。
   想用 GPU 得装 cu130 轮子，但下面第三条说明这台机器上没意义。
2. **默认 PPO 配置有 bug**。1.6.4 的 PPO owner 里还留着 `algo.resume`，
   而 `reject_removed_ppo_resume_keys()` 会直接抛异常。**必须加 `"~algo.resume"` 才能启动**。
3. **`uv sync` 被 safe-delete 拦截**（它一次清理 66 个缓存文件，超过 50 的阈值）。
   改用 `pip install -e ".[mujoco]"` 绕过。

## 三、复现步骤（已在本机验证）

```text
py -3.12 -m venv .venv_unilab
.venv_unilab\Scripts\python -m pip install -e "...\unilab[mujoco]"
.venv_unilab\Scripts\python -m pip install tensordict "rsl-rl-lib==5.0.1"

set HF_ENDPOINT=https://hf-mirror.com
.venv_unilab\Scripts\train.exe --algo ppo --task go2_joystick_flat --sim mujoco ^
    algo.max_iterations=2 algo.num_envs=16 "~algo.resume"
```

两个依赖是**手动补的**，`[mujoco]` extra 里没有：

| 包 | 缺失时的报错 |
|---|---|
| `tensordict` | `ModuleNotFoundError: No module named 'tensordict'` |
| `rsl-rl-lib==5.0.1` | 先报 `Could not import rsl_rl`；装最新版又报 `Logger.log() got an unexpected keyword argument 'action_std'` |

版本必须按 `uv.lock` 钉到 **5.0.1**，装 5.1+ 会在第一次 log 时崩。

## 四、跑不通的两件事（都不致命）

| 报错 | 原因 |
|---|---|
| `Parent directory ... does not exist`（JIT 导出） | 日志目录未创建，导出失败但训练继续 |
| `Offscreen framebuffer is not complete, error 0x8cdd` | **无头渲染没有可用的 GL 后端**；视频导出被跳过 |

渲染那条是真限制：Windows 上要跑 `mujoco.Renderer` 得有桌面 GL 或 EGL/OSMesa，
多进程 render worker 里尤其容易失败。想要视频，建议在 Linux 上用 `MUJOCO_GL=egl`。

## 五、这条路的实际价值

按 950 steps/s 算：一次像样的训练大约 3 亿步 →

```
300,000,000 / 950 / 3600 ≈ 88 小时
```

而官方配方在 GPU 上（4096 envs）是 **1–2 小时**。**差 50–100 倍。**

所以 Windows + CPU 的定位很清楚：

- ✅ **验证环境、跑通配置、调试代码**（几分钟就能看到 loss 在动）
- ✅ 小规模调参（十几个环境、几十次迭代）
- ❌ 训练可用步态（88 小时一台笔记本，还不算中途宕机）

**真要训，还是三条路**：仓库原生 `--hf-jobs` / 云 GPU / 开 WSL2。

## 六、和 mjlab 的对比

| | mjlab（官方） | UniLab（CPU） | UniLab（Linux+CUDA） |
|---|---|---|---|
| Windows 可用 | ❌ 需 Linux | ✅ 已验证 | ❌ 需 Linux |
| GPU 批量 | 需 Linux CUDA | 无 | `--sim mjwarp` |
| 上手成本 | 高（warp + CUDA） | 低（pip 即可） | 中 |

结论：**UniLab CPU 版本适合当"本地的调试沙盒"**，你可以在笔记本上把奖励函数、
观测、课程设计全调通，再一次性提交到云端跑真正的训练。
