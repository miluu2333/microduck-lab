# R23C H5 · 头颈辅助平衡续训

[下载独立 ZIP](https://github.com/miluu2333/microduck-lab/releases/download/r23c-h5-balance/R23C-H5-Balance.zip) · [H4 起身分支](https://github.com/miluu2333/microduck-lab/releases/tag/r23c-h4-103) · [来源和许可](NOTICE.md) · [复测规则](v12/robust/head_v2/起伏地面复测.md)

**从 H3 平衡第 6 轮和 3050 双腿网络开始。** H5 初始进度为 0/128 对、0/16 次更新。只在仿真中优化头颈对平衡的辅助作用。脚本不会向机器人发送指令，也不会自动训练。H4 的起身记录另存，两个目录不要互相覆盖。

## Windows 换机

将 ZIP 完整解压到可写目录，进入有 `R23C.cmd` 的那层文件夹，打开 PowerShell。使用 64 位 Python 3.12，首次安装需连通 PyPI 和 Hugging Face。无需 GitHub 账号、CUDA、WSL 或管理员权限。

```powershell
.\R23C.cmd setup
```

安装到当前目录的 `.venv`。程序从 [Pollen 固定版本](https://huggingface.co/pollen-robotics/microduck-training/tree/f6514b130383bca68e1ff456e398e0915849364f/bundles/velstand/j3tf601c_2999) 读取底模，应用实验差量，逐一对照原始 SHA-256，并核对 H3 的 562 帧输出和 14 轴机体。看见 `READY. No training started.` 表示可以继续。

如果电脑只有 uv，可先用 `uv venv --seed --python 3.12 .venv`。如果底模下载失败，另行从[同一固定版本下载 model_2999.pt](https://huggingface.co/pollen-robotics/microduck-training/resolve/f6514b130383bca68e1ff456e398e0915849364f/bundles/velstand/j3tf601c_2999/model_2999.pt)，放入手动创建的 `inputs` 目录，再运行 `setup`。也可用 `.\R23C.cmd setup --base "E:\model_2999.pt"`。底模为 4,843,445 字节，SHA-256 见下表。下载失败或摘要不符时会停止。

在准备训练的电脑上，确认已保留原来的 H4 进度，再单独执行下行。

```powershell
.\R23C.cmd train
```

这是本入口唯一会更新 H5 参数的命令。默认单个 CPU 仿真环境，单核运行，仿真循环以一个逻辑核的 10% 为目标并降低进程优先级。Windows 下会检查系统负载、可用内存和提交余量。共享电脑模式不读取温度，目标占用率不等于瞬时硬上限。每完成一对就写入 `runs/h5/steady.json`，每 8 对打印一次 `FEEDBACK`。不要在多个窗口重复启动。

## 暂停、备份和恢复

1. 用 `Ctrl+C` 暂停。也可以在这个包根目录创建 `STOP` 文件并等待退出。中途中断的一对会从头计算。程序不会移除停训标记。
2. `.\R23C.cmd status` 查看已保存的成对起点数和更新次数。同一目录再次执行 `train` 会先核对代码、父参数、种子顺序、得分与历次更新。若用过 STOP，先确认只解除该训练目录内自己设置的暂停。
3. 退出训练后运行 `.\R23C.cmd pack`。将生成的 **R23C-H5-progress-*.zip** 复制到自己可带走的位置。临时电脑重启前完成复制。这个包只保存训练记录，含历史参数、得分、随机起点和校验值。要保留审查结果，再另存 `runs/audit`。
4. 新电脑解压本版本，先执行 `setup`，再执行 `.\R23C.cmd restore "E:\实际进度文件名.zip"`，核对 `status` 后手动执行 `train`。恢复只接受本版本 H5 数据包，拒绝覆盖现有训练目录。不要导入 H4 的 149/149 起身记录。

## 可独立执行的检查

| 命令 | 作用 |
| --- | --- |
| `.\R23C.cmd check` | 校验原包和模型、对照网络输出、编译机体，不更新参数。 |
| `.\R23C.cmd probe` | 用固定的复放起点核对 3050 与存档，再运行 H3 对照。一个案例不能代表通过率。 |
| `.\R23C.cmd export` | 128 对完成后导出仿真用 ONNX，并复查头颈输出。 |
| `.\R23C.cmd audit` | 自动导出，分别对照标准组和起伏组，各 48 个新起点。中断后重跑同一命令。查看 `runs/audit/balance_summary.json` 的 `blockers` 及两组结果。 |
| `.\R23C.cmd handoff` | 完成后可选。用包内的 H3 起身策略衔接 H5 平衡，连续 21 秒、6 次扰动，单独记录。它不导入外部 H4。 |

### 训练内容和验收边界

- 冻结 3050 和原起身分支，只优化 4×5 头颈反馈矩阵。每个起点在相同物理参数与外力下比较正负扰动，两次各 7 秒。训练使用从 216000 开始的 128 对，不用开发集挑选中间轮次。
- 随机化涵盖电池估重 40–70 g、头部惯量和质量缩放、舵机增益与延迟、地面摩擦、坡度、两次推力和大幅头颈指令。地面叠加 1–3 mm 峰谷差。奖励见 [基础评分](v12/robust/quiet_fit.py) 与 [追加目标](v12/robust/steady_fit.py)，判定见 [配对复测](v12/robust/steady_audit.py)。
- 开发组从 42000 和 50400 分别起算。`base` 是原 3050，`timed` 是 H3，`more` 是 H5。重点看严格通过、双脚稳定、推后恢复、最大漂移、跟随、越限与新增跌倒。历史 H3 的 64 个起点中，3050 通过 53 个，H3 通过 55 个，严格判定各 48 个。[历史结果](v12/robust/head_v2/h3_paired.json) 与新结果分开统计。
- 这条 Windows 入口没有训练步态，也没有启动 MJLab 多环境 PPO。原 3050 的 16 类地形和泥地近似见 [任务](v12/all_terrain_mud_task.py) 与 [快照](v12/allterrain_mud_env_snapshot.json)。H5 的浅起伏平衡不含泥土形变模型。实物重量、线束限位和极端地形还需另测。

## 断点和文件

| 本地文件 | SHA-256 |
| --- | --- |
| 上游 `model_2999.pt` | `c425779947ddbda06b31a62037aaacccafd191e6e7d8a4806ec99b6b48204ca7` |
| `v12/checkpoints/v12_allterrain_mud_3050.pt` | `a8da876e975def9ddb566f983b05b09bef17dcf2b7b374415176cf8773134375` |
| `v12/checkpoints/v12_allterrain_mud_3050.onnx` | `8de853b534d7db067472cadf5759a4b2dd60b6a588033cdfe0aeadf25b337984` |
| `v12/robust/head_v2/onnx/r23c_balance_active.onnx` | `9656fa5e6942c7329ea30608a4851181bffaac917f4518372717950992d4befb` |

`h5_assets.py` 先核对上游文件，再用数值差量和去掉基础网络张量的 ONNX 模板在本地复原三个文件。它只读 ZIP 存储区，无须反序列化 PyTorch 对象。已存在且符合摘要的文件会复用，冲突文件保留。为保持历史摘要，3050 ONNX 里的原工程相对位置和盘符元数据仍保留，运行不依赖该路径。

**给接手 MJLab 的开发者**　3050 的 `.pt` 含 actor、critic、优化器和迭代号。原实验从 2999 追加 51 轮，记录见 [manifest](v12/checkpoints/allterrain_mud_manifest.json)。[原训练入口](v12/train_v12_mud.py)、[算法配置](v12/params/agent.yaml)、[环境配置](v12/params/env.yaml) 是历史资料。配置仍指向当时的 2999、256 环境及原日志设置，不能直接当作 3050 续训命令。若要修改双腿 PPO，请另建环境并核实上游任务、教师和资源限制。原环境版本包括 `mjlab 1.3.0`、`mjlab-microduck 0.1.0`、`rsl-rl-lib 5.0.1`、`torch 2.9.1+cu126`。本包没有附带该虚拟环境、上游教师和驱动。H5 使用复原的 3050 ONNX，训练自己的断点格式。

`SHA256SUMS` 覆盖发布目录的固定文件。若需改奖励函数，先在新目录建实验分支，保留旧记录，重新生成校验清单。从新分支开始新的训练记录，避免把改过评分的轨迹混入旧结果。
