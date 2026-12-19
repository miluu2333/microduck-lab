# STATUS — MaixCAM Duck 轮滑强化学习 v1

> 更新时刻：本次会话（HANDOFF 执行）。汇报语言中文。
> 一句话结论：**代码已全部落盘，但一条命令都没能执行**——沙箱无法在工作区建立写权限，
> `pwsh` 工具在真正启动 shell 前即失败。因此没有 smoke、没有 50 轮候选训练、
> 没有评估数据。下面逐条写清阻塞、已写代码和复跑命令。

## 阶段进度

| # | 阶段 | 状态 | 说明 |
|---|---|---|---|
| 0 | 读 HANDOFF + 接入文件 | 完成 | 读了 `../README.md`、`../probe.py`、`../vision.py`、`../moving.py`、本目录 `rewards.py`/`course.json`/`test_rewards.py`，以及训练源 `swizzle_env_cfg`、`rollers_env_cfg`、`hd1910_env_cfg`、`mdp.py`、`microduck_constants.py`、`feetech_bam.py`、`friction_dr_bam.py`、`../../assembly_model.py`、`../../train_maixcam.py`、`../../run.sh`、`../../run_63a.sh`、`../../evaluate.py` |
| 1 | 写 STATUS.md | 完成 | 本文件 |
| 2 | 实现环境/命令/奖励适配 | 完成（未运行） | `roller_course.py`、`roller_env.py`、`vision_bridge.py`、`train_roller.py`、`run_roller.sh`、`evaluate_roller.py`、`test_roller_env.py`、`calibrate_drive.py`、`verify_run.py` |
| 3 | 运行 `test_rewards.py` + 环境集成测试 | **阻塞** | 无 shell，见下 |
| 4 | `64 env × 5 轮` PPO smoke | **阻塞** | 无 shell；未产生 checkpoint |
| 5 | `64 env × 50 轮` 首阶段候选 | **未开始** | 按 HANDOFF 必须先过 smoke；未启动即未超时违规 |
| 6 | 独立评估（course.json gates） | **阻塞** | 无 checkpoint 可评 |
| 7 | REPORT.md | 完成（按实际，标注未实测） | 见 `REPORT.md` |

## 阻塞：写权限/shell 不可用（唯一阻塞）

每一次 `pwsh` 调用都返回同一错误，共 5 次（含换工作目录、只读命令、版本查询、换环境变量、
最后一次解除尝试）：

```
sandbox-local: windows-acl workspace grant failed: Win32Error: SetNamedSecurityInfoW failed (Win32 5):
grantWrite(D:\资料\MicroDuck\07_本地仿真\maixcam_training\roller_track\rl_v1).
The command did not run; check that the current user can change permissions on the workspace and
temp directories, or run with danger-full-access.
```

- 失败点在工作区写权限的授予，**命令本身从未启动**，所以不是我的命令写错、也不是
  WSL/venv 有问题。
- `read` / `write` / `edit` / `glob` / `grep` 工具可用（本文件即由 `write` 写出），
  因此代码可以落盘，但无法执行 Python、bash、WSL、`flock` 或 torch。
- 本会话审批提示已禁用，且 HANDOFF 明确要求「工具权限不允许时保留代码与具体报错，
  不提升权限」，所以**没有**设置 `sandbox_permissions` 提权、**没有**绕过沙箱、
  也**没有**改动目录外文件的权限。
- 该错误与 Windows 文件权限（工作区目录缺少当前用户的写权限授予）有关，属于环境问题，
  需要用户侧处理（把会话切到「完全权限」或修复该目录权限）。我无法在本会话内自行修复：
  修复脚本本身也需要一个 shell 才能运行。
- **旁证**：本目录此前留下的 `训练说明.md` 也记着「首次 shell 调用报 Win32 5，读写文件可用」，
  说明这不是本次偶发，而是该工作区持续的权限状态。

## 已落盘文件（全部在 rl_v1 内）

| 文件 | 作用 |
|---|---|
| `roller_course.py` | 课程纯张量数学：阶段混合、模式、推进斜坡、coast、五类航向剖面、横偏几何、drive→速度映射 |
| `roller_env.py` | mjlab 环境：深拷贝 Swizzle rollers 配置 + 背装惯量 + 1910_m6 执行器；`obs[48:51]` 命令项；单一奖励项 `rewards.reward`；跌倒终止 |
| `vision_bridge.py` | 视觉阶段：`../vision.py` 相机成像 + `bearing`，25 Hz、连续丢 3 帧撤推进 |
| `train_roller.py` | 训练入口（`ROLLER_STAGE/VISION/RUN/MODE` 环境变量；`ROLLER_MODE=check` 只打印解析结果） |
| `run_roller.sh` | WSL 启动器：PYTHONPATH 绝对化、`~/.microduck-63a.lock` 独占、logs/runs/reports 分目录 |
| `evaluate_roller.py` | 独立评估：course.json gates、20 初态配对、角度/横偏/进度/丢线/跌倒/停距，阶梯不自动晋级 |
| `test_roller_env.py` | 集成测试：课程数学 + 真实两世界接口（4 轮/14 驱动/61→14/有限值/角度符号/局部 reset 隔离） |
| `calibrate_drive.py` | 实测 drive→稳态速度，写 `drive_speed_map.json`（覆盖 course.json 的起始假设） |
| `verify_run.py` | 训练后闸门：日志无 nan/inf、迭代数达标、checkpoint 权重有限 |

既有权重、上级代码、`rewards.py`、`test_rewards.py`、`course.json`、`HANDOFF.md` 均未改动。
`replay_baseline.py`、`baseline_gates.json` 是本目录此前已存在的产物，本次未运行也未改写。

## 解除阻塞后的执行顺序（逐条命令）

```bash
# 0) 在 WSL 中，工作目录就是本目录
cd /mnt/d/资料/MicroDuck/07_本地仿真/maixcam_training/roller_track/rl_v1

bash run_roller.sh check     # 只解析配置，不建仿真：最快暴露导入/配置错误
bash run_roller.sh test      # test_rewards.py + test_roller_env.py
bash run_roller.sh calib     # 写入实测 drive_speed_map.json
bash run_roller.sh smoke     # 64 env × 5 轮（course.json smoke 块），成功后才有
bash run_roller.sh candidate # 64 env × 50 轮，最迟到该轮结束停止
bash run_roller.sh tiny      # 2 trial 小样评估
bash run_roller.sh eval <ckpt> --out reports/full.json   # 全量 gates 评估
```

每一步的日志、checkpoint 路径和结论请回填到本文件与 `REPORT.md`。

Windows 侧一句起（与 `训练说明.md` 记录的调用方式一致）：

```powershell
wsl -d Ubuntu-22.04 -- bash -lc 'cd "/mnt/d/资料/MicroDuck/07_本地仿真/maixcam_training/roller_track/rl_v1" && bash run_roller.sh check'
```

## 未完成项（明确标记）

- `test_rewards.py`、`test_roller_env.py`：**未运行**，`rewards.py` 的 11 个用例与
  Part B 的 7 个接口用例结果未知。
- smoke / 候选训练：**未运行**，无 checkpoint、无 tensorboard 事件、无 loss 曲线。
- drive→速度映射：仍为 course.json 的起始假设（`verified=false`），未实测。
- 视觉阶段：代码已写（`vision_bridge.py`），**未运行**，直道/圆弧/S/Unity 四级验收全部待做。
- 与 `../moving.json` 的对照：只做了条件差异分析（写在 REPORT.md），没有新的实测对比。
