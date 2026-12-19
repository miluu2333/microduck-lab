# STATUS — speed 子任务

状态: **第三轮实测退回已修复（REVIEW3.md），等待主控复跑**
本轮未使用任何 shell / pwsh（Windows ACL 阻塞，按要求只用内建 read/glob/grep/write/edit）。

## 交付文件（全部在 team/speed/ 内，未改动主目录任何文件）

| 文件 | 规模 | 内容 |
|---|---|---|
| `speed.py` | ~1000 行 | 独立高速推进课程模块，纯 torch API |
| `test_speed.py` | ~750 行 | 纯 torch 单测（10 个测试类，60+ 用例） |
| `README.md` | – | 接口、编码表、奖励、限速、停走、课程、接入、风险 |
| `STATUS.md` | – | 本文件 |

## 覆盖的任务要求

- [x] **保持 61 维**：`OBS_DIM=61`、`CMD_SLICE=48:51`，只写 3 个命令槽，`check_obs()` 拒绝非 61 宽。
- [x] **不把 0.6 推进量当物理速度**：`DriveSpeed` 明确 drive↔m/s 两向映射；默认假设模型下
      `speed(0.6)=2.60 m/s`，`drive(0.6 m/s)=0.127`；来源标记 `verified=False`。
- [x] **0.15→2.2 m/s 物理速度目标逐级**：9 级 `SPEED_TARGETS_MPS`，6 个 speed 阶段
      前沿单调上移，curve/stop/unity 技能阶段复用。
- [x] **唯一且与实际观测一致的目标编码**：`encode_levels()` 验证可达性、
      往返误差 ≤1e-3 m/s、相邻推进码间隔 ≥0.01；`cmd3()` 把同一 `drive` 写进 obs[48]，
      `decode_speed(obs)` 反解回原目标（全档位单测）。弱推力表会如实报 `unique=False`。
- [x] **打滑/停滞/超速防刷奖励**：`slip`、`stall`、`overspeed`、`overdrive`、
      `corner`、`stop_overrun`、`stop_residual` 共 7 个扣分项 + `speed/progress/stop_ref/stopped` 正项；
      零速零奖励、超速不划算、原地空转倒扣，均有方向性单测。
- [x] **弯道按曲率与摩擦可行限速**：`v_cap=sqrt(0.7·μ·g/|κ|)`，超限时
      `target=min(目标,v_cap)`；`v_cap<0.15` 判定不可行并置零推进，不硬冲。
- [x] **主动减速到停**：推进→定时归零→`max(v0−0.45t,0)` 参考滑停→原地保持；
      停距预算 `v0²/(2a)+0.05`；2.2 m/s 时间线 10.99 s < 12 s 回合；
      **不使用负推进**（契约里那是倒滑）。
- [x] **阶段保留与推进判据**：`stage_weights` 跨阶段 0.55^k 衰减但永不清零；
      `SpeedTracker` 连续保持 0.8 s + 超速/停滞/打滑阈值 + 停稳 1.0 s + 无跌倒；
      `Progress(window,min_rate)` 滚动窗口通过率 + 窗口内跌倒数，`next_stage` 一次一级、到顶即停。
- [x] 参考 `roller_course.py` 的既有约定：`Plan/State/evaluate/make_plan/forced_plan/
      allocate` 同名同构，`wrap`、最大余数分配、`v0` 冻结、半径按 3 分段循环。

## 明确未做 / 未验证（不虚报）

1. **一次都没有运行过**：本轮无 shell，`speed.py` 与 `test_speed.py` 未执行；
   所有数值是解析计算，不是仿真实测。
2. `DragModel` 四参数为**占位假设**（0.05 N / 0.30 N·s/m / 0.05 N·s²/m² / 1.95 N per drive），
   必须由 `calibrate_drive.py` 的实测对替换；README 顶部已显著标注。
3. 地面摩擦 μ、轮子接地点速度、真实 v0 由环境侧提供，本模块不猜；
   `DEFAULT_MU=0.35` 只是占位。
4. 与 `rewards.py` 的 `speed/progress` 语义重叠，**并入时须二选一或降权**，
   合并决策留给主控，本模块只给建议权重。

## 主控接入要点

```python
import speed as spd
MAP    = spd.DriveSpeed.measured(points, source="calibration run")   # 必须显式
COURSE = spd.SpeedCourse.from_model(MAP)                             # 档位跟实测走
plan   = COURSE.make_plan(n, "unity", device)                        # 阶段内确定性分配
out    = spd.evaluate(plan, spd.State(t, v0, speed, mu), model=MAP)  # 缺 model 报错
cmd    = spd.cmd3(out, true_heading_error)                           # 写 obs[48:51]
```

- 有实测 `(drive, speed)` 对时用 `spd.DriveSpeed.measured(points, source=...)`；
  `encode_levels` 会自动重新校验唯一编码，占位表默认被拒（`UnmeasuredSpeedMap`）。
- `Batch.wheel` 传驱动轮接地点线速度；拿不到传 `None`（`slip` 项为 0，不算"无打滑"）。
- 阶段推进在整批回合结束后调一次 `Progress.observe()`，不要逐帧推进。

## 第二轮返工（REWORK.md）

- 修掉 `ValueError: the table must start at drive 0`：解析表现含 `(0,0)` 与死区节点，
  死区之后严格递增，正反插值都覆盖死区。详见 `REVIEW2.md`。
- 删除隐式 `default_speed()`，改 `placeholder_speed()`；三条对外路径必须显式传映射。
- 新增 `SpeedCourse.from_model` / `course_stages`，课程档位按实测映射推导。
- 仍未执行任何测试；`REVIEW2.md` 记录了实际改动、复现命令与剩余风险。

## 第三轮实测退回（REWORK3.md）

- 失败：`test_stage_shape_matches_the_reference` → `ValueError: level 9 outside SPEED_TARGETS_MPS`。
- 根因：`SpeedStage` 把档位上限写死成参考 9 档梯子长度，而 `course_stages(n)`
  要服务任意长度实测梯子（`n=12` 时最高档是 11）。
- 修复：阶段只持有索引（仅校验非负/去重/非空）；新增 `check_stages(stages, n_levels)`
  在导入参考阶梯、`course_stages` 返回前、`SpeedCourse.__post_init__` 三处做边界校验；
  `headline_mps/describe` 改为接受任意梯子；`course_stages` 保证最后一个速度阶段含 `n-1`。
  测试扩到 84 个（新增 `TestStageBounds` 5 个），未删用例。详见 `REVIEW3.md`。
