# REVIEW2 — judge 第二轮返工复审单

> 只改 `team/judge/`：`judge.py`、`test_judge.py`、`README.md`、`ACK2.md`、`STATUS.md`、
> 本文件。未用 shell、未跑训练、未读凭据、未联网、未改其他组/集成目录、未替换原赛道。
> **本会话不能执行 Python，以下结论均为静态修改，不是实测通过。**

## 1. 三项回归失败的处理

### 1.1 `test_no_vision_declaration_fails`

实际修改（`judge.py`）：

- `_vision_evidence()` 不再把 `vision_hz` 单独当作视觉证据。现在必须满足其一：
  显式 `vision=true` / `camera` / `control_source` 含 `vision|camera`。
  只给 `vision_hz=25` 会明确失败（“没有显式 vision/…，不能证明视觉控制”）。
- 显式 `vision=false` 现在优先判失败，不再被 `control_source=camera` 覆盖。
- `vision_frames` 从“缺逐帧标志则放行”改为**必须**有逐帧 `vision_ok`（或
  `vision_lost`）；缺失即 `vision_frames=false`（数据缺失）。
- 新增测试：
  - `test_vision_hz_alone_is_not_a_vision_declaration`（只留 hz 仍必须失败）；
  - `test_missing_vision_frames_fails`（有 meta 声明但无逐帧标志必须失败）。

### 1.2 `test_off_road_shift_fails_mask`

实际修改（`judge.py`）：

- `judge()` 重排：**边界项先算，早退在后**。在 `start/finish/effective_timing`
  任何早退之前，先用可用区间 `i_start..check_end`（终点无效时用整段轨迹）判定并记录：
  - `road_mask`（采样点 + 每 2 cm 帧间插值都必须在路面掩码内）；
  - `lateral_corridor`；
  - `height_consistency`；
  - `fall_evidence` / `falls`；
  - `vision_frames`。
- 因此即使轨迹**没过终点**或起点/计时失败，越野、跌倒、丢视觉也会进入
  `failed_checks`，不会因早退漏报。
- 新增/加强测试：
  - `test_off_road_shift_fails_mask`：横向内移 0.8 m，终点距离也超 0.6 m，
    同时断言 `road_mask` 与 `finish_crossing` 都失败；
  - `test_off_road_reported_without_finish`：越野后截断 70% 轨迹（无终点），
    仍必须报 `road_mask`。

### 1.3 `test_perfect_lap_on_real_route_passes`

实际修改/核对（`judge.py` + `test_judge.py`）：

- 核对 `build_track_lap.py`：JSON 的 `lap_length_m=49.415546358738936` 是
  **二维水平弧长**（`np.linalg.norm(roll(xy)-xy)`，不含 z）。judge 的 `seg_s`、
  检查点偏移、进度、平均速度、里程全部使用二维水平弧长；三维弧长只在报告
  `reference.lap_length_3d_m` 展示。
- 定位到的失败机理：若整圈采样 helper 用**三维**弧长闭合（`closed_arc` 对 3D
  点求长），把 `s=L_2d` 当作终点时实际只走到二维路线终点前约 2–8 cm（坡道高度
  差），judge 的进度 `p` 到不了 `L`，`finish_crossing` 必然失败。当前
  `test_judge.py` 的 `closed_arc` 已明确只用 `points[:, :2]`，与本轮二维口径一致。
- `test_judge.py` 的 `lap_data()` 加固端点：
  - 时间戳严格递增，重复结束时间直接 `AssertionError`；
  - 终点只出现一次，`diff(s)>0`；
  - 最后两个采样位置必须不同（拒绝终点重复帧）；
  - 轨迹终点差分由末段 `dt` 正常给出，不会出现 `0/0` 或重复末帧。
- 真实赛道集成测试：
  - `assertAlmostEqual(lap_length_m, 49.415546, delta=1e-3)`；
  - 断言 `lap_length_3d_m >= lap_length_m` 且两者差 <0.15 m（坡道约 0.08 m），
    防止再次把三维长度当作验收长度。
- 保留原赛道文件与全部原测试，未放宽任何阈值。

## 2. 复现命令（由主控执行）

```bash
cd team/judge
python -m unittest -v test_judge

# 只跑三项回归
python -m unittest -v \
  test_judge.JudgeTests.test_no_vision_declaration_fails \
  test_judge.JudgeTests.test_off_road_shift_fails_mask \
  test_judge.RealTrackIntegrationTests.test_perfect_lap_on_real_route_passes

# 新增边界回归
python -m unittest -v \
  test_judge.JudgeTests.test_vision_hz_alone_is_not_a_vision_declaration \
  test_judge.JudgeTests.test_missing_vision_frames_fails \
  test_judge.JudgeTests.test_off_road_reported_without_finish
```

整圈验收 CLI 不变：

```bash
python team/judge/judge.py --run <lap.npz> --out team/judge/judge_report.json
```

## 3. 预期行为（静态推断，未实测）

- 完美二维整圈（≥2 m/s、逐帧视觉有效、跌倒标志齐全）→ `passed=true`。
- 无视觉声明 / 仅 hz / 无逐帧 vision_ok → 对应 check 失败。
- 越野 + 未过终点 → `finish_crossing` 与 `road_mask` 同时出现在 `failed_checks`。
- 真实赛道参考加载 → 28 检查点、`lap_length_m≈49.415546`、3D 长度略大。

## 4. 剩余风险

- 本会话无 shell，**没有实际运行**；若出现语法/数值差异，以主控运行结果为准。
- 逐帧 `vision_ok` 现在是硬性要求；旧轨迹若未记录该字段会被判“数据缺失”，
  这是本轮“严格逐帧有效性”的有意行为，不是放宽或误杀。
- 路面掩码与横向走廊阈值未改（0.40 m 等仍是验收假设）；仅改判定顺序与视觉门槛。
- 真实赛道若被主控替换/改动，`49.415546` 断言会失败；按要求未替换原赛道。
- 未新增任何“已实测”声明；`STATUS.md` 仍标注未执行。
