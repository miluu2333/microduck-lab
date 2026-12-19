# REVIEW3 — judge 第三轮实测退回复审单

> 只改 `team/judge/`：`judge.py`、`test_judge.py`、`README.md`、`ACK3.md`、`STATUS.md`、
> 本文件。未用 shell、未跑训练、未联网、未上机、未读凭据/无关文件；未改其他组、
> 集成目录、原赛道。**本会话不能执行 Python，以下为静态修复，不声称已实测通过。**

## 1. 实测失败与根因

唯一失败：`test_perfect_lap_on_real_route_passes`

```
巡航段 CV        = 0.03419568536694602   (阈值 0.20，本身正常)
峰峰差 (PTP)     = 1.9600302739337772 m/s (阈值 0.80，失败)
```

CV 很小而 PTP 接近 2 m/s，意味着巡航均值约 2.05 m/s，但**个别帧被估成接近 0.09 m/s**；
这不是持续的速度波动，而是**速度估计器在个别位置的伪影**。定位到两个同源问题：

1. **末帧短间隔**：旧 `lap_data()` 先 `np.arange(0, duration, dt)` 再追加 `duration`；
   真实赛道 `duration=L/speed` 不是 `dt` 的整数倍时，最后一段只有约 5 ms
   （其余 20 ms），端点单边差分会被缩水帧放大。
2. **真实水平路线自交/环岛喉部的直线弦长塌缩**：`_ground_speed()` 用相邻位姿的
   **二维直线弦长**做中心差分。真实赛道路线有自交或两分支近距并行的位置；跨过
   这些位置时，`xy[i+1]-xy[i-1]` 的直线距离会远小于沿路线走过的弧长（极端时接近 0），
   于是单帧速度骤降、PTP 被拉到约 2 m/s。合成椭圆没有自交，所以只有真实赛道用例
   失败，与实测“32 项仅 1 错”完全吻合。
3. **重复采样**：终点若和前一帧重复、或时间戳重复，会让上述伪影更严重；生成器
   必须保证时间严格递增、终点只出现一次、末段不是缩水帧。

## 2. 实际修改

### `judge.py`

- 新增 `_progress_speed(t, progress)`：用**沿真实路线投影后的展开进度** `p`
  做中心/端点差分，得到沿路线地面速度 `Δp/Δt`。
- 巡航 1 s 窗口、P10、CV、PTP 全部改用 `_progress_speed(t, p)`；
  与整圈长度、28 检查点、进度使用同一套二维弧长投影。
- 阈值**未改**：`cruise_max_ptp_mps=0.80`、`cruise_max_cv=0.20`、
  `p10_speed_mps=1.60`、`cruise_max_window_std_mps=0.15` 原样保留。
- 报告新增 `speed_basis="route_progress"`，明确速度口径。
- `_ground_speed()` 保留，仅用于反例测试/诊断，不再参与验收判定。

### `test_judge.py`

- `lap_data()`：改为 `steps=round(duration/dt)` 的 `np.linspace(0, duration, steps+1)`，
  所有时间间隔等长，**消除末帧短间隔**；保留：
  - 时间严格递增；
  - 终点只出现一次（`diff(s)>0`）；
  - 末两帧位置必须不同；
  - 间隔不得出现 `<0.9*max` 的缩水帧。
- 真实参考测试新增：`closed_arc(route)` 的二维闭合弧长必须等于
  `ref.lap_length_m`（`delta=1e-6`），锁定 49.415546 m 的二维口径。
- 新增反例测试 `test_progress_speed_avoids_chord_alias_at_self_crossing`：
  构造一条“前进后原路折返”的轨迹，直线弦长在折返点塌缩到 0，
  但沿路线进度速度恒为 2.0 m/s；断言弦长 PTP >0.8 而进度速度 PTP <1e-9。
  这证明修复的是**估计器伪影**，不是放宽门槛。
- **保留** `test_uneven_cruise_fails_p10_and_fluctuation`：忽快忽慢（1.0/3.4 m/s）
  仍必须触发 P10/1 s 窗口/CV/PTP 失败。
- 未删测试、未改其他验收阈值、未替换原赛道。

### 文档

- `README.md` 增加速度口径说明：自交/环岛喉部的直线弦长会假性塌缩，
  巡航/P10/波动用 `Δp/Δt`；阈值不变。
- `STATUS.md` 记录第三轮返工与“未执行”。

## 3. 复现命令（主控执行）

```bash
cd team/judge
python -m unittest -v test_judge

# 关键用例
python -m unittest -v \
  test_judge.RealTrackIntegrationTests.test_perfect_lap_on_real_route_passes \
  test_judge.JudgeTests.test_uneven_cruise_fails_p10_and_fluctuation \
  test_judge.JudgeTests.test_progress_speed_avoids_chord_alias_at_self_crossing
```

## 4. 预期行为（静态推断，未实测）

- 真实 2.05 m/s 完美整圈：进度速度恒为 2.05 m/s，CV≈0、PTP≈0，
  `speed_fluctuation` 应通过，其余 28 检查点/路面/终点/均速不变。
- 忽快忽慢反例：`Δp/Δt` 仍为 1.0/3.4 交替，P10、窗口标准差、CV、PTP 仍失败。
- 时间戳/终点重复：生成器直接 `AssertionError`；真实轨迹若重复仍会被
  `timestamps_valid` 或速度波动捕获，不会静默通过。

## 5. 剩余风险

- 本会话无 shell，**没有实测**；若主控运行仍有差异，以主控输出为准。
- 速度口径从“位姿直线弦长”改为“沿路线弧长进度”，这是修正估计器在自交处的
  几何混叠，不是降低阈值；若评审要求同时报告原始弦长 PTP，可另加诊断字段。
- `lap_data` 由固定 `dt` 改为等间隔 `duration/steps`，采样数可能变 1 帧；
  所有测试按索引切片，已核对。
- 真实赛道文件若被替换/修改，49.415546 m 与 3D 差值断言会失败；按要求未替换。
- 未新增任何“已实测通过”声明。
