# REVIEW2 — speed 第二轮返工交付

状态: **已完成，待主控跑测试**
输入: `REWORK.md`（18 个 `ValueError: the table must start at drive 0` + 占位映射风险 + 真数据课程接口）
**未实测声明**：本轮依旧没有 shell，`speed.py` / `test_speed.py` 未执行，以下改动全部是
静态修改，测试结果由主控决定。

## 1. 根因（为什么 18 个用例连锁失败）

`DriveSpeed.analytic()` 用 `linspace(deadband, 0.6)` 建表，第一个节点是死区
`0.0256` 而不是 `0`；`DriveSpeed.__init__` 又要求 `levels[0] == 0`，于是
`placeholder_speed()` 首次调用即抛 `ValueError: the table must start at drive 0`。
凡是要拿映射的用例（编码、evaluate、tracker 之外几乎全部）全部连锁失败。

## 2. 实际改动（`speed.py`）

### 2.1 修表：正反插值含零点和死区

- `DriveSpeed.__init__`：`levels[0]` 必须为 0；`speeds[0]` 必须为 0；
  速度改为**非递减**，允许**前导连续零速节点**（死区），死区之后必须严格递增；
  新增 `self._first` 记录第一个正速度节点；表格最少 3 点。
- `DriveSpeed.analytic`：表头显式拼上 `(0, 0)`，再接 `(deadband, 0)` 与解析曲线，
  总长 `n+1`；占位来源串改成 `"analytic placeholder: NOT a measurement, ..."`。
- `DriveSpeed.measured`：允许出现实测死区点（例如 `(0.10, 0.0)`），
  仍然拒绝 `speed(0) != 0`、推进量越界、速度倒退。
- `DriveSpeed.drive`：反插值分母加 `clamp_min(1e-9)`，死区内的平坦段不会除零；
  `speed <= 0` 恒返回 0，`speed` 落在死区内恒返回 0。
- 新增 `DriveSpeed.deadband_drive`：最后一个零速节点（死区终点）。

### 2.2 占位映射不能冒充实测

- 删除 `default_speed()`（隐式默认值），改为 **`placeholder_speed()`**，只能显式调用。
- `evaluate(plan, st, model=None)` / `decode_speed(cmd, model=None)` /
  `encode_levels(model=None, ...)`：不传映射直接 `ValueError`，错误信息指明
  `placeholder_speed()` 只用于形状检查。
- `DriveSpeed.require_measured()`：未标定直接抛专用 `UnmeasuredSpeedMap(RuntimeError)`。
- `encode_levels(..., allow_placeholder=False)`：默认拒绝为占位映射出报告；
  `EncodedLevels` 新增 `verified` 字段与 `certified` 属性
  （`unique and verified`），占位表永远 `certified=False`。
- `evaluate` 的返回字典新增 `verified` / `source`，出处跟着数字走。

### 2.3 对齐真实数据的课程接口

- 新增 `TOP_TARGET_MPS = 2.20`、`SPEED_STAGE_NAMES`、`COURSE_FRACTIONS`。
- 新增 `course_stages(n_levels)`：为任意档位数生成与参考课程同形状的阶段表
  （6 个速度阶段，前沿上移且保留上一前沿，末级必含最高档；再加 `curve/stop/unity`）。
- 新增 `SpeedCourse`：`targets / drives / stages / model / source / verified`，
  方法 `stage_names / stage / stage_mix / make_plan / report / describe`。
- 新增 `SpeedCourse.from_model(model, targets=None, min_mps=0.15, max_mps=None,
  count=9, min_gap=MIN_DRIVE_GAP, allow_placeholder=False)`：
  默认拒绝占位映射；档位按实测映射**推导**（对数等距候选 → 只保留可达、
  往返 ≤1e-3、推进码间隔 ≥0.01 的档位），不足 2 档直接报错；
  也接受显式档位并在同一张表上复核可达性与唯一性。
- `make_plan` 拆出 `_build_plan(targets, spec, n, device, episode)`，
  参考梯子与实测课程共用同一套分配逻辑；`stage_mix(stage, n_levels=None)`
  支持非 9 档梯子。

### 2.4 未改动的部分（回归面尽量小）

奖励 12 项与权重、弯道限速、停走时间线/预算、`SpeedTracker`、`Progress`、
`Batch/Plan/State` 字段、61 维与负推进约束全部保持原样，语义未动。

## 3. 测试（`test_speed.py`，12 个类 / 79 个用例）

新增或改写的关键用例：

| 用例 | 锁住的东西 |
|---|---|
| `TestDriveSpeed.test_zero_drive_has_a_zero_speed_knot` | 表的 `levels[0]==0`、`speeds[0]==0`、死区节点、`speed(0)/drive(0)`（本轮 18 个失败的直接回归） |
| `TestDriveSpeed.test_measured_deadband_point` | 实测死区点 `(0.10, 0.0)` 被接受，死区内速度恒 0，反插值正确 |
| `TestDriveSpeed.test_require_measured_gate` | 占位表 `require_measured()` 抛 `UnmeasuredSpeedMap`，实测表返回自身 |
| `TestEncoding.test_levels_are_unique` | 占位报告 `unique=True` 但 `certified=False` |
| `TestEncoding.test_measured_report_is_certified` | 实测表 + 合法档位 → `certified=True` |
| `TestEncoding.test_placeholder_is_refused_by_default` | `encode_levels(MAP)` 抛 `UnmeasuredSpeedMap`；`encode_levels()` 抛 `ValueError` |
| `TestEvaluate.test_model_is_mandatory` | `evaluate` / `decode_speed` 缺映射必须报错 |
| `TestEvaluate.test_provenance_travels_with_the_output` | 输出带 `verified/source` |
| `TestSpeedCourse.*`（6 个） | 占位被拒、实测推导档位（单调/间隔/可达/认证）、阶段表形状（n=2..12）、课程计划与档位一致、显式档位、不可能的请求报错 |

原有 66 个用例中，只有调用点从隐式映射改成显式 `MAP` / `self.map`，
断言语义未放宽。

## 4. 复现（主控执行）

```bash
cd team/speed && python test_speed.py -v
```

预期：0 error / 0 failure。若仍有 `the table must start at drive 0`，说明
`__init__` 的第 199 行校验与 `analytic` 的表头没有同时生效，属静态改动漏配，
把完整 traceback 发回来即可定位（本轮无法自测，这是最大剩余风险）。

## 5. 兼容性影响（需要主控知道）

1. **破坏性**：`default_speed()` 已删除；`evaluate/decode_speed/encode_levels`
   现在必须显式传 `DriveSpeed`。主控若有旧调用点，请改成
   `model=COURSE.model` 或 `model=placeholder_speed()`（后者仅限形状检查）。
2. `DriveSpeed.measured` 现在要求 ≥3 个点（原 ≥2）；两点表本来就不足以表达
   死区+线性段，这是有意的收严。
3. `EncodedLevels` 多了 `verified` 字段；用位置参数构造它的代码（目前没有）会受影响。
4. `evaluate` 返回字典新增两个键，只用已知键的调用方不受影响。

## 6. 剩余风险

1. **本轮没有执行任何测试**：静态改动是否 100% 消除 18 个失败，只能由主控确认。
2. 反向插值在死区平坦段的正确性依赖"第一个正速度节点之前全为 0"这一不变式；
   单测覆盖了 `(0,0)/(0.1,0)/...` 与解析表两种形态，但没有覆盖"多段平台"的畸形表
   （构造上被非递减 + 死区后严格递增挡住）。
3. `SpeedCourse.from_model` 的对数候选 + 贪心删除是确定性的，但不同 `count`
   会得到不同档位；档位数在 6 以上时阶段表固定 6 个速度阶段，语义是"前沿合并"，
   不是"每档一个阶段"。
4. 占位模型的数值依旧只是假设，`SpeedCourse.from_model(allow_placeholder=True)`
   只是让形状检查可跑，产物仍然是 `verified=False / certified=False`。
