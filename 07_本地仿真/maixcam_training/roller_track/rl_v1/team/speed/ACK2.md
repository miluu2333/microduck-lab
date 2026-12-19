# ACK2 — speed 第二轮返工接单

状态: **接单，开始修复**
输入: `team/speed/REWORK.md`（主控验收反馈）

## 主控反馈与我的归因

1. **18 个 `ValueError: the table must start at drive 0`**
   归因：`DriveSpeed.analytic()` 用 `linspace(deadband, 0.6)` 建表，首节点是死区
   `0.0256` 而不是 `0`；而 `DriveSpeed.__init__` 要求 `levels[0]==0.0`。
   于是 `placeholder_speed()` 一被调用就抛错，所有依赖映射的用例连锁失败。
   修复方向：正插值表必须显式含 `(drive=0, speed=0)` 与死区节点 `(deadband, 0)`；
   允许多个前导零速节点（死区），死区之后速度严格递增，反插值在死区内返回 0。

2. **不能把"0.6 → 2.60 m/s"当成实测**
   归因：`default_speed()` 是隐式默认值，`evaluate()/decode_speed()/encode_levels()`
   不传映射也能拿到占位数字，容易被引用成实测。
   修复方向：删掉隐式默认值，改名为显式的 `placeholder_speed()`；三条对外路径
   必须显式传映射；`encode_levels` 默认拒绝给未标定映射出"唯一编码合格"报告；
   `DriveSpeed.require_measured()` 抛专用 `UnmeasuredSpeedMap`。

3. **提供对齐真实数据的课程接口**
   修复方向：新增 `SpeedCourse.from_model(measured_map, ...)`，按实测映射
   **推导**可达且推进码可分的速度档位与阶段表（不再硬编码 9 档），
   并默认拒绝占位映射；`course.make_plan()` 用推导出的档位出计划。

## 执行方式

- 只在 `team/speed/` 内写文件，只用内建 read/glob/grep/write/edit，无 shell、无联网。
- 分小块改代码，每次 ≤120 行；改完补单测、README、REVIEW2.md。
- **不声称已实测**：本轮依然无法执行测试，交给主控跑。

## 步骤

1. [x] `speed.py`：修 `__init__`/`analytic` + 死区属性（修掉 18 个 ValueError）
2. [x] `speed.py`：占位映射显式化 + 三条路径强制传参 + `require_measured`
3. [x] `speed.py`：`_build_plan` 抽取 + `SpeedCourse` / `course_stages`
4. [x] `speed.py`：`__all__` 更新
5. [x] `test_speed.py`：更新调用点 + 死区/门禁/课程新用例
6. [x] `README.md` 更新；`REVIEW2.md` 交付
