# REVIEW3 — speed 第三轮实测退回修复

状态: **已修复，待主控复跑**
输入: `REWORK3.md` —— 79 项实测中 1 错：
`test_stage_shape_matches_the_reference` → `ValueError: level 9 outside SPEED_TARGETS_MPS`
**未实测声明**：本轮依旧没有 shell，修改未经执行；下面写的是实际改了哪些代码，
不是测试结论。

## 1. 根因

`SpeedStage.__post_init__` 把档位上限写死成**全局参考梯子**的长度：

```python
for i in self.levels:
    if not 0 <= i < len(SPEED_TARGETS_MPS):      # 9
        raise ValueError(f"level {i} outside SPEED_TARGETS_MPS")
```

而 `course_stages(n)` 是给**任意长度**的实测梯子生成阶段表的。
用例循环到 `n=12` 时，最后一个速度阶段的档位是 `(8, 9, 11)`，
构造到 `level 9` 就撞上这条 9 档上限。

这是职责错位：**梯子长度属于课程，不属于阶段**。阶段只该携带索引，
上限只能在知道梯子长度的地方校验（`check_stages` / `stage_mix`）。

## 2. 实际修改（`speed.py`）

### 2.1 `SpeedStage`：不再假设梯子长度

- `__post_init__` 只校验：非空、索引去重、**索引非负**、`kind ∈ {speed, skill}`；
  删除对 `len(SPEED_TARGETS_MPS)` 的硬绑定。
- class docstring 写明：上限由 `check_stages` 在知道梯子处校验。
- `headline_mps` 由属性改为**方法** `headline_mps(ladder=SPEED_TARGETS_MPS)`，
  `describe` 改为 `describe(ladder=...)`；两者都先 `check_stages((self,), len(ladder))`，
  越界时抛清晰的 `ValueError` 而不是 `IndexError`。
- 新增 `headline_level` 属性（纯索引，不需要梯子）。

### 2.2 新增 `check_stages(stages, n_levels)`：唯一的边界检查点

校验：梯子长度 > 0、阶段名不重复、阶段非空、索引不重复、`0 <= level < n_levels`，
报错信息带阶段名与梯子长度。调用点：

| 位置 | 校验对象 |
|---|---|
| 模块导入（`STAGES` 定义之后） | 参考阶梯 vs `len(SPEED_TARGETS_MPS)=9` |
| `course_stages(n)` 返回前 | 生成表 vs `n` |
| `SpeedCourse.__post_init__` | 课程自带阶段 vs `len(targets)`（直接构造也受保护） |

### 2.3 `course_stages`：最后一级的保证

- 生成后显式断言"**最后一个速度阶段必须到达 `n-1`**"，
  不满足抛 `RuntimeError`（当前构造保证成立，属防御）；
- 生成表统一经 `check_stages(stages, n)` 复核，`n<2` 仍先报 `ValueError`。
- `n=2..12` 的实际档位（已按分数点手工核对）：

| n | 速度阶段前沿 | 最后速度阶段档位 |
|---|---|---|
| 2 | 0,1 | (0,1) |
| 3 | 0,1,2 | (1,2) |
| 4 | 0,1,2,3 | (2,3) |
| 5 | 0,1,2,3,4 | (3,4) |
| 6 | 0,1,2,3,4,5 | (4,5) |
| 7 | 0,1,2,3,4,6 | (4,5,6) |
| 8 | 0,1,3,4,5,7 | (5,6,7) |
| 9 | 0,1,3,4,6,8 | (6,7,8) |
| 12 | 0,2,4,6,8,11 | (8,9,11) |

  `n=12` 的 `(8,9,11)` 正是原先报错的那一格，现在合法。

### 2.4 `SpeedCourse.describe()`

改为 `s.describe(self.targets)`，用课程自己的梯子换算 m/s，不再回落到参考 9 档。

## 3. 测试（`test_speed.py`，13 类 / 84 用例，净增 5 个，未删任何用例）

- `test_stage_shape_matches_the_reference`（原失败用例，保留并加强）：
  循环扩到 `n ∈ {2,3,4,5,6,7,8,9,12}`；每个 n 显式调用 `sp.check_stages(stages, n)`
  （不抛异常）、断言全部索引 `0 <= i < n`、`max(speed[-1].levels) == n-1`、
  前沿单调且保留上一前沿、`stage_mix` 求和为 1。
- 新增 `TestStageBounds`（5 个用例）：
  - `SpeedStage` 允许 11 这类超出参考梯子的索引（它不知道梯子），拒绝负数/重复/空/非法 kind；
  - `check_stages` 接受 `course_stages(12)`，拒绝 `level == n_levels`、`n_levels == 0`、
    以及把 4 档表塞进 3 档梯子；
  - `stage_mix` 对越界档位报错（第二道闸）；
  - `SpeedCourse` 直接构造时用越界阶段会被 `__post_init__` 拒绝，单档课程报错，合法构造通过；
  - `course_stages(1)` / `course_stages(0)` 报错。
- 受 `headline_mps` 从属性改为方法影响，`test_frontier_advances_and_history_is_kept`
  与 `test_skill_stages` 的 3 处调用点改为 `headline_mps()`——断言强度不变，未删用例。

## 4. 复现（主控执行）

```bash
cd team/speed && python test_speed.py -v
```

预期 84 通过。原先失败的一条现在应该在 `n=12` 上通过。

## 5. 剩余风险

1. **本轮未执行**：修法是把上限检查从阶段挪到梯子所有者，静态推导已覆盖
   `n=2..13` 的分数点取值，但仍需主控确认。
2. `SpeedStage.describe()` / `headline_mps()` 的默认梯子仍是参考 9 档：
   对课程阶段必须传 `ladder=course.targets`，否则会得到清晰的 `ValueError`
   （这是有意的，防止把课程档位当参考档位换算）。
3. `course_stages` 的阶段名固定 6 个（`creep..sprint`），`n` 很大时是
   "前沿合并"而不是"每档一阶段"；档数超过 6 时只有前沿被采样，属既定设计。
4. 未覆盖：`n` 非常大（> 60）时 `marks` 仍只有 6 个前沿，`curve/stop` 取中段;
   语义仍成立，但没有单测专门压这个大 n（当前实测映射最多十几档）。
