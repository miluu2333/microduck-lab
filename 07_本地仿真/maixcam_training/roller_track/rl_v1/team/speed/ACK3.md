# ACK3 — speed 第三轮实测退回接单

状态: **接单，定位并修复 1 个失败**
输入: `REWORK3.md`（79 项实测中 `test_stage_shape_matches_the_reference` 失败）

## 复现与根因（已静态定位，未运行）

失败用例：`test_stage_shape_matches_the_reference`，循环 `n in (2,3,4,5,8,9,12)`，
报错 `ValueError: level 9 outside SPEED_TARGETS_MPS`。

根因：`SpeedStage.__post_init__` 把"档位必须小于**全局参考** 9 档梯子长度"
写死在校验里：

```python
for i in self.levels:
    if not 0 <= i < len(SPEED_TARGETS_MPS):
        raise ValueError(f"level {i} outside SPEED_TARGETS_MPS")
```

而 `course_stages(n)` 是给**任意长度**的实测梯子生成阶段表的：`n=12` 时
最后一级是 11，构造 `(8, 9, 11)` 时 `level 9` 先撞上这条 9 档上限。
本级错误来自职责错位——**梯子长度是课程属性，不是阶段属性**，
阶段只应持有档位索引；上限必须在知道梯子的地方（课程/分配）检查。

## 修复方案

1. `SpeedStage.__post_init__`：只校验"非空、去重、索引非负、kind 合法"，
   删除对 `SPEED_TARGETS_MPS` 长度的硬绑定。
2. 新增 `check_stages(stages, n_levels)`：在**知道梯子长度**的地方做完整边界
   校验（`0 <= level < n_levels`、非空、去重），并给出带 stage 名的报错。
3. 在正确的位置调用它：
   - 模块导入时对参考阶梯 `STAGES` 用 `len(SPEED_TARGETS_MPS)` 校验（表被改坏就立刻失败）；
   - `course_stages(n)` 返回前用它校验生成表；
   - `SpeedCourse.__post_init__` 校验"阶段 ⊆ 该课程的档位"（直接构造课程也受保护）。
4. `headline_mps` / `describe` 不再假设参考梯子：改成 `headline_level`
   与 `headline_mps(ladder=SPEED_TARGETS_MPS)` / `describe(ladder=...)`，
   课程用自己的 `targets` 调用。
5. 最后一级保证：`course_stages` 的最后一个速度阶段必须包含 `n-1`，
   并补单测覆盖 `n=2..12` 的边界（含"最后一级 = n-1""不含越界索引"）。

## 边界清单（本轮逐条覆盖）

- `n=2,3,4,5,6,7,8,9,12`：每个阶段 `0 <= level < n`，最后速度阶段含 `n-1`；
- `n<2` 报 `ValueError`；
- `check_stages([level == n_levels], n_levels)` 报 `ValueError`；
- `SpeedStage` 允许 9 档梯子之外的索引（它不知道梯子），但 `SpeedCourse`
  直接构造时用坏阶段会被 `__post_init__` 拒绝；
- `stage_mix(stage, n_levels)` 仍对越界档位报错（第二道闸）。

只改 `team/speed/` 内文件；不删测试、不合并测试；本轮同样无法执行，结果交主控复跑。
