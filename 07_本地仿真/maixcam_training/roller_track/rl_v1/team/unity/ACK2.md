# ACK2 — 第二轮验收接单

- 接单时间：本轮（第二轮），工作目录 rl_v1。
- 只改 `team/unity/` 下文件；只用内建 read/glob/grep/write/edit；不调 shell、不跑训练、
  不读凭据、不联网、不碰其他组或集成目录。
- 主控负责执行测试；本轮不声称任何实测结果。
- 分小块提交，每次写入不超过 120 行。

## 本轮要修的真实集成问题（逐项对应 REWORK.md）

1. **`spec.body()` 可能返回 None**：现在只 catch 异常，`None` 会继续 `.geoms` 崩。
   改为：body 为 None 或取不到时回退 `worldbody`；删除平面失败也要能报清楚。
2. **hfield `base` 语义**：`size[3]` 是高度场底座（正厚度），不是把地面整体抬高。
   修正数组归一化与 geom z 的换算，让碰撞面 = `route` 栅格高度；不再用
   “base=0 就等于把地面压回 0”这种说法，改写常量与注释，必要时给 geom 加 z 偏移。
3. **摩擦 geom 选错**：`left_foot_collision/right_foot_collision` 是步态机器人的脚，
   轮滑上没有。改为按 body/geom 名字匹配 `passive_*wheel`，并断言恰好 4 个被动轮。
4. **command 初始化早于 action_manager**：`_action_dim(env)` 在命令项 `__init__`
   里访问 `env.action_manager.action`，而命令管理器可能先于动作管理器创建。
   改为惰性初始化 `prev_action`，只在 reward/resample 时按需取维度。
5. **视觉不得泄漏真值**：把观测命令的组装拆成纯函数（可用单测覆盖）：
   `vision=True` 时观测只能是相机估计；丢线≥3 帧归零；**失帧绝不回退真值**。
   真值只留在 `cache["truth_error"]`/奖励/评估。
6. **真实短测脚本**：新增 `smoke_unity.py`，用现有 `roller_env.make_cfg` +
   `unity.apply_unity` 建 2 个环境跑几十步并打印摘要，供主控直接执行。

## 交付

- `ACK2.md`（本文件）
- 代码修改：`unity.py`（分块小改）、`test_unity.py`（补不依赖 GPU 的纯函数测试）
- `smoke_unity.py`（真实短测脚本）
- `REVIEW2.md`（实际修改、复现测试步骤、剩余风险）
