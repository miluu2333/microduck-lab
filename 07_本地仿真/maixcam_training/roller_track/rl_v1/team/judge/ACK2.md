# ACK2 — judge 第二轮返工

已读 `team/judge/REWORK.md`。接单，只改 `team/judge/` 下文件，只用内置文件工具，
不跑 shell、不训练、不碰其他组/集成目录、不放宽门槛、不删测试、不替换原赛道。

## 主控回归的 3 项失败与对应修复

1. `test_no_vision_declaration_fails`
   - 根因候选：`vision_hz` 被单独当成视觉证据，只删 `vision` 仍会通过。
   - 修复：视觉声明必须来自显式 `vision=true` / `camera` / `control_source=vision`；
     `vision_hz` 只作为频率信息，**不能**单独作为视觉声明。
   - 同时按“逐帧有效性”加严：轨迹必须提供逐帧 `vision_ok`（或 `vision_lost`），
     缺失即 `vision_frames` 失败，不再以“仅按 meta 判定”放行。

2. `test_off_road_shift_fails_mask`
   - 根因候选：起终点/计时失败时提前 return，导致路面越界没有进入报告。
   - 修复：把路面掩码、横向走廊、高度、跌倒、逐帧视觉这些**边界项**移到
     起终点早退之前，用可用的 `i_start..check_end` 计算；即使未过终点，
     只要轨迹离开路面，`road_mask` 也必须出现在 `failed_checks` 里。

3. `test_perfect_lap_on_real_route_passes`
   - 根因候选：上一轮 JSON 的 `lap_length_m` 实际是**水平弧长** 49.415546 m，
     采样端点若用 3D 弧长或把终点重复一帧，进度/里程/末帧速度会不一致。
   - 修复：参考路线、采样、检查点偏移统一用二维水平弧长；测试生成器显式保证
     时间严格递增、终点只出现一次、末段差分正确；集成测试核对
     `lap_length_m ≈ 49.415546`。

## 计划

- [x] 收紧 `_vision_evidence`，移除 `vision_hz` 单独放行。
- [x] `vision_frames` 缺逐帧标志即失败。
- [x] 重排 `judge()`：边界项先算、后早退，杜绝漏报越界。
- [x] 加固 `lap_data` 终点/差分与二维长度断言。
- [x] 新增回归测试（不删旧测试）：仅 hz 不算视觉、缺逐帧视觉失败、
      无终点但越野仍报 road、二维长度。
- [x] `REVIEW2.md` 记录实际修改、复现测试、剩余风险。

不声称已实测；本会话无 shell，测试仍由主控执行。
