# STATUS — unity 子任务

## 第三轮（REWORK3，实测退回）

**已修两处实测问题，未执行任何命令。** 详见 `REVIEW3.md`：

* `_speed_profile()` 末尾的 `clip(limit, V_MIN, ...)` 把低于 0.25 的弯道限速抬到
  `V_MIN`，导致剖面超过 `sqrt(A_LAT/|κ|)` 曲率上限（实测失败点）。改为几何剖面只截
  `[0, MAX_SPEED]`，`V_MIN` 只做课程目标下限；单测改成断言
  `limit ≤ min(curvature_cap, MAX_SPEED)`，并新增"曲率上限低于 V_MIN 处必须低于 V_MIN"
  的回归断言。
* `APP_ROOT` 原来取 `RL_V1.parent`（`roller_track`），原始资产在**上两级**
  （`maixcam_training/unity_track`）。新增 `_asset_root()` 按实际文件定位并优先上两级；
  单测断言 `APP_ROOT != RL_V1.parent` 且原始 npz 存在（该测试不 skip）。
* 加载改为严格模式：显式路径/环境变量必须存在、错误 npz 直接报错、相对路径按
  cwd/rl_v1/APP_ROOT/本目录解析、`apply_unity` 把已解析的绝对路径传给 startup 事件；
  `test_unity.py` 在设置了 `MICRODUCK_UNITY_LAP` 却加载失败时导入期直接抛错（不再全绿 skip）。

新增文件：`ACK3.md`、`REVIEW3.md`。

## 第二轮（REWORK）

**已按 REWORK.md 完成六项修复，仍未执行任何代码。** 详见 `REVIEW2.md`：

* `spec.body()` 返回 `None` 时回退 `worldbody`；
* hfield 改成“正的底座厚度 + 栅格实际高度跨度 + 归一化数据”，并新增
  `check_surface()` 用 `mj_ray` 实测编译后地表（不再靠推测 base 语义）；
* 摩擦改写到四个 `passive_*wheel` 所在 body 的碰撞 geom，并断言恰好 4 轮；
* command 的 `prev_action` 惰性分配，不再在 `__init__` 里碰 action_manager；
* 视觉观测改由 `observed_heading`/`vision_gate` 组装，`vision=True` 时结构上拿不到真值，
  丢帧一律归零；`vision_proxy` 合约改为 `fn(env) -> (estimate, lost)`；
* 新增 `smoke_unity.py`（用现有 `roller_env.make_cfg` 跑 60 步并打印 JSON 摘要）。

新增文件：`ACK2.md`、`REVIEW2.md`、`smoke_unity.py`；`test_unity.py` 增加
`TestVisionGate` 与 Part B 的“四轮摩擦 / 地表射线一致性”测试。

## 第一轮状态

**交付完成（代码 + 测试 + 说明），未执行任何 Python/仿真。**
本轮按 TASK.md 要求，只用内建 read/glob/grep/write/edit，不跑 shell、不启进程、
不联网、不读凭据日志、不读其他组目录、不改上级文件。所有新增内容都在 `team/unity/` 内。

## 交付物

| 文件 | 行数 | 内容 |
| --- | --- | --- |
| `team/unity/unity.py` | ~1620 | 主模块：赛道几何解析、1 cm→2 cm 碰撞高度场、真实坡道、分段/整圈初态、带符号横向偏差、局部进度与整圈计数、局部地形高度跌倒/出界、课程、命令项、奖励桥、视觉估计、`apply_unity(cfg, ...)` 集成接口 |
| `team/unity/test_unity.py` | ~375 | Part A 纯 numpy（读真实 npz，几何/限速/投影符号/里程/分段/课程/出生覆盖/跌倒/相机成图与检测方向）；Part B 需 mjlab，自动 skip |
| `team/unity/README.md` | — | 坐标与资产、常量、接口契约、集成步骤、测试方法、未验证项 |
| `team/unity/STATUS.md` | — | 本文件 |

## 依赖的只读资产（未修改）

* `../../unity_track/unity_track0_lap.npz`（相对本目录，即 `rl_v1/unity_track/`）：
  当前实际位于 `maixcam_training/unity_track/`，已作为回退路径找到。
  加载顺序：显式 `lap_path` → `MICRODUCK_UNITY_LAP` → `rl_v1/unity_track/` →
  `maixcam_training/unity_track/` → 本目录。
* `../../unity_track/wide_track_vision.py`（视觉阶段检测器，只读加载，不复制）。
* 参考实现 `../../train_unity_track.py` 与本目录 `roller_env.py` / `rewards.py` /
  `roller_course.py`：只读参考，未改动。

## 实现要点（对应 TASK 的每项）

1. **碰撞高度场**：`add_track()` 抽 1 cm 栅格到 2 cm `hfield`，删除 `terrain` body 的平面，
   `base_z=0`（参考实现是 0.06，会多 6 cm 落差）；可见路面烘焙为纹理。
2. **真实坡道**：坡道来自 `height` 栅格本身（+154.8 mm、±18.4°），没有另加 box。
3. **分段初态 / 整圈初态**：28 个检查点自动分段并打标签
   `flat/arc_left/arc_right/ramp_up/ramp_down`；`spawn_plan()` 确定性轮转覆盖，
   整圈阶段轮转全部检查点；每回合目标速度 = 上限 ×[0.85,1.0]。
4. **赛道偏差**：`offset` 带符号（m，左正），由路线切线叉乘残差得到；
   出生的 ±3 cm 横向偏差用于恢复训练。
5. **局部进度**：`idx`（±15 点局部搜索）、`mileage`、`progress`、`lap_count`、
   每步沿路速度 `Δmileage/dt`。
6. **跌倒/出界**：`z - height_at(x,y) < 0.075` 或倾覆或 NaN；出界用 3 cm 膨胀路面 +
   栅格外 + 掉地，5 步宽限。都为真实失败，不含超时。
7. **课程**：`flat 0.9 → arcs 1.3 → ramp 1.6 → lap 1.9 → fast 2.1 m/s`，
   只用 `common_step_counter`，无随机；总长 `FULL_STEPS=4e6` 可配。
8. **集成接口**：`apply_unity(cfg, ...)` 原地挂 `scene.spec_fn`（链式）、
   startup/reset 事件、两项 termination、命令项（保持 obs[48:51] 契约、
   61→14 不变）、单个奖励项（复用 `rewards.py` 的 `reward(Batch, dt)`，
   `TrackBatch` 字段与 `rewards.Batch` 同名）、`sim` 上限、`episode_s`。
9. **真值不当视觉控制**：`vision=True` 时 obs 里是栅格相机 + `wide_track_vision`
   的估计（25 Hz、丢 3 帧撤推进）；真值只在奖励/评估。也支持
   `env.vision_proxy` 注入别的估计器。

## 已做 / 未做

* 已做：静态通读全部源码，核对 npz 字段（`build_track_lap.py` 确认
  `road/height/origin/step/route/checkpoint_indices` 与 `[行=y, 列=x]` 朝向）、
  核对坡度/曲率/限速公式与坐标符号、核对 `roller_env` 的 61→14 与奖励契约、
  逐段自检语法与数值边界。写完又通读复核了一遍。
* **未做（如实说明）**：没有执行 `python -m unittest test_unity`，也没有构建 mjlab 环境。
  因此 Part A 的数值断言与 Part B 的 mjlab 路径都还没有运行证据；
  高度场编译、startup/reset 事件顺序、`geom_friction` 批量写入、
  `write_root_link_pose_to_sim`、`rewards.py` Batch 对接只做了静态核对。
  2 m/s 平均圈速没有任何实测结论，按要求不虚报。

## 交给主控的集成步骤

```python
import unity
cfg = roller_env.make_cfg(play=False, stage="angle")
cfg = unity.apply_unity(cfg, episode_s=32.0, vision=False)
```

建议先跑 `python -m unittest test_unity -v`：
Part A 在没有 GPU/仿真时也应通过；Part B 会在训练环境里检查高度场、事件、
出生点、命令/奖励契约与局部 reset 隔离。若 Part B 报
`env origins are non-zero`，说明 `scene.env_spacing` 没被设成 0，
高度场是绝对坐标，需要保持 0（与 `train_unity_track.py` 一致）。

## 已知风险 / 下一步

1. 若首次集成时机器人从地面“掉一下”，检查 `STAND_Z`（默认 0.1335）与
   `hfield base` 是否被别的模块改回 0.06。
2. 低摩擦下坡道牵引可能不足：`V_UPHILL=1.1`、`A_LAT_MAX=3.0`、`V_CREST=1.2`
   都是可调常数，训练出现坡道反复失败时先收紧它们，再考虑改课程。
3. 相机环岛检测仍是已知弱项（参考 README：两处环岛 0/13、2/13），
   `vision=True` 只代表“方向输入不再用真值”，不代表视觉策略验收通过。
4. 需要主控按实测重标 `drive→speed`（`obs[48]` 现在按
   `0.6 * v / max_speed` 归一化，不是实测映射）。
