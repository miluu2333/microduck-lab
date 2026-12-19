# STATUS — domain（域随机化）子任务

> 状态：**第二轮返工代码已交付（未运行）**。汇报语言中文。
> 上轮 16 世界低摩擦检查由主控跑过并通过；本轮按 `REWORK.md` 做 1024 环境优化、
> 轮轴/路面独立采样、干湿交替混合批次、部分 reset 单测。详见文末第 7 节与 `REVIEW2.md`。
> 工作目录：`rl_v1`；本轮只写 `team/domain/`（未改 `roller_env.py`、`rewards.py`、
> `course.json` 或任何上级/他组文件）。
> 本会话无 shell（Windows ACL 阻塞，`pwsh` 不可用）：代码由内建
> `read/glob/grep/write/edit` 实际落盘，**未运行任何命令、未建仿真、未训练、
> 未跑单测**。下文不报任何实测数值。

## 1. 交付物

| 文件 | 作用 |
|---|---|
| `domain.py` | 主模块：`apply_domain(cfg, level, play=False)`、路面摩擦 reset 事件（1024 优化 + 干湿分组）、分阶段课程、逐环境验证 |
| `test_domain.py` | 单测：档位/课程/`mix` 纯逻辑、假 cfg 改写、两侧摩擦写入与 MuJoCo `max` 陷阱、重置/部分 reset/防串扰、`verify_domain` 正负用例、几何解析；含只在能 import `roller_env` 时运行的真实两世界用例 |
| `README.md` | 接入点、`level` 语义表、复用/改动清单、执行器包络、分阶段/干湿混合与验证用法、限制 |
| `ACK2.md` | 第二轮返工接单 |
| `REVIEW2.md` | 第二轮实际修改、复现命令、剩余风险 |
| `STATUS.md` | 本文件 |

## 2. 任务要求的落点

1. **低摩擦路面 + 轮胎/地面组合摩擦（避免 MuJoCo max 混合无效）**
   - 新增 reset 事件 `surface_friction`：每个环境采一个“地面+轮胎组合 μ”，
     逐世界同时写 `geom_friction[env, ground_geoms, 0]` 与
     `geom_friction[env, 4 个 tire 碰撞 geom, 0]`，两侧同值 ⇒ `max(g,w)` 恰为目标值。
   - 依据：`train_mobility.py::traction_and_ramp` 的注释与写法（地面与脚垫两侧同值），
     以及 MuJoCo 等优先级 geom 的接触摩擦按逐分量 `max` 合成。
   - 只写滑动分量（index 0），torsional/rolling 保持 XML 默认。
   - 绝对赋值（`abs`），不会随 reset 累加漂移。
   - 几何解析 `resolve_geom_ids`：地面取 plane/hfield（本课程是 `terrain` 平面），
     轮胎取 body 名含 `tire|wheel` 的碰撞 geom（回退 ankle/foot 子树）；
     解析不到地面或轮胎**直接抛错**，不静默空转；数量不符（非 4）记 warning 并进验证报告。
2. **轮轴阻力**：复用 `randomize_wheel_friction`（`dr.dof_frictionloss`，passive 轮关节），
   按档位改写 `ranges`（grip 0.0015–0.003 → ice 0.0004–0.001），强制 `operation="abs"`。
3. **质量/质心**：复用 `randomize_mass_inertia`（改 `alpha_range`，0.93–1.07），
   `randomize_com` / `randomize_head_com` 原样复用（参考课程继续爬升），范围记录进账本。
4. **执行器延迟/电压**：只改 `FeetechBamActuatorCfg` 的 `vin_range` 下沿
   （不低于 `vin_min=5.4`，上沿永不抬高，最多 6.15）与 `delay_min/max_lag`
   （上限 6+2·level，硬上限 8 物理步 = 40 ms），并保留 play 已钉值。
   **不写** `kp_fw`、`forcerange`、`max_current`、`ctrlrange`、`vin_min`。
5. **推扰**：复用 `push_robot`，`velocity_range` ±0.20 → ±0.25 m/s；play 删除。
6. **IMU**：复用 actor 的 `base_ang_vel` / `projected_gravity` 的
   `*_imu_misaligned` 观测，`max_angle_deg` 6° → 8°；若函数被换回真值版本会报错。
7. **动作偏差**：复用 `encoder_bias`（±0.015 → ±0.0225）并确保 actor `joint_pos`
   的 `biased=True`（critic 不动）。
8. **复用优先、缺失即报错**：必需项 `randomize_wheel_friction`、`randomize_com`、
   `randomize_head_com`、`randomize_mass_inertia`、`encoder_bias`、`reset_base`
   （训练时另有 `push_robot`）缺失会抛 `RuntimeError` 并列出名字。
9. **低摩擦分阶段**：`level` 支持 float / 具名路面 / `"curriculum"` /
   带 `stages` 的 dict；课程项 `domain_surface_stage` 按 `env.common_step_counter`
   同时下调路面 μ 与轮轴阻力；第一个 episode 就用第一段。
10. **逐环境验证**：`verify_domain(env)` 回读模型真值，校验
    两侧一致、max 混合后等于目标、逐环境落在**各自采样时**的范围内、环境间确有差异
    （训练）/唯一（play）、轮轴阻力逐轮采样、执行器包络与额定上限未越界、
    play 已撤推扰并钉值。返回可写进 REPORT 的每环境 `friction`/`effective_mu`/`bearing`。
    未 reset 无账本时明确报 `no domain ledger`。
11. **不改变执行器额定上限**：模块不触碰任何额定项；`verify_domain` 把
    `vin_hi`、`kp_fw`、`vin_min` 与首次调用快照比对，异常即失败。
12. **play**：路面 μ 与轮轴阻力钉单值、撤推扰、不装课程、保留调用方已钉的
    电压/延迟（`roller_env` play 设 6.0 V / 4 步）。
13. **幂等**：电压/延迟带始终从首次调用记录的 nominal 快照重算，重复调用不会二次下陷。

## 3. 只读证据（本轮实际读过）

- 本组任务：`team/domain/TASK.md`、`team/dispatch.ps1`。
- 本仓库：`roller_env.py`（现有事件、`make_cfg` 与 play 分支、执行器字段）、
  `test_roller_env.py`、`course.json`（`wheel_friction_nm`、`vin_v`、`motor_lag_ms`）、
  `HANDOFF.md`、`STATUS.md`、`test_rewards.py`。
- 训练源（只读）：`microduck_velocity_rollers_env_cfg.py`（全部 DR 事件与范围）、
  `microduck_velocity_swizzle_env_cfg.py`、`microduck_hd1910_env_cfg.py`、
  `actuator/feetech_bam.py`、`actuator/friction_dr_bam.py`、
  `tasks/mdp.py`（`randomize_com`、`randomize_mass_and_inertia`、`randomize_bam_friction`、
  `wheel_friction_curriculum`、`com_range_curriculum`、IMU 错位观测、BAM 摩擦字段扩展）、
  `robot/microduck/robot_allcollisions_rollers.xml`（4 个 `tire*` body、
  `passive_*_wheel` 关节、无 geom `friction` 属性即默认 1.0）。
- 参考：`maixcam_training/train_mobility.py::traction_and_ramp`。
- mjlab 行为核对（本地源码副本）：`managers/event_manager.py`
  （`requires_model_fields` 写 `func.model_fields`、`EventManager` 汇总后
  `sim.expand_model_fields`、reset 事件以 `func(env, env_ids, **params)` 调用）、
  `envs/mdp/dr/joint.py`（`dof_frictionloss` 别名、`use_address`）、
  `envs/mdp/dr/_core.py`（逐世界 `model_field[env_grid, entity_grid, axis]` 写）、
  `terrains/terrain_entity.py`（`terrain` 平面 geom）、`sim/sim_data.py`
  （`TorchArray`/`ModelBridge` 支持 `__getitem__`/`__setitem__`）。
- 未读：任何他组目录、凭据、日志；未联网、未起进程、未上机。

## 4. 主控集成方式（唯一需要改 `roller_env.py` 的地方）

```python
import domain   # 文件在 team/domain/domain.py；需把该目录加入 PYTHONPATH 或复制/软链
...
def make_cfg(play=False, stage="angle", vision=False):
    ...
    level = os.environ.get("ROLLER_DOMAIN_LEVEL", "low")   # 或 float，如 0.5 / "curriculum"
    domain.apply_domain(cfg, level, play=play)
    return cfg
```

- `team/domain` 不在 `run_roller.sh` 的 PYTHONPATH 中，需要主控决定：
  加入 `PYTHONPATH`、或把 `domain.py` 复制进 `rl_v1/`（本轮按任务只写 team/domain，未复制）。
- 训练后做一次 DR 证据采集并写 REPORT：

```python
cfg = roller_env.make_cfg(play=False); domain.apply_domain(cfg, "low")
env = ManagerBasedRlEnv(cfg, device=...); env.reset()
report = domain.verify_domain(env, expected=0.5)   # strict，失败抛 AssertionError
json.dump(report, open("reports/domain_low.json", "w"), indent=2)
```

## 5. 未完成 / 未验证（如实）

- **未运行** `python -m unittest test_domain`、`run_roller.sh test`、未建 env：
  `geom_friction` 逐世界写入、`terrain` plane 与 4 个 tire geom 的解析、
  `delay_min/max_lag` / `vin_range` 在 venv 版本 `FeetechBamActuatorCfg` 上的可写性，
  都按训练源既有写法与本地 mjlab 源码核对，但**没有实跑证据**。
- 摩擦/轮轴/电压档位是参考实现 + `course.json` 推出的**仿真参数**，不是实测真值；
  `hardware_approved` 仍为 false。
- 真实 Unity 赛道材料尚未映射到 `level`；hfield 地形只在几何解析里预留。
- `verify_domain` 若在课程中途、只部分 reset 后调用，会对未重采样的世界使用其
  “采样时范围”（已按环境记录），因此不会误报；但仍建议在整环境 `reset()` 后采集证据。
- 未与 `speed`/`judge` 组联调（按要求不读他组目录）；若他们的 2 m/s 课程需要
  per-stage 摩擦联动，可在 `stages` 里显式给出 `friction/bearing`。

## 6. 风险与回退

- 若 `roller_env` 的 play 分支在 `apply_domain` **之后**运行，它会用 6.0 V/4 步覆盖
  本模块的包络值：两者都在合法包络内，且模块 play 分支本来也会钉值，行为一致。
- 若未来把地面换成 box/hfield 或改 body 命名，地面/轮胎解析有回退规则与显式报错；
  真出现“找不到”会在 reset 时立刻抛错，而不是静默不随机化。
- 若 mjlab 版本没有 `requires_model_fields("geom_friction")` 机制，`apply_domain`
  会直接报错提示，不会带着“没扩到逐世界”的假 DR 开训。

## 7. 第二轮返工（按 `REWORK.md`）

已完成（代码，未运行）：

1. **1024 重置优化**：`env_ids.tolist()` 已从重置路径删除；几何索引/`all_idx`/
   账本张量/band 表/静态账本键全部一次性缓存；单一路面走无 gather/无取模快路径；
   `write_surface_friction` 直接吃设备张量。
2. **轮轴与路面独立采样**：新增 `bearing_level`（默认 0，独立于 `level`）；
   路面 μ 用本模块随机流、轮轴用参考 `dr.dof_frictionloss` 随机流；
   `verify_domain` 新增 `bearing_not_mirrored` 拒绝耦合实现。
3. **干湿交替混合批次**：`{"mix": ["dry","wet"]}`（或显式区间）按 `env_id % 组数`
   分组，每个 env 只在自己 reset 时轮换；课程 stage 也可带 mix。
4. **单测**：新增 `TestSurfaceReset`（混合组覆盖与轮换、`alternate=False`、
   部分 reset 隔离/防串扰、钉值、账本张量只分配一次、重置源码无 `.tolist()`），
   以及 `TestVerify` 的混合组/轮轴耦合负例；更新既有用例。
5. `verify_domain` 增加 `mix_groups_present`、`per_env["group"]`、按组钉值判定；
   部分 reset 时组覆盖不足只记 `partial batch` warning，不误判失败。

仍未运行：本会话无 shell，所有测试结果未知；主控复现命令见 `REVIEW2.md`。

