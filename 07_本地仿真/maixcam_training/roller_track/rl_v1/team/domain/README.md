# domain.py — 轮滑低摩擦域随机化模块

面向 `rl_v1/roller_env.py` 的域随机化（DR）子模块。目标：让策略在**真实低摩擦路面**
上整圈 2 m/s 稳定巡航，而不是只在 XML 默认摩擦（1.0）的仿真里滑得动。

只写 `team/domain/`，未改 `roller_env.py`、`rewards.py`、`course.json` 等任何既有文件。
本会话无 shell：**所有代码已落盘，但一条命令都没运行**（见 `STATUS.md`）。

---

## 1. 接入（唯一改动点）

在 `roller_env.make_cfg` 返回之前调用一次：

```python
# roller_env.py 顶部（二选一：把 team/domain 放到 PYTHONPATH，或下面两行）
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent / "team" / "domain"))
import domain

def make_cfg(play: bool = False, stage: str = "angle", vision: bool = False):
    ...
    if play:
        ...
    # 放在 return 之前；play 分支之后也可以（见 §7 的钉值规则）
    domain.apply_domain(cfg, level, play=play)
    return cfg
```

`level` 由主控决定，建议从课程/环境变量取，例如：

```python
level = os.environ.get("ROLLER_DOMAIN_LEVEL", "low")   # 或 float，如 0.5
```

`apply_domain` 直接修改并返回 cfg，可重复调用（幂等：电压下沿不会二次下陷）。
它**不会**改 `cfg.actions`、`cfg.rewards`、`cfg.terminations`、执行器额定上限。

---

## 2. `level` 语义

| 写法 | 含义 |
|---|---|
| `0.0`…`1.0` | 连续档位：0 抓地 → 1 极滑（在锚点之间线性插值），只作用于**路面** |
| `"grip"` / `"smooth"` / `"low"` / `"slick"` / `"ice"` | 具名路面，等价于 0.0 / 0.25 / 0.5 / 0.75 / 1.0 |
| 别名 | `nominal/default/dry/high`→grip，`mid/medium`→smooth，`wet/damp`→low，`very_low/slippery`→slick，`min/icy`→ice |
| `"curriculum"` | 装默认五段低摩擦课程（训练步 0→2000 迭代，`24 steps/iter`） |
| `{"level": 0.5, "friction": (0.18, 0.28), ...}` | 先取 `level`，再覆盖任意数值字段（`friction/bands/bearing/bearing_level/delay/push_mps/imu_deg/encoder_bias/mass_scale/vin_sag_v/vin_drop_gain/alternate`） |
| `{"mix": ["dry", "wet"]}` | **干湿交替混合批次**：同一批环境里按 `env_id % 组数` 分组，每个 env 每次 reset 轮换一组 |
| `{"total_steps": N, "stages": [...]}` | 自定义分阶段，见 §5 |

路面档位（组合滑动摩擦 μ；轮轴阻力是**独立档位**，默认 `bearing_level = 0`，
不随路面档位变化；需要联动时显式传 `bearing_level`）：

| 档位 | level | 地面+轮胎 μ | `bearing_level` 对应的轮轴阻力（N·m） |
|---|---|---|---|
| grip | 0.00 | 0.55–0.80 | 0.0015–0.0030（默认） |
| smooth | 0.25 | 0.35–0.55 | 0.0012–0.0026 |
| low | 0.50 | 0.20–0.35 | 0.0009–0.0020 |
| slick | 0.75 | 0.10–0.20 | 0.0006–0.0015 |
| ice | 1.00 | 0.04–0.10 | 0.0004–0.0010 |

干/湿预设：`MIX_PRESETS["dry"] = (0.35, 0.55)`、`MIX_PRESETS["wet"] = (0.10, 0.20)`，
也可直接给 `(lo, hi)`。摩擦档位是**仿真参数**，不是实测真值；`course.json` 的
`wheel_friction_nm` [0.0015, 0.003] 作为默认（grip）轮轴档沿用。硬件准入仍为 false。

---

## 3. 最关键的一点：MuJoCo 摩擦取两侧 `max`

MuJoCo 对等优先级两个 geom 的接触，滑动摩擦系数按**逐分量取大**（`max(g1,g2)`）合成。
所以：

* 只改轮胎、地面仍是 XML 默认 1.0 → 接触摩擦 = max(1.0, 0.2) = **1.0**，随机化完全无效；
* 只改地面、轮胎仍是 1.0 → 同样无效。

本模块因此**每个环境采一个“地面+轮胎组合”μ，并把同一个值同时写进**
`geom_friction[env, ground_geom, 0]` 与 `geom_friction[env, 4 个轮胎 geom, 0]`，
使 `max()` 恰好等于目标 μ。写的是**绝对赋值**，不是累加，逐次 reset 不会漂移。
Torsional/rolling 两个分量（index 1/2）保持 XML 默认，不额外引入滚阻。

参考实现：`maixcam_training/train_mobility.py::traction_and_ramp`
（同样对地面与 PLA 脚垫两侧写同值，并逐世界写 `env.sim.model.geom_friction`）。

### 1024 环境的重置路径

reset 事件是热路径，第二轮已把每次 reset 的**主机同步与重复分配**拿掉：

* 不再调用 `env_ids.tolist()`；`_index_tensor` 直接复用设备上的 long 张量，
  必要时只做一次 dtype/device 转换；
* 几何 id、`all_idx`、地面/轮胎索引张量、账本张量（`friction` / `sampled_range` /
  `group` / `sample_group`）、band 表都在环境生命周期内**只分配一次**；
  静态账本键（geom 名、warnings、plan 等）也只写一次；
* 单一路面（`n_bands == 1`，1024 环境最常见）走快路径：不 gather、不取模、
  不 copy 组号，只采一次 `rand(n)` 再原地 `mul_/add_`；
* band 表内容不变时（同一档位/课程阶段）不重建张量；课程改档时才重建一次。

`test_domain.py` 用 `inspect.getsource` 守住“重置路径无 `.tolist()`”，并用
`test_ledger_and_index_tensors_are_allocated_once` 断言 10 次 reset 期间张量对象 id 不变。

---

## 4. 复用与改动的既有 DR 项

新增只有一项：`surface_friction`（reset 事件）。

| 项目 | 来源事件/项 | 本模块动作 |
|---|---|---|
| 路面+轮胎摩擦 | **新增** `surface_friction` | 逐环境采样、两侧同值写入、记录账本；支持干湿分组 |
| 轮轴阻力 | `randomize_wheel_friction`（`dr.dof_frictionloss`，passive wheel 关节） | 改写 `ranges`（来自独立的 `bearing_level`），强制 `operation="abs"`（不累加） |
| 质量/惯量 | `randomize_mass_inertia`（`dr.pseudo_inertia`） | 改写 `alpha_range`（0.95–1.05 → 0.93–1.07） |
| 质心 | `randomize_com` / `randomize_head_com` | 原样复用（课程仍按参考实现爬升），仅记录范围 |
| 关节摩擦/armature | `randomize_joint_friction` / `randomize_armature` | 原样复用 |
| 动作偏差 | `encoder_bias` + actor `joint_pos.params["biased"]` | 偏差带宽 ±0.015 → ±0.0225（随 level） |
| 推扰 | `push_robot`（interval，`push_by_setting_velocity`） | 幅值 ±0.20 → ±0.25 m/s（随 level） |
| IMU 安装错位 | actor `base_ang_vel` / `projected_gravity` 的 `*_imu_misaligned` | `max_angle_deg` 6° → 8°（随 level） |
| 执行器延迟/电压 | `FeetechBamActuatorCfg` | 见 §6 |

缺失任何必需的参考事件（`encoder_bias`、`randomize_wheel_friction`、`randomize_com`、
`randomize_head_com`、`randomize_mass_inertia`、`reset_base`，训练时还有 `push_robot`）
会**直接抛错并列出缺失项**，不会静默降级。IMU 观测项若被换回非 `*_imu_misaligned`
函数也会报错，避免“假装随机化”。

**路面与轮轴独立采样**：路面 μ 的档位由 `level` 决定、由本模块自己的随机流采样；
轮轴阻力档位由 `bearing_level` 独立决定、由参考 `dr.dof_frictionloss` 自己的随机流
逐环境逐轮采样。两者不共用随机数、不互相派生。需要联动时显式传
`{"level": L, "bearing_level": L}`。`verify_domain` 的 `bearing_not_mirrored`
会把“轮轴值照抄路面值”的耦合实现判为失败。

---

## 5. 低摩擦分阶段（课程）

```python
# 默认五段：0 → 2000 迭代，每段 25%
domain.apply_domain(cfg, "curriculum", play=play)

# 自定义：step 是 env.common_step_counter（≈ 迭代数 × 24）
domain.apply_domain(cfg, {"total_steps": 48000, "stages": [
    {"step": 0,     "level": "grip"},
    {"step": 12000, "level": "smooth"},
    {"step": 24000, "level": "low"},
    {"step": 36000, "level": "slick", "bearing": (0.0005, 0.0012)},
    {"step": 48000, "level": "ice"},
]}, play=play)
```

课程项名 `domain_surface_stage`，按 `env.common_step_counter` 同时下调
`surface_friction.params["friction_bands"]`（以及兼容用的 `friction_range`）与
`randomize_wheel_friction.params["ranges"]`
（写 EventManager 的实时 term cfg，和参考的 `wheel_friction_curriculum` 一致）。
**第一个 episode 就用第一段**，不是 level 0 的默认值。
注意 `roller_env` 的 `play` 分支会 `cfg.curriculum.clear()`，play 时不装课程。
每个 stage 也可以带自己的 `mix` / `bearing_level`，例如：

```python
{"step": 12000, "level": 0.4, "mix": ["dry", "wet"], "bearing_level": 0.75}
```

### 干湿交替混合批次（训练）

```python
# 同一批 1024 环境里，奇偶 env 分别落在 dry / wet；每个 env 每次 reset 轮换一组。
domain.apply_domain(cfg, {"level": 0.5, "mix": ["dry", "wet"]}, play=play)
```

分组是 `env_id % 组数`（初始），之后每个 env 只在**自己实际 reset** 时前进一组；
未 reset 的世界保持原组与原值（无串扰）。因此任意 minibatch 都同时含干/湿两种路面，
长期看每个 env 都经历过所有组。`mix` 也可直接给数值区间：
`{"mix": [(0.35, 0.55), (0.10, 0.20)]}`。

---

## 6. 执行器电压/延迟：只动包络，不动额定上限

`level` 只允许：

* `vin_range` **下沿**下探（每级 0.3 V，下限 `max(vin_min, 5.4 V)`）；
  **上沿永不抬高**，最多等于配置值（`5.7–6.15 V`）：`ice` 时为 `5.4–6.15 V`；
* `delay_min/max_lag` 上限 `6 + 2·level`，硬上限 8 个物理步（40 ms = 2 个控制步）；
  下沿不低于 1；
* `vin_drop_gain_range` 上限 0.20 → 0.35（供电压跌落模型用）。

**不写** `kp_fw`、`forcerange`、`max_current`、`ctrlrange`、`vin_min`、`json_path`。
`verify_domain` 会把 `kp_fw`/`vin_min`/`vin` 上沿与首次调用时的 nominal 快照比对，
越界会失败。

延迟在 `Actuator.initialize()` 时构造 `DelayBuffer`，所以必须在建 env **之前**
（`make_cfg` 内）设置，本模块的接入点满足这一点。

---

## 7. `play=True`

* 每个路面 band **各自钉成单值**（组内中值），并关闭组轮换：同一 env 的多次试验
  始终在同一干/湿路面，只有初态/传感器噪声不同；
* 轮轴阻力同样钉成单值；
* 删除 `push_robot`（若 `roller_env` 已先删则无事发生）；
* 不装课程；
* 若调用方已把 `vin_range` / `delay` 钉成单值（`roller_env` 的 play 会设 6.0 V / 4 步），
  **保持不动**；否则也钉成单值。

因此 `play` 前后调用顺序都不会破坏既有钉值。

---

## 8. 逐环境验证：`verify_domain`

```python
import domain
cfg = roller_env.make_cfg(play=False, stage="angle")
domain.apply_domain(cfg, "low", play=False)
env = ManagerBasedRlEnv(cfg, device=...)
env.reset()
report = domain.verify_domain(env, expected=0.5)   # strict=True 默认，失败抛 AssertionError
print(report["per_env"]["friction"])               # 每个世界的真实 μ
```

它读的是**模型真值**（`env.sim.model.geom_friction` / `dof_frictionloss`），不是
账本自说自话。核心检查：

1. `ground_written_consistently` / `tyre_written_consistently`：同一世界内地面各 geom、
   四个轮胎之间取值一致；
2. `both_sides_equal_to_sample`：两侧都等于账本里的采样值；
3. `max_mixing_effective`：`max(地面, 轮胎)` 恰等于目标 μ——**一侧没写就会在这里暴露**；
4. `friction_in_range`：**每个世界**都落回它采样时所在的那个 band（课程/分组切换
   后也不会拿新范围去误判未重采样的世界）；
5. `mix_groups_present`：全量 batch 里每个干/湿组都真的出现（部分 reset 时降级为
   `partial batch` warning，不误判失败）；
6. `per_env_spread`：训练时不同世界确有差异；play/钉值时每个组至多一个值；
7. `bearing_in_range` / `bearing_per_wheel_spread`：四个轮轴阻力逐环境、逐轮采样；
8. `bearing_not_mirrored`：轮轴采样不得等于路面采样（独立采样，防耦合）；
9. `vin_envelope` / `delay_envelope` / `rated_vin_hi` / `rated_kp_fw` / `rated_vin_min`：
   包络与额定上限；
10. `push_present_in_train` / `push_removed_in_play` / `surface_pinned_in_play`。

`report["per_env"]` 现在含 `friction`（模型真值）、`ledger_friction`、`effective_mu`、
`group`（干/湿组号）、`sampled_range`、`bearing`；`report["friction_bands"]` 与
`report["n_bands"]` 记录当前分组。建议把整份 JSON 存进 `reports/` 作为 1024 环境
DR 生效的证据。

`verify_domain` 必须在 `apply_domain` 之后且至少 `env.reset()` 之后调用；
若从未采样，会明确报 `no domain ledger`。

---

## 9. 测试

```bash
cd team/domain
python -m unittest test_domain -v
# 或
python team/domain/test_domain.py -v
```

* 纯逻辑层（不依赖 mjlab）：档位插值、上下界、覆盖解析、干/湿 `mix`、
  轮轴 `bearing_level` 独立、课程表（含 stage 级 mix）、配置改写、
  两侧写入、MuJoCo `max` 陷阱、`verify_domain` 的正/负用例；
* 重置层（假 env + stub mujoco）：混合批次分组与轮换、`alternate=False`、
  **部分 reset 隔离/防串扰**、钉值组、账本/索引张量只分配一次、
  重置源码无 `.tolist()`；
* 真实环境用例（`TestRealEnv`）在能 import `roller_env` 时运行：起两个真实世界、
  reset 后验证采样进入 `geom_friction`，并检查世界间有差异；
  无 mjlab/venv 时自动 skip。

**本会话未运行任何测试**（无 shell），结果未知，请主控在 WSL venv 中执行。

---

## 10. 已知限制（如实）

1. 摩擦/轮轴/电压档位是参考实现 + `course.json` 推出的仿真参数，未经真实赛道实测；
2. 只有轮胎与地面两侧被写入。正常滑行只靠四个轮胎接地；跌倒终止时腿部/头部 geom
   仍按 XML 默认摩擦接触，不影响滑行任务；
3. 视觉/Unity 真实路面材料未映射到档位，`level` 由主控按经验选；`hfield` 地形
   （Unity 模块）已按 geom 类型纳入地面集合，但未实跑；
4. `verify_domain` 依赖 `env.sim.model` 的逐世界字段（mjlab 的 `expand_model_fields`
   已由 `@requires_model_fields("geom_friction")` 声明），真实 mjlab 行为需集成时确认；
5. 1024 环境重置已去掉主机同步与重复分配，但每次 reset 仍有 1 个 `rand(n)`
   加少量同尺寸张量（`mu`、`band` 视图、`hi-lo`）；这些是采样必需的，未再压缩；
6. 轮轴阻力仍由参考 `dr.dof_frictionloss` 事件写模型（复用第 1 轮的实现），
   其随机流与路面 μ 独立；`bearing_not_mirrored` 能发现“被改成同一随机流”的回归。
