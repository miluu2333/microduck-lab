# REVIEW2 — domain 第二轮返工

> 只写 `team/domain/`。本会话无 shell：**以下都是代码改动，不是实测结果**。
> 主控执行测试；本文列出改动、复现命令和剩余风险。
> 上一轮 16 世界低摩擦检查由主控跑过并通过（本文件不重复引用其数值）。

## 1. 实际修改（按文件/函数）

### `domain.py`

**A. 1024 环境重置路径（`surface_friction` / `write_surface_friction`）**

- 删除 `env_ids.tolist()`；新增 `_index_tensor(value, device)`：设备上的 long 张量
  原样返回（`assertIs` 级复用），仅在 dtype/device 不同时转换一次。
- 新增每环境一次性缓存 `env._domain_cache`：`ground_idx` / `wheel_idx` / `all_idx`
  （设备张量），band 表（设备张量 + 内容 key + `pinned`/`n_bands`）。
- 账本 `env.domain_ledger` 改为一次分配：`friction`、`sampled_range`(N,2)、
  `group`、`sample_group` 张量，以及 `ground_ids/names`、`wheel_ids/names`、
  `warnings`、`plan/plan_id`、`total` 等静态键只在首次 reset 写入；之后每次 reset
  只做 `index_copy_` / 高级索引赋值与计数器自增（Python int，无 GPU 同步）。
- band 表内容未变（同一档位/课程阶段）时不重建张量；只有课程改档或 `mix` 改组数时
  重建一次并把 `group/sample_group` 重新初始化。
- 单一路面（`n_bands == 1`，1024 环境最常见）走快路径：不 gather 组号、不取模、
  不写 `sample_group`，只 `rand(n)` + 原地 `mul_/add_`；钉值时 `lo.expand(n).clone()`。
- `write_surface_friction` 直接接收设备张量（测试仍可用 Python 序列），
  不再 `list()→as_tensor()` 往返；只写 `geom_friction[...,0]`。

**B. 轮轴与路面独立采样**

- `DomainPlan` 新增 `bearing_level`：轮轴阻力档位由它独立决定，默认 `0.0`
  （`course.json` 的 0.0015–0.0030），不再随 `level` 联动；需要联动时显式传
  `{"level": L, "bearing_level": L}`。
- 路面 μ 由本模块随机流采样；轮轴仍由参考 `randomize_wheel_friction`
  （`dr.dof_frictionloss`）自己的随机流逐环境逐轮采样；两个 band 分开配置、分开记录。
- `verify_domain` 新增 `bearing_not_mirrored`：轮轴样本均值若等于路面样本，判为
  “耦合采样”失败。

**C. 干湿交替混合批次**

- `DomainPlan` 新增 `bands`（每组一个 μ 区间）和 `alternate`；
  `friction` 保留为 `bands` 的 hull（兼容旧报告/断言）。
- `level` 支持 `{"mix": ["dry","wet"]}`（`MIX_PRESETS`：dry 0.35–0.55、
  wet 0.10–0.20）或显式区间 `{"mix": [(0.35,0.55),(0.10,0.20)]}`；
  也支持 `{"bands": [...]}`。
- 分组：首次 `env_id % 组数`；之后每个 env 只在**自己实际 reset** 时前进一组
  （`group = (group + 1) % n_bands`），未 reset 的世界组号/μ 都不变（防串扰）。
  `alternate=False` 可固定组。
- 课程 stage 可带 `mix` / `bearing_level`；`domain_stage_curriculum` 同步更新
  `surface_friction.params["friction_bands"]`（及兼容的 `friction_range`）和
  `randomize_wheel_friction.params["ranges"]`。

**D. `verify_domain`**

- 按世界用“采样时 band”（`sampled_range`）判范围，课程中途/部分 reset 不误判；
- 新增 `mix_groups_present`（全量 batch 必须覆盖所有组；部分 batch 只记
  `partial batch` warning）；
- `per_env_spread` / `surface_pinned_in_play` 改为按组判定（钉值时每组一个值）；
- 报告新增 `friction_bands`、`n_bands`、`bearing_range`、
  `per_env["group"]`、`per_env["sampled_range"]`。

**E. `play=True`**

- 每个 band 各自钉成中值、`alternate=False`（同一 env 多次试验路面固定）；
- 其余行为不变（撤推扰、不装课程、保留调用方已钉的电压/延迟）。

### `test_domain.py`

新增/更新：

- `TestPlan.test_bearing_is_an_independent_knob`：`ice` 与 `grip` 路面不同但轮轴 band
  相同；`bearing_level` 可单独改。
- `TestPlan.test_dry_wet_mix_bands` / `test_play_pins_each_mix_band`：`mix` 解析、
  hull、非法组合、play 逐 band 钉值。
- `TestStages.test_stage_can_carry_its_own_mix_and_bearing_level`：stage 级 mix /
  bearing_level 进入课程表。
- `TestStages` 既有用例补断言：课程同时写 `friction_bands`。
- `TestApplyDomain.test_mixed_batch_and_independent_bearing_are_installed`：
  事件参数 bands/alternate、轮轴 ranges 独立。
- **`TestSurfaceReset`（新，直接跑 reset 事件，假 env + stub mujoco）**：
  - `test_mixed_batch_covers_both_groups_and_rotates`：一批内两组都在、下次 reset
    每个 env 轮换；
  - `test_alternate_false_keeps_groups_fixed`；
  - `test_partial_reset_is_isolated`：只 reset `[1,5]` 时，其余世界的 μ、组号、
    模型 `geom_friction` 逐元素不变（防串扰），被 reset 的组号前进一组；
  - `test_pinned_bands_keep_one_value_per_group`；
  - `test_reset_path_has_no_host_sync`：`inspect.getsource` 断言
    `surface_friction` / `write_surface_friction` 无 `.tolist()`，
    `_index_tensor` 对已就绪张量返回同一对象；
  - `test_ledger_and_index_tensors_are_allocated_once`：11 次 reset 后账本/索引/band
    张量 id 不变。
- `TestVerify`：新增 `bearing_not_mirrored` 负例、混合组覆盖负例、部分 batch
  warning 非失败；既有的 max 混合/范围/推扰/账本用例适配新账本字段。
- `make_fake_env` 补齐 `friction_bands/sample_group/sampled_range/total/last_n`
  与 `bearing_level/bands/alternate`，让验证走真实分支。

### `README.md` / `STATUS.md`

- 新增“1024 重置路径”、轮轴独立档位、干湿混合批次、按组验证、play 逐 band 钉值；
- 记录未运行与剩余分配。

## 2. 主控复现（未运行，供执行）

```bash
cd team/domain
python -m unittest test_domain -v
# 真实环境（venv + roller_env + mjlab）：
cd ../..
python -m unittest discover -s team/domain -p 'test_domain.py' -v

# 1024 环境采样证据（示例，需接好 apply_domain）：
python - <<'PY'
import json, torch
import roller_env, domain
from mjlab.envs import ManagerBasedRlEnv
cfg = roller_env.make_cfg(play=False, stage="angle")
domain.apply_domain(cfg, {"level": 0.5, "mix": ["dry", "wet"]}, play=False)
cfg.scene.num_envs = 1024
env = ManagerBasedRlEnv(cfg, device="cuda:0" if torch.cuda.is_available() else "cpu")
env.reset()
rep = domain.verify_domain(env, expected=None)      # strict=True
json.dump(rep, open("reports/domain_mix_1024.json", "w"), indent=2)
print(rep["n_bands"], rep["friction_bands"])
print("groups:", set(rep["per_env"]["group"]))
env.close()
PY
```

检查点：`ok=True`、`n_bands==2`、`per_env["group"]` 两种取值、`per_env["friction"]`
落在各自 band、`bearing` 与 μ 不同（`bearing_not_mirrored`）。

## 3. 剩余风险 / 未验证

1. **全部未实测**：本会话无 shell。`index_copy_` 在 CUDA 张量上的行为、
   `lo.expand(n)`（0 维→1 维）、`sampled_range[env_index, 0] = ...` 的广播写入
   都按 PyTorch 语义编写，但需主控实跑确认。
2. 轮轴仍由参考 `dr.dof_frictionloss` 写模型；其随机流与路面独立，但“独立”是
   两个独立 `torch.rand` 调用层面的，不是统计检验。若主控要求物理上完全解耦，
   可在同一 reset 里由本模块接管 dof 写入（会替换参考事件，本轮未做以降风险）。
3. 默认轮轴 band 从“随 level”改为“独立 0 档”（0.0015–0.0030）；若上轮 16 世界
   检查依赖旧联动值，结果可能略有不同。这是 `REWORK.md` 明确要求的独立采样。
4. 干湿组轮换按每个 env 自己的 reset 计数；不同 env 的 reset 频率不同时，长窗口内
   各 env 经历两组次数不必相等（这是有意避免全局同步）。如需严格均衡，可改全局 flip。
5. 部分 reset 后立即 verify：组覆盖可能不足，按 `partial batch` warning 处理；
   要严格检查 `mix_groups_present`，请在整环境 `reset()` 后采集。
6. 采样仍需 `rand(n)` 与少量同尺寸张量；这是采样本身的成本，未再压缩。
7. `apply_domain` 仍要求参考 DR 事件齐全；若主控的 1024 配置裁剪了某个事件，
   会显式报错而不是静默降级。
