# REVIEW3 — 第三轮实测退回修复

只改 `team/unity/` 内文件；未执行任何命令，主控负责复测。本轮按实测退回的两条硬结论修：

## 1. 实测失败：`limit` 超过 `curvature_cap`（`test_speed_profile_bounds_and_shapes`）

**根因**：`_speed_profile()` 先按 `sqrt(A_LAT_MAX/|κ|)` 算曲率上限，末尾却
`np.clip(limit, V_MIN, max_speed)`，把低于 `V_MIN = 0.25` 的结果重新抬到 0.25。
本赛道环岛/发卡附近 `|κ|` 足够大（`sqrt(3/|κ|) < 0.25`），于是剖面超过曲率上限。

**修法**（`unity.py`）：

* 几何限速剖面只截到 `[0, max_speed]`，**没有 V_MIN 地板**；
* `V_MIN` 只保留为课程目标速度的下限（`spawn_plan` 里 `min(max(target, V_MIN), max)`），
  常量注释写明"razor-tight corner 时剖面可以更低"；
* 于是 `speed_reference = min(target, speed_limit)` 在极弯处会如实给出 0.2 m/s 级别，
  `drive = 0.6 * v / max_speed` 也随之变小，不再被课程地板顶穿物理上限。

**单测**（`test_unity.py::test_speed_profile_bounds_and_shapes`）：

* 原来的 `limit >= V_MIN` 改为 `limit >= 0` 且 `limit <= min(curvature_cap, MAX_SPEED)`；
* 新增回归断言：`curvature_cap < V_MIN` 的那些点必须 `limit < V_MIN`，即
  "V_MIN 不得把弯道抬到曲率上限之上"。这正是上一轮失败的形态。

## 2. `APP_ROOT` 层级错误（原始资产找错目录）

`rl_v1` 的路径是 `maixcam_training/roller_track/rl_v1`，原始 Unity 资产在
**上两级** `maixcam_training/unity_track`；上一轮写的是 `APP_ROOT = RL_V1.parent`，
得到 `roller_track`，于是默认资产回退和 `wide_track_vision.py` 查找全部指错。

**修法**：

* 新增 `_asset_root(root)`：优先 `root.parents[1]`（上两级），再逐级回退到实际存在
  `unity_track/unity_track0_lap.npz` 的目录；都不存在时返回上两级（错误信息按正确布局给）；
* 顶部把 `LAP_FILENAME/LAP_DIRNAME/LAP_ENV_VAR` 提到 `APP_ROOT` 之前；
* 新增单测 `TestAssetPath::test_asset_root_is_not_roller_track`：断言
  `APP_ROOT != RL_V1.parent` 且 `APP_ROOT/unity_track/unity_track0_lap.npz` 存在。
  这个测试**不带 skip**：资产缺失时它直接失败，而不是整套测试静默 skip。

## 3. 确保加载正确原始文件、不跳过

* `find_lap_path()`：显式路径（入参或 `MICRODUCK_UNITY_LAP`）**必须存在**，
  找不到就抛 `FileNotFoundError` 并列出尝试过的路径，**不再静默回退到别的文件**；
  相对路径会依次按 cwd、`RL_V1`、`APP_ROOT`、`HERE` 解析，因此
  `../../unity_track/unity_track0_lap.npz` 在 `rl_v1` 和 `team/unity` 两种 cwd 下都能命中；
* `_load_lap()`：显式检查 `road/height/origin/step/route/checkpoint_indices` 六个键，
  不是赛道 npz（例如 `unity_track0_geometry.npz`）直接 `ValueError`，不进入后续解析；
* `apply_unity()` 把 `load_lap()` **已解析的绝对路径**写进 startup 事件参数，
  事件里不再按当时 cwd 重新解析（训练脚本中途 chdir 也不会读错文件）；
* `test_unity.py`：如果设置了 `MICRODUCK_UNITY_LAP` 但加载失败，**导入期直接抛错**
  （不再变成全绿 skip）；新增 `TestAssetPath::test_loaded_file_is_the_requested_original`
  （环境变量指向的文件必须就是 `LAP.path`）与 `TestLapResolution`
  （交给 handoff 的相对路径必须解析成功、不存在的请求必须报错、错误 npz 必须拒绝）。

## 复现（主控执行）

```bash
# 1) 按实测给的变量，从 rl_v1 跑
cd <repo>/rl_v1
MICRODUCK_UNITY_LAP=../../unity_track/unity_track0_lap.npz \
  python -m unittest team.unity.test_unity -v   # 或 cd team/unity && python -m unittest test_unity -v

# 2) 不带变量，从 team/unity 跑（验证默认资产发现 + 视觉检测器）
cd <repo>/rl_v1/team/unity && python -m unittest test_unity -v

# 3) 短测（可选）
python team/unity/smoke_unity.py --steps 60 --envs 2
```

期望：

* `test_speed_profile_bounds_and_shapes` 通过，且 `limit <= curvature_cap`；
  该资产上 `curvature_cap < V_MIN` 的点存在时 `limit.min() < 0.25`；
* `TestAssetPath` / `TestLapResolution` 全绿，`LAP.path` 就是环境变量指向的
  `unity_track0_lap.npz`；
* Part B（有 mjlab 时）原有检查不变。

## 剩余风险（未实测）

1. `V_MIN` 不再兜底后，极弯处参考速度可能只有 0.2 m/s 量级；这会让 `obs[48]`
   （drive）非常小。若训练发现这些点学不动，应该在几何上修路线或放宽
   `A_LAT_MAX`，而不是把地板加回去（那会重新违反曲率上限）。
2. 曲率来自 ±3 点中心差分，路线在发卡处可能给出 >20 1/m 的尖峰；本轮按实测
   结果如实保留，没有再平滑 `kappa`。若主控希望更平滑的参考，需同时改
   `_route_geometry` 与单测的 `curvature_cap` 口径。
3. `_asset_root` 的自愈逻辑（逐级找 `unity_track/`）在资产被搬到别处时可能选到
   非 `maixcam_training` 的目录；`TestAssetPath` 只要求"不是 roller_track 且资产存在"。
4. 仍未有实测训练/圈速结论；2 m/s 平均圈速依旧只是训练目标。
