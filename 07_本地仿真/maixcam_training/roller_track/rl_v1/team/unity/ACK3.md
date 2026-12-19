# ACK3 — 第三轮实测退回接单

- 只改 `team/unity/` 内文件；只用内建 read/glob/grep/write/edit；不调 shell、不联网、
  不上机、不跑训练、不读凭据或无关文件。主控执行测试，本轮不声称已实测。
- 先定位再改，分块提交（每块 ≤120 行）。

## 实测退回报出的问题与根因

1. **`test_speed_profile_bounds_and_shapes` 失败：`limit` 超过 `curvature_cap`。**
   根因在 `_speed_profile()`：曲率上限算完后，末尾 `np.clip(limit, V_MIN, max_speed)`
   又把结果抬到 `V_MIN = 0.25`。本赛道在环岛/发卡处 |κ| 足够大，`sqrt(A_LAT/|κ|)`
   会低于 0.25，于是 `limit > curvature_cap`。
   修法：几何限速剖面**不再有 V_MIN 地板**，只截到 `[0, max_speed]`；
   `V_MIN` 只保留为课程目标速度的下限（`spawn_plan` 里），物理上"这里就是只能跑
   0.24 m/s"要如实反映，而不是被课程地板顶穿曲率上限。单测同步改为断言
   `limit ≤ min(curvature_cap, MAX_SPEED)`，并新增"曲率上限低于 V_MIN 处必须等于曲率上限"
   的回归断言。

2. **`APP_ROOT` 取错层级。** `rl_v1` 的路径是 `maixcam_training/roller_track/rl_v1`，
   所以原始资产目录是 `rl_v1` 的上两级（`maixcam_training/unity_track`），
   而 `APP_ROOT = RL_V1.parent` 得到的是 `roller_track`，导致默认回退路径和
   `wide_track_vision.py` 的查找都指错，只能靠显式环境变量或干脆找不到。
   修法：`APP_ROOT = RL_V1.parents[1]`（带长度保护），并加单测断言
   `APP_ROOT/unity_track/unity_track0_lap.npz` 存在。

3. **确保加载到正确原始文件、不能跳过。**
   - 相对路径的环境变量/入参额外按 `RL_V1`、`APP_ROOT`、`HERE` 解析，避免 cwd 不同就找不到；
   - `_load_lap()` 显式检查 `road/height/origin/step/route/checkpoint_indices` 六个键，
     不符合就报清楚（防止把 `unity_track0_geometry.npz` 之类当赛道读）；
   - `apply_unity()` 把**已解析的绝对路径**传给 startup 事件，不在事件里重新按 cwd 解析；
   - 单测里若设置了 `MICRODUCK_UNITY_LAP` 却加载失败，**直接报错而不是整套 skip**，
     并断言 `LAP.path` 就是环境变量指向的文件、且 `APP_ROOT` 的原始资产存在。

## 交付

`ACK3.md`（本文件）、`unity.py`/`test_unity.py` 修改、`REVIEW3.md`（改动 + 复现 + 剩余风险）。
