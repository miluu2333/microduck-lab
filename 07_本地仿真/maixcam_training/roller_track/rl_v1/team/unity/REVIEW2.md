# REVIEW2 — 第二轮实际修改

本轮按 `REWORK.md` 修六项真实集成问题；只改 `team/unity/` 内文件，未执行任何代码，
主控负责测试。

> 集成提示：仓库里 `rl_v1/integrated/unity.py` 仍是第一轮内容（`H_FIELD_BASE = 0.0`、
> 摩擦写了 `left_foot_collision`），本轮没有去改它（REWORK 禁止碰集成目录）。
> 主控需要把 `team/unity/unity.py` 重新同步过去，否则下面六项修复不会生效。

## 1. `spec.body()` 可能返回 None

`add_track()` 里原来只 `try/except`，若 mjlab 的 `spec.body("terrain")` 返回 `None`
（某些版本不抛异常），下一步 `body.geoms` 直接 `AttributeError`。

改为：`body = spec.body("terrain")` 包在 try 里，异常或 `None` 都回退 `spec.worldbody`；
`body.geoms` 的遍历也做了保护。平面 geom 仍按 `mjGEOM_PLANE` 删除，找不到时告警。

## 2. hfield `base` 语义

原文把 `size[3]` 当成“抬高地面”的旋钮并设 0，注释把参考实现的 0.06 说成 6 cm 台阶；
REWORK 指出 base 是正的底座厚度，不是地面偏移。

改为：

* `H_FIELD_BASE = 0.004`（正的底座厚度，不再当偏移用）；
* `elevation` 用栅格实际高度跨度（约 0.154），`userdata` 归一化到 `[0,1]`；
* 删掉“base=0 把地面压到 0”的解释；
* 不靠猜：新增 `unity.check_surface(env)`，用 `mujoco.mj_ray` 在编译后的模型上
  实测若干路线点 + 坡顶（只查 geom group 0，机器人是 group 2/3，不会被射线打到），
  返回 `{ok, max_error, samples, reason}`。`setup_unity` 把它存到
  `env.unity.surface_check`，超 `H_FIELD_SURFACE_TOL=0.010 m` 时 `warnings.warn`。
  按三种可能的 `(elevation, base)` 读法估算，可行走面与栅格的差都 ≤3 mm，
  实测数字由主控在 Part B / smoke 里看到。

## 3. 摩擦写在四个被动轮上

原代码把摩擦写到 `{unity_track0_height, left_foot_collision, right_foot_collision}`，
后两个是步态机器人脚掌，轮滑 XML 里根本没有。

改为 `wheel_geom_ids(model)`：

* 扫 `mjOBJ_JOINT`，匹配 `passive_*wheel`（该 XML 里是 `passive_{LF,LR,RF,RR}_wheel`，
  所在 body 为 `tire..tire_4`）；
* **断言恰好 4 个**被动轮，不是 4 个直接抛 `RuntimeError`（防止拿错机器人静默训练）；
* 取这些 body 上的碰撞 geom，与高度场 geom 一起写 `geom_friction`；
* `env.unity.wheel_geoms` 保留列表，Part B 会核对每个世界写进去的 μ。

## 4. command 初始化早于 action_manager

`UnityTrackCommand.__init__` 里调用 `_action_dim(env)`，需要 `env.action_manager.action`；
命令管理器可能先于动作管理器构建，会 `AttributeError`。

改为：`prev_action = None`；新增 `_prev_action_buffer(env)`，首次用到时按
`total_action_dim`（回退 `action.shape[1]`）分配。`_resample_command` 只在缓冲区已存在时
清零，`batch()` 调用 `_prev_action_buffer`，`reward()` 照旧写回。

## 5. 视觉不得泄漏真值

原来 `_vision(truth, drive, state)` 接收真值误差（即使只在丢帧时不用也算输入面），
而且 `vision_proxy(env, truth)` 把真值交给外部估计器。

改为：

* 新增纯函数 `vision_gate(estimate, lost, lost_limit)`：丢帧 ≥3 → 0，并返回 alive 掩码；
* 新增纯函数 `observed_heading(truth_error, estimate, lost, *, vision)`：
  `vision=False` 才返回真值；`vision=True` 时**只有相机估计与丢帧计数**两个入参，
  结构上没有回退真值的分支，缺参数直接 `ValueError`；
* `_update_command` 用 `observed_heading` + `vision_gate`，丢线时推进也归零；
* `_refresh_camera(state)` 不再接收真值；`env.vision_proxy` 合约改成
  `fn(env) -> (estimate, lost)`；
* 重置/初始化时 `lost = VISION_LOST_LIMIT`（“还没有相机帧”= 丢线），
  所以视觉模式第一步不会拿 0 估计冒充有效测量；
* Part A 新增两个单测：`TestVisionGate`（丢帧出 0、不出真值、缺参数报错）。

## 6. 真实短测脚本

新增 `smoke_unity.py`：用现有 `roller_env.make_cfg(play=True)` + `unity.apply_unity`
建 2 个环境跑 60 步零动作，打印 JSON 摘要：`surface_check`、4 轮 geom 数、摩擦、
出生索引、里程/进度/横偏、命令上限、跌倒/出界帧数、观测形状与有限性。
不训练、不写权重、不改配置。

## 复现测试（主控执行）

```bash
# 纯 numpy 部分（不需要 GPU）
cd team/unity && python -m unittest test_unity -v

# 真实环境短测（WSL，microduck_rl venv，从 rl_v1 运行）
python team/unity/smoke_unity.py --steps 60 --envs 2
python team/unity/smoke_unity.py --steps 40 --envs 1 --vision   # 视觉分支
```

期望：Part A 全绿；Part B 的 `test_four_passive_wheels_and_friction`、
`test_surface_matches_raster`（`max_error ≤ 0.010`）、`test_observation...` 通过；
smoke 打印 `"wheel_geoms": 4`、`"surface": {"ok": true, ...}`、`"obs_finite": true`。

## 剩余风险（未实测）

1. `check_surface` 依赖 `env.sim.mj_model` 是真正的 `mujoco.MjModel`、且
   `mujoco.mj_ray(model, data, ...)` 的 Python 签名可用；失败时它返回
   `ok=None + reason`，不会中断训练，但也意味着这一项没被验证。若实测
   `ok=false`，把 `env.sim.model.geom_pos[:, hfield_geom, 2]` 平移
   `-max_error`（并同步 `data.geom_xpos`）即可把地表对齐，或者把数字回传给本组。
2. `hfield` 的 `(elevation, base)` 读法仍未被真实编译结果确认；本轮的取值把
   三种读法的差压到 ≤3 mm，实测数字以 `surface_check` 为准。
3. `scene.env_spacing` 仍必须为 0；startup 里会直接报错而不是静默错位。
4. 视觉闭环仍是 `wide_track_vision` 的已知弱项（环岛 0–2/13），
   `vision=True` 只保证“观测不用真值”，不等于视觉策略可用。
5. 2 m/s 平均圈速没有实测，也没有宣称；限速常数（`A_LAT_MAX`/`V_UPHILL`/`V_CREST`）
   仍待主控按实跑结果收紧或放宽。
