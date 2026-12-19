# unity — Unity 原赛道 0 轮滑物理模块

本目录只放本轮新增文件，不改动既有代码：

| 文件 | 作用 |
| --- | --- |
| `unity.py` | 主模块：赛道几何 / 碰撞高度场 / 真实坡道 / 分段与整圈初态 / 横向偏差 / 局部进度 / 地形相对跌倒与出界 / 课程 / `apply_unity(cfg, ...)` |
| `test_unity.py` | 测试。Part A 只依赖 numpy，读真实 `unity_track0_lap.npz`；Part B 需要 mjlab 训练环境（缺环境自动 skip） |
| `README.md` | 本说明 |
| `STATUS.md` | 接单与进度 |

赛道资产：`../../unity_track/unity_track0_lap.npz`（相对本目录，即 `rl_v1/unity_track/`）。
查找顺序：显式 `lap_path` → 环境变量 `MICRODUCK_UNITY_LAP` → `rl_v1/unity_track/` →
`maixcam_training/unity_track/`（原始 Unity 资产，`APP_ROOT` = `rl_v1` 的上两级）→ 本目录。
**显式指定的路径（入参或环境变量）必须存在**，找不到直接抛 `FileNotFoundError` 并列出
尝试过的路径，不会静默换用别的文件；相对路径会按 cwd、`rl_v1`、`APP_ROOT`、本目录依次解析。
不是赛道 npz（缺 `road/height/origin/step/route/checkpoint_indices`）会直接 `ValueError`。

## 1. 场景与坐标

原 Unity 赛道 0：49.42 m 闭合路线、28 个检查点、2 个环岛、坡道高出平地 154.8 mm、
坡顶/坡底中心线约 18.3° / 18.4°，路面最小中线余量 163 mm。坐标按 Unity `(x,z,y)` →
MuJoCo `(x,y,z)`，`npz` 的 `height` / `road` 是 `[行=y, 列=x]` 的 1 cm 栅格，
`origin` 为栅格 (0,0) 的米制坐标，`route` 是 `[P,3]` 有序闭合点（1 cm 级）。

模块在加载时一次性做校验和派生：

* `ds / s`：闭合弧长表；
* `tangent / yaw_ref`：±3 点的中心差分，抑制栅格抖动；
* `kappa`：带符号曲率（左转正），用于前馈横摆角速度和限速；
* `grade`：`dz/ds`，即坡度的正切；
* `speed_limit`：曲率、上下坡、坡顶坡底过渡、0.8 m 制动前瞻的下包络；
* `segments`：28 段检查点分区，按坡度/曲率自动打标签
  `flat / arc_left / arc_right / ramp_up / ramp_down`；
* `drivable`：可见路面按 3 cm 膨胀，用于出界判定。

`height_at(x, y)` 双线性采样地形高度，`on_track(x, y)` 判断是否还在可行驶路面。

## 2. 碰撞高度场与真实坡道

`add_track(spec)` 把 1 cm 栅格抽成 2 cm 的 MuJoCo `hfield`（与参考实现一致），
并把可见路面烘焙成纹理材质；`terrain` body 里的平面 geom 会被删除，否则机器人永远踩在
平面上、坡道形同虚设。`spec.body("terrain")` 取不到（返回 `None` 或抛异常）时回退到
`worldbody`，不会在 `.geoms` 上崩。

`hfield` 的 `size = (x, y, elevation, base)`：`base` 是**正的底座厚度**，不是“把地面整体
抬高/压低”的旋钮，所以只取很小的正值（`H_FIELD_BASE = 0.004`）；`elevation` 用栅格的
实际高度跨度（约 0.154），`userdata` 归一化到 `[0,1]`。这样在 MuJoCo 对
`(elevation, base)` 的几种可能读法下，可行走面与 `route[:,2]` 的差都在几毫米内。
不靠推测：`unity.check_surface(env)` 在编译后的模型上用 `mj_ray`（只查 group 0，避开
机器人 group-2/3 的 geom）实测若干路线点与坡顶，返回 `{ok, max_error, samples}`；
`setup_unity` 会存进 `env.unity.surface_check`，超标时告警。坡道本身就在 `height` 里，
没有另外加 box。

摩擦按赛道 README 的训练区间 `0.22–0.45` 每回合随机，写在 `geom_friction` 上，
同时在 `env.unity.friction` 保留一份。接触面选的是**四个被动轮**
（`passive_{LF,LR,RF,RR}_wheel` 所在 body 的碰撞 geom；`wheel_geom_ids()` 断言恰好
4 个），不是步态机器人的 `left_foot_collision` / `right_foot_collision`。

## 3. 初态：分段 / 整圈

`spawn_plan(lap, curriculum, count, epoch)` 是**确定性**的：

* 每个 epoch 从允许的分段池里轮转取段，保证覆盖所有允许的段型；
* 段内位置与目标速度用计数器哈希给出相位，同一 `epoch` 必得同一批初态；
* `full_lap=True` 的课程阶段轮转全部 28 个检查点，整圈覆盖；
* 每个 env 得到 `target = ceiling * [0.85, 1.0]`。

`reset_unity` 按路线切线摆正偏航，按 `grade` 给俯仰，叠加 ±3 cm 横向偏差和
±0.1 rad 偏航噪声（`play=True` 时都关掉），并写入 `env.unity` 的
`idx / hint / s / mileage / target`。落地高度为 `route_z + 0.1335 + [0, 10] mm`。

评测时可以用 `unity.force_spawn(env, indices, targets=None)` 把下一次 reset 钉在指定
路线索引（长度可按单次 reset 或按环境数给），`unity.clear_forced_spawn(env)` 恢复课程。

## 4. 赛道偏差、局部进度、跌倒与出界

`UnityTrackState.update(env)` 每控制步做一次：

* 在上一索引 ±15 个点（约 15 cm）内做最近点搜索（重置后先全局搜索一次），
  因此 2 m/s 下每步 4 cm 不会跳段；
* `offset`：带符号横向偏差（米，左正），由路线切线叉乘残差得到；
* `mileage`：沿路线累计里程（含跨圈），`progress = mileage / 49.42`；
* `speed`：`Δmileage / dt` 的实际沿路推进速度，用于日志与评估；
* `lap_count`：整圈数；
* `target_heading = yaw_ref - atan(offset / 0.6)`，`yaw_rate_ref = kappa * v_ref`。

跌倒（`unity_fallen`）用**局部地形高度**：`z - height_at(x,y) < 0.075` 或
`-projected_gravity_b.z < 0.5` 或出现 NaN。坡上不会因为世界 z 变高而误判，
平面上的高度也不再是常数。

出界（`unity_off_track`）用膨胀 3 cm 的可行驶掩码 + 栅格外 + 掉到地面以下
`-0.05 m`，并留 5 个控制步的宽限，避免出生帧误判。

## 5. 课程

`curriculum(step)` 只用全局步数，没有随机：

| 阶段 | 起始进度 | 速度上限 |
| --- | --- | --- |
| `flat` | 0.00 | 0.9 m/s |
| `arcs` | 0.20 | 1.3 m/s |
| `ramp` | 0.40 | 1.6 m/s |
| `lap` | 0.60 | 1.9 m/s，整圈初态 |
| `fast` | 0.80 | 2.1 m/s，整圈初态 |

阶段内线性插值到下一档；`FULL_STEPS = 4e6` 环境步（默认，可传 `full_steps=`）。
“整圈均速 2 m/s”是**训练目标**：命令参考取
`min(回合目标, 局部 speed_limit)`，局部上限来自曲率、坡度、坡顶和制动前瞻。
能否真的跑到 2 m/s 由主控训练后实测，本模块不宣称任何实测成绩。

## 6. 集成接口

```python
import unity

cfg = roller_env.make_cfg(play=False, stage="angle")   # 既有环境，不改它
cfg = unity.apply_unity(cfg, vision=False, episode_s=32.0)
```

`apply_unity` 原地修改并返回 `cfg`：

1. `scene.terrain` 固定为 plane、`env_spacing = 0`；
2. 链式挂上 `scene.spec_fn`（保留原有 `spec_fn`），加入高度场与纹理；
3. `events["unity_track"]`（startup）：建立 `env.unity`、按区间随机摩擦；
4. `events["reset_base"]`（reset）：按路线出生。若不想覆盖原有 reset 事件，传
   `reset_event=None`，会新增独立的 `unity_spawn` 事件（需要自己保证顺序）；
5. `terminations["unity_fall"] / ["unity_off_track"]`，并默认移除
   `out_of_terrain_bounds`（可用 `drop_terminations=` 调整）；
6. 替换命令项：默认自动选 `roller`（否则 `twist`），保留 61→14 观测契约，
   `obs[48:51] = [drive, 0, clip(航向误差, ±0.5)]`，`drive = 0.6 * v / max_speed`；
7. 把同名奖励项换成单个 `unity_reward`（权重 1.0，可用 `reward_weight=`）。
   若 `rl_v1/rewards.py` 可导入，则**原样复用**它的 `reward(Batch, dt)` 配方：
   `TrackBatch` 字段与 `rewards.Batch` 完全同名，进度/速度/航向/横向/跌倒等项
   全部继续生效，只是输入换成 Unity 路线；否则退化为内置的轻量奖励；
8. 可选 `sim_limits=(160, 600)`、`episode_s=`（建议 ≥ 30 s，整圈 25 s）。

其余可调参数：`lap_path`、`command_name`、`stage`、`play`、`friction`、
`spawn_offset`、`yaw_noise`、`stand_z`、`z_jitter`、`fall_z`、`fall_up`、
`max_speed`、`target_speed`、`full_steps`、`preview`、`terrain_stride`、
`reward_name`。

`describe_unity(env)` 返回可直接写日志的字典（赛道摘要、课程、偏差、速度、进度）。

### 视觉（真值只用于奖励/评估）

`apply_unity(cfg, vision=True)` 后，命令项里进入 `obs[48:51]` 的航向误差改为
**相机估计**：用 `render_road_image` 在真实 `height/road` 栅格上做针孔投射
（160×120、下俯 14°、水平视场 68°、相机高 0.18 m），再用板端
`wide_track_vision.detect_wide_road` 找白路，像素偏差经
`camera_error` 转成弧度（左右方向已验证）。25 Hz（每两个控制步一帧），
连续丢 3 帧撤推进并使方向输入归零，估计值按 0.6 平滑。真值误差只留在
`cache["truth_error"]`、奖励和评估里。

也可以注入自己的估计器：设置 `env.vision_proxy = fn(env) -> (error, lost)`。
它拿不到真值误差；观测槽由 `observed_heading()` 组装，`vision=True` 时只有相机估计和
丢帧计数两个输入，丢帧 ≥3 帧一律归零，结构上不存在回退真值的分支。

## 7. 测试

```bash
# 在本目录，纯 numpy 部分
python -m unittest test_unity -v

# 真实短测（需要训练环境 / mjlab，2 个环境 60 步，不训练、不写权重）
python smoke_unity.py --steps 60 --envs 2
```

Part A 覆盖：资产契约、切线/曲率/坡度有限性、`route_z` 与栅格高度一致性、坡道高度、
限速上下界与曲率上界、投影往返与横向偏差正负号、里程前进量、28 段标签与长度、
分段/整圈初态的确定性与覆盖、课程单调与速度上限、`fall_mask` 的局部高度语义、
可行驶掩码与出界点、栅格相机成图与检测方向、侧车 JSON 与资产一致、
**视觉观测门控（`observed_heading`/`vision_gate`）在丢帧时不回退真值**。

Part B（有 mjlab 时）检查：高度场 geom 存在且平面已删除、`env.unity` 状态、
**恰好 4 个被动轮且摩擦力写在它们的 geom 上**、**编译后地表与栅格的射线实测误差**、
命令项类型、出生点在路面、起飞不误判跌倒、命令/奖励有限且满足 `[drive,0,±0.5]`、
局部 reset 不影响其他世界。

`smoke_unity.py` 用 `roller_env.make_cfg` + `apply_unity` 建 2 个环境跑 60 步，
打印命令范围、里程/进度/横偏、跌倒与出界帧数、摩擦、`surface_check` 和观测有限性。

## 8. 未验证项（如实说明）

* 本轮没有执行任何训练或仿真：`unity.py` / `test_unity.py` 的 mjlab 路径
  （高度场编译、startup/reset 事件顺序、`geom_friction` 批量写入、
  `write_root_link_pose_to_sim`、与 `rewards.py` 的 Batch 对接）只做了静态核对，
  **没有跑过**；首次集成请先跑 Part B 的单测。
* 2 m/s 平均圈速未实测，也没宣称达成；低摩擦（μ≈0.3）下坡道牵引与 2 m/s 弯道
  横向加速度可能需要收紧 `speed_limit` 常数（`A_LAT_MAX`、`V_UPHILL`、`V_CREST`）。
* 相机闭环沿用 `wide_track_vision` 的已知限制：环岛 0–2/13、丢线和选路仍弱，
  因此 `vision=True` 只算“方向输入不再用真值”，不等于视觉策略已验收。
* `scene.env_spacing` 被设为 0（与 `train_unity_track.py` 一致）；若主控改用
  非零间距，高度场需要按 env origin 逐世界平移，模块已预留 `origin_xy` 相减，
  但 `add_track` 的 geom 位置仍按绝对坐标生成。
