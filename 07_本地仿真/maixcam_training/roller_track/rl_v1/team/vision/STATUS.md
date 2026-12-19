# STATUS — team/vision

状态：**第二轮已交付（代码改完，未运行）** — 详见 `ACK2.md` / `REVIEW2.md`。

第二轮改动摘要：`vision.py` 增加"逐行透视一致性剔行 / 近场支撑 / 稳健拟合 /
外推限幅 / 支撑性 fallback"五道防护（对应起点 `(-0.28,4.19,+pi/2)` 的
`tangent=-0.707`）；新增 `fast_camera.py`（torch 全向量化渲染+取线，512–1024 环境，
无逐像素循环、无 CPU 同步）与 `test_fast_camera.py`；`test_vision.py` 增加
`TestPerspective / TestExtrapolationGuards / TestStartPose`（含真资产起点回放）。

以下为第一轮记录，仍然有效。

## 第一轮

状态：**代码已交付（本轮未运行，禁止起进程）**
范围：只在 `team/vision/` 内写文件；未读凭据/日志、未改上级、未联网、未起进程。

## 交付物

| 文件 | 内容 |
| --- | --- |
| `vision.py` | 主模块（1074 行，纯 numpy）：Unity 栅格相机渲染、车道检测、方向估计、批量传感（丢线/延迟/局部 reset）、纯方向环、真值打分、旧接口兼容 |
| `test_vision.py` | 单元测试 30 个用例，5 个测试类组；解析走廊为主，真实 `unity_track0_lap.npz` 用例自动 skip |
| `README.md` | 接口表、接线说明、设计推导、**尚未验证**清单、跑测试命令 |
| `STATUS.md` | 本文件 |

## 对外接口（摘要）

```python
# 旧调用点兼容（rl_v1/vision_bridge.py、unity_track/evaluate_track_camera.py）
vision.road_image(x, y, yaw, curvature=0.0) -> uint8[120,160]
vision.bearing(gray) -> float | None
vision.detect_wide_road(gray, w, h, *, lookahead=0.58, min_run=7, prior_center=None) -> LaneReading|None
vision.RoadReading  # = LaneReading，字段 row/left/right/error_px/near_error_px/heading_px 齐备

# 新接口
vision.TrackWorld.from_npz(path)                        # road/height/origin/step/route/checkpoints
vision.AnalyticRoad(curvature, half_width, ramp_deg)    # 解析走廊，测试与无资产回退
vision.Camera(width=160, height=120).render(world, x, y, yaw, **head/mount/noise)
vision.Camera.estimate(reading, head_yaw=, head_pitch=, trunk_pitch=, mount=, preview_m=0.6)
vision.detect_lane(img, w, h, lookahead=, prior_center=)
vision.VisionSensor(world, n, latency_range=(0,4), seed=0).step(poses, sense_mask=, push=, head_yaw=, head_pitch=, trunk_pitch=, mount=, dt=)
vision.LaneController(mode="direct"|"pd")
vision.route_reference(route, x, y, yaw)  /  sample_poses(route, n)  /  assess(world, poses, expect=)
vision.describe()
```

`obs[48:51] = [push, 0, clip(error, ±0.5)]`，左正，弧度；`error` 与
`roller_course` 的 track 目标同构：`wrap(tangent − atan2(offset, 0.6))`。

## 本轮实际做了什么

1. 读 `roller_course.py`、`vision_bridge.py`、`roller_env.py`、`rewards.py`（约定/符号）、
   `HANDOFF.md`（仅背景）、`../vision.py`、`unity_track/evaluate_track_camera.py`、
   `unity_track/wide_track_vision.py`、`unity_track/build_track_lap.py`+`README.md`
   （栅格键名与内参来源）。
2. 用真实 `unity_track0_lap.npz` 的 `road`/`height` 栅格做相机渲染（射线步进 +
   高度场，自遮挡），相机内参与 `evaluate_track_camera.py` 对齐（160×120、68°、14°、0.18 m）。
3. 检测器在 `wide_track_vision` 之上补：贴边行计宽、`prior_center` 岔口按侧选道、
   近/中/远三点 + 全程中心线 + 远/近宽度比。
4. 方向估计改为"整条轨迹本体坐标最小二乘二次拟合 + 弧长重参数化"，从结构上消除
   "航向误差被读成横偏"的 IPM 混淆。
5. 头部偏航/俯仰与支架偏移补偿（渲染与反投影同一套变换）。
6. 批量 `VisionSensor`：25 Hz 采样、逐环境 0–4 帧延迟（用拍摄帧的头姿补偿）、
   连续 3 帧丢线撤推进、逐环境 RNG 与**局部 reset**、环岛/岔口闩锁。
7. 真值只进 `render` 与 `assess` 打分；`estimate`/`LaneController` 签名里无位姿（有单测）。

## 集成时需要主控/其他组做的

1. **import 路径**：`vision_bridge._module()` 现在只把 `maixcam_training` 和
   `maixcam_training/unity_track` 加到 `sys.path`，而本模块在 `rl_v1/team/vision`。
   两种接法二选一（都不改本目录）：
   * 在 `vision_bridge.py` 里再插一条 `Path(__file__).parent / "team" / "vision"`；
   * 或 `PYTHONPATH` 里加该目录。
2. **资产定位**：`vision.find_asset()` 会往上找 `unity_track/unity_track0_lap.npz`
   （从 `team/vision` 出发第 4 层 = `maixcam_training`），也可用环境变量
   `ROLLER_TRACK_ASSET` 指定。找不到时自动退回解析走廊（旧 `../vision.py` 行为）。
3. **`vision_bridge` 的 `estimate()`** 逐环境调用 `road_image/bearing`，会命中模块级
   单例相机与世界，语义与旧实现一致；若要用新能力（延迟、环岛闩锁、`error` 而非
   `bearing`），建议改用 `VisionSensor`，`vision_bridge` 需要相应改写（本轮无权重，
   未改上级文件）。
4. **上升级门槛前**：先跑 `python test_vision.py -v`（含真实赛道用例），把
   `TestUnityAsset` 打印的 JSON 抄进 `REPORT.md`；**没跑过就不要写"已提升"**。

## 尚未验证（必须如实上报）

1. 本轮**没有执行任何代码**：`test_vision.py` 的结论（尤其真实赛道检出率、误差中位数）
   全部未产生，禁用"已验证"字样。
2. 相机内参 68°/14°/0.18 m 仍是 `unity_track/README.md` 里的**待实测假设**。
3. 坡道：反投影平地面假设，直坡方向量不受影响，**坡上横偏**有距离级偏差（`trunk_pitch`
   可缓解，未标定）。
4. 环岛只做到"宽/分叉事件闩锁 + 保持上一帧所在车道"，**绕岛方向未解决**
   （旧基线环岛检出 0/13、2/13，本模块不宣称已修好）。
5. 2 m/s 下的稳定性、0–4 帧延迟是否可容忍、撞线风险：未验证。
6. 性能未测：160×120×77 步全图 numpy 渲染估计 30–80 ms/环境/帧，64 环境 25 Hz 可能
   过慢；已留 `Camera(80,60)` 与 `sense_mask` 两条退路，未实测。

## 自检（静态）

- 只看代码不执行：符号/单位约定与 `roller_course`、`rewards`、`vision_bridge` 对齐
  （左正、wrap、clip ±0.5、LOST_LIMIT=3、SMOOTH=0.6、25 Hz）。
- 已知风险点：真实栅格路宽接近 0.5 m 时"远/近宽度比"可能逼近 `WIDE_RATIO=0.80`，
  环岛闩锁可能在宽直道上误触发（只影响预瞄 0.58→0.48 与一个诊断标志）；
  以实跑 `assess()` 的 `wide_frames/ring_frames` 为准。
