# team/vision — Unity 原赛道仿真视觉传感 + 闭环方向控制

主线任务（`TASK.md`）：MaixCAM Duck 被动轮滑在低摩擦 Unity 原赛道整圈均速 ≥ 2 m/s、
稳定巡航。本目录只负责**视觉传感与方向闭环**：用真实 road raster + height 生成相机
图像，再**只从图像**提取方向量，交给 50 Hz 策略或独立方向环。

```
team/vision/
├── vision.py         主模块（纯 numpy，无 torch / mjlab / PIL 依赖）
├── fast_camera.py    独立 torch 全向量化渲染+取线（512–1024 环境，无逐像素循环/无 CPU 同步）
├── test_vision.py    单元测试（解析走廊 + 真实赛道栅格两档）
├── test_fast_camera.py  fast_camera 与 numpy 版对拍 + 批量/无同步/延迟/reset
├── README.md         本文件：接口、设计、已知限制
├── ACK2.md / REVIEW2.md   第二轮（起点错测修复 + 批量相机）的接单与交付说明
└── STATUS.md         移交状态
```

状态：**代码已交付，本轮未运行**（会话禁止起进程；见下文“尚未验证”）。

---

## 1. 接线位置

`rl_v1/vision_bridge.py` 现在这样取模块：

```python
# 路径里加上 maixcam_training 或 maixcam_training/unity_track，然后
import vision
frame   = vision.road_image(x, y, yaw, curvature)   # 160x120 uint8
reading = vision.bearing(frame)                     # rad 或 None
```

本模块的兼容入口保持同样签名，因此可**原样替换** `../vision.py`：

| 名称 | 签名 | 说明 |
| --- | --- | --- |
| `road_image(x, y, yaw, curvature=0.0)` | → `uint8[120,160]` | 真赛道栅格优先；缺失时退回解析走廊（此时 `curvature` 生效） |
| `bearing(gray)` | → `float \| None` | 与旧实现同义的方位角（左正，clip ±0.5） |
| `detect_wide_road(gray, width, height, *, lookahead=0.58, min_run=7, prior_center=None)` | → `LaneReading \| None` | `wide_track_vision.RoadReading` 兼容（有 `row/left/right/error_px/near_error_px/heading_px`） |
| `RoadReading` | 别名 | = `LaneReading` |

`unity_track/evaluate_track_camera.py` 里 `detect_wide_road(img.tobytes(), W, H)` 与
`found.error_px / .row / .left / .right` 都能直接用。

网格小优化：`Camera(width=80, height=60)` 可把渲染开销降到 1/4（检测与反投影全部按
相机内参走，不写死 160×120；`road_image/bearing` 固定 160×120 以兼容旧调用）。

## 2. 主接口

```python
import numpy as np
from vision import Camera, VisionSensor, TrackWorld, AnalyticRoad, detect_lane

# 1) 真实赛道：road/height/origin/step/route/checkpoint_indices
world = TrackWorld.from_npz("path/to/unity_track0_lap.npz")   # 或 find_asset()

# 2) 批量传感：N 个环境共用一套世界，各自有延迟/滤波/丢线状态
sensor = VisionSensor(world, n=64, latency_range=(0, 4), seed=0)
sensor.reset(env_ids)                       # 局部 reset：只重建这些环境
out = sensor.step(poses,                    # [N,3] (x,y,yaw)，只用于渲染图像
                  sense_mask=track_mask,    # 只让 track 模式的环境采样
                  push=push_cmd,            # 速度环/操作员给的前进量（非几何真值）
                  head_yaw=head_yaw,        # 头部偏航指令（关节量，非赛道真值）
                  head_pitch=head_pitch,
                  trunk_pitch=trunk_pitch,  # 躯干俯仰（IMU 可观测量）
                  mount=(0.0, 0.0),         # 头部支架安装位置
                  dt=0.04)
out["error"]     # obs[50] 用值：wrap(目标−yaw) 的相机估计，丢线撤推进时为 0
out["push"]      # obs[48]：丢线满 LOST_LIMIT 帧后归零
out["command"]   # [N,3] twist 指令 = [push, 0, clip(error, ±0.5)]
out["bearing"|"offset"|"tangent"|"curvature"|"confidence"|"valid"|"wide"|"ring"|"fork"|"lost"|"dead"]
```

单帧接口（自己管时序时用）：

```python
cam     = Camera()
img     = cam.render(world, x, y, yaw, head_yaw=..., head_pitch=..., trunk_pitch=..., mount=(0,0))
reading = detect_lane(img, cam.width, cam.height, lookahead=0.58, prior_center=last_center)
est     = cam.estimate(reading, head_yaw=..., head_pitch=..., trunk_pitch=..., mount=(0,0))
# est.bearing   到预瞄点的方位角（旧 bearing 语义）
# est.tangent   回推到本体的道路切线 = track 模式的目标角
# est.offset_m  横偏估计（左正，米）
# est.curvature 1/m（左正），est.width_m 车道宽，est.error = obs[50]
# est.confidence 0..1
```

独立方向环（不接 PPO 时）：

```python
from vision import LaneController
ctl = LaneController(mode="pd", kp=1.0, kd=0.05)   # 或 mode="direct"（= obs[50] 直通）
cmd = ctl.command_from_error(est.error, push=0.4, dt=0.04)   # [push, 0, steer]
```

批量打分（真值只用于计分，不进估计器）：

```python
from vision import sample_poses, assess, route_reference
poses  = sample_poses(world.route, 16)
expect = [route_reference(world.route, *p)["error"] for p in poses]
print(assess(world, poses, expect=expect))
```

## 3. 设计要点

**相机模型**（与 `../vision.py` 同一套投影，只是补上了俯仰、头部偏航与支架）

```
w_down = sin(p) + cos(p)·v/f      p = 安装俯角 + 头部俯仰 + 躯干俯仰
w_fwd  = cos(p) − sin(p)·v/f
w_left = −u/f
```

从相机原点沿 `d`（地平深度参数）步进 0.09→1.62 m（步长 0.02 m，与
`evaluate_track_camera.py` 同一套步长），每步采样 `road`/`height` 栅格，**首个**
落到地面的像素才算命中（自带遮挡），命中且在路面上画 235，其余 25。相机高度取
`height_at(cam) + 0.18`，所以坡道不会把路面推出画面。可选的 `gain/offset/noise/blur`
留给域随机化。

**检测**（`detect_lane`，相对 `wide_track_vision.detect_wide_road` 的改动）

1. 贴边/铺满的行不再整行丢弃，计进 `wide_rows` 后跳过；只有"窄行"进轨迹，近端铺满
   时也不会整帧失效（旧实现环岛段 0/13、2/13 的主因）。
2. `prior_center`：上一帧车道中心做起始先验；出现两条以上互不相连的白带（`fork`）
   时按"上一帧在哪一侧就在哪一侧"选道，不按"离画面中心最近"重选，避免在岛尖左右摆。
   岔口处的横向跳变不当作噪声打断轨迹。
3. 一次给出近/中/远三点、每行宽度与整条中心线；远/近宽度比（透视是否收敛）交给
   环岛判定，而不是绝对像素宽度。
4. 读数结构体带 `valid`（轨迹不足 3 行即无效）与 `fork`。

**方向估计**（`Camera.estimate`）——把整条轨迹反投影到本体坐标后做最小二乘二次拟合：

```
Y(s) = a + b·s + c·s²          a = −offset, b = sin(tangent), c = κ/2
```

* 比"单点 IPM"好在：**航向误差不会被读成横偏**（`test_heading_does_not_become_offset`）；
* 比"三点定圆"好在：用上全部轨迹行，像素量化噪声小一个量级；
* 圆弧上用 `s = X + κ²X³/6` 把像素行对应的 X 换成弧长，迭代 2 次，消掉 `X=sin(κs)/κ`
  带来的三次项；`|κ| > 4 /m`（半径 < 0.25 m）判为参数退化，退回线性拟合并降置信度；
* `error = wrap(tangent − atan2(offset, 0.6))` 与 `roller_course` 的 track 目标同构
  （`TRACK_PREVIEW_M = 0.6`）。

**真值隔离**：`(x, y, yaw)` 只进 `Camera.render`（仿真相机）。`Camera.estimate` 只吃
`LaneReading`，`LaneController` 只吃 `LaneEstimate`，两者签名里没有位姿；
`assess/route_reference` 用真值打分并显式标注 `truth_used="scoring only"`。

**头部补偿**：
* 偏航：相机装在随头部转的支架上，`cam = body + R(head_yaw)·mount`，光轴
  `yaw + head_yaw`；反投影按 `R(head_yaw)·(mount + 相机系点)` 回本体，所以头部偏航
  不会变成"横偏"。
* 俯仰：`trunk_pitch`（IMU 权威更准）与 `head_pitch` 一起进总俯角，坡道/低头看路时
  深度尺度同步变化。

**丢线 / 延迟 / 局部 reset**：
* `LOST_LIMIT = 3` 连续丢帧 → `dead`，`error=0` 且 `push=0`（与 `vision_bridge` 一致）；
  丢线期间滤波值保持上一帧，不当作 0。
* `latency_range=(0,4)` 帧 @25 Hz = 0–160 ms；延迟作用在**估计输出**上，且补偿用的是
  **拍摄那一帧**的头部姿态（不是当前帧），不会出现"用新头姿纠正旧图"的错配。
* 每环境独立 RNG（`default_rng([seed, env, reset_count])`）、独立缓冲/滤波/环岛状态；
  `reset(ids)` 只重建指定环境，其他环境逐位不变（`test_local_reset_does_not_disturb_other_envs`）。

**环岛/岔口**：`ring` 闩锁的判据是"透视不收敛"（`far_width_px / near_width_px >
0.80`）或出现 `fork`，连续 4 帧进入、连续 6 帧退出；闩锁期间改用更近的预瞄
（`RING_LOOKAHEAD = 0.48`）。这不是"环岛识别"，只是把"路突然变宽/分叉"当事件。

## 3b. 第二轮加固（单边 / 远点外推）

`Camera.estimate` 现在是五步，任何一步不满足就**降级而不是硬报**：

1. **透视一致性剔行**：每行按 `米宽 = 宽度_px × 深度 / 焦距` 换算，偏离逐帧中位数
   > 40%（`WIDTH_TOL`）的行判为"单边/两车道合并"，不进拟合；剔掉的行数写进
   `LaneEstimate.dropped_rows`。
2. **近场支撑**：最近有效行到本体的距离记入 `near_support_m`；超过 0.55 m
   （`NEAR_SUPPORT_M`）时置信度降权，且不允许出现大的切线。
3. **稳健拟合**：`Y(s)=a+b·s+c·s²`，一次 MAD 剔除 + 2 次弧长重参数化 `s=X+κ²X³/6`。
4. **外推限幅**：从最近行回推到本体时的切线变化量 `|κ·X_min|` 硬限幅 0.25 rad。
5. **支撑性判定**：由 `(AᵀWA)⁻¹` 给出斜率/截距标准差，`σ_b > 0.20 rad`、`σ_a > 0.05 m`、
   远场且 `|tangent| > 0.45`、或 `|offset| > 1 m` 任一成立 → `fallback=True`，
   `error = wrap(bearing)`（参考实现的语义：只报近场预瞄方位角），`tangent` 反写成与
   `error` 自洽的值，置信度 ×0.4。

理由：`(...)` 起点 `(-0.28, 4.19, +pi/2)` 曾报 `tangent=-0.707`。透视公式是精确针孔
（`TestPerspective` 用独立推导的正投影反解验证，误差 < 2 mm），40° 的假转向只可能来自
"单边中点"和"把远点外推 1.2 m 回原点"，上面五步分别堵这两条。

**批量张量版** `fast_camera.py`：

```python
import torch
from fast_camera import FastCamera, FastSensor, TorchWorld, load_world

world  = load_world(device="cuda")                 # 真赛道栅格优先，缺失回退解析直道
cam    = FastCamera(80, 60, device="cuda")         # 1024 环境建议 80x60
sensor = FastSensor(world, 1024, cam, latency_range=(0, 4), seed=0, device="cuda")
sensor.reset(torch.arange(0, 16))                  # 局部 reset（只重建这些环境）
out = sensor.step(poses, sense_mask=track_mask, push=push)   # 全是张量，不回 CPU
out["command"], out["error"], out["dead"], out["valid"]      # 方向/推进/丢线/可用
```

单帧路径（`cam.estimate(det)`）额外给出 `fallback` / `dropped` / `near_support`，
批量路径把它们折进 `valid` 与 `confidence`（fallback 时置信度 ×0.4）。

* 渲染：平地面闭式求交 + `steps=3` 次定点修正高度场，替代 77 步逐距离循环；
  `chunk=` 可分块控显存。
* 取线：一次 `cummax/cummin` 得到每行白段边界，每行一次 `argmin` 选段；行网格全环境共享。
* 估计：带掩码的批量 3×3 WLS + 2 次弧长重参数化，防护规则与 numpy 版一致。
* 状态：张量环形缓冲 + `filled` 计数实现 0–4 帧延迟、连续 3 帧丢线撤推进、逐环境 reset；
  热路径无 `.item()/.cpu()/.numpy()`（`test_fast_camera.py` 有静态检查）。

## 4. 尚未验证（本轮没有跑过任何进程）

1. **没有实测数字**。`test_vision.py` 一个用例都没执行；`TestUnityAsset` 的真实赛道
   结论（直道/圆弧/坡道/环岛的检出率与误差）**必须以 WSL 实跑为准**，本文不给任何
   自测数字。
2. **真实栅格未对拍**。栅格键名取自 `unity_track/build_track_lap.py` 的
   `np.savez_compressed`（`road/height/origin/step/route/checkpoint_indices`），
   采样与 `evaluate_track_camera.py` 一致（`rint((p-origin)/step)`），但相机
   俯角 68°/14°/0.18 m 仍是**待实测假设**；这组内参若与真机差 10%，`error` 会整体
   缩放。
3. **坡道**：反投影用平地面假设。直坡上方向量不受影响（左右对称），但坡上**横偏**
   会有距离级偏差；`trunk_pitch` 输入可以缓解，未标定。
4. **环岛选路**：只做到"靠上一帧所在侧保持车道"+"宽/分叉闩锁"。真正的绕岛方向
   （左绕/右绕、外圈/内圈）需要课程级信息，本模块不猜；调用方可通过 `prior_center`
   或每帧传入的 `push/head_yaw` 之外的策略层决定，README 不宣称已解决 `0/13` 起点。
5. **2 m/s 的可用性未知**：25 Hz × 0–4 帧延迟 = 最多 32 cm 位置延迟，预瞄
   0.58×H≈0.7 m 在 2 m/s 下只有约 0.35 s。这条路是否够稳必须上机/上真仿真验证，
   本轮不给结论；若不稳，先降 `latency_range` 上限或加大 `lookahead`。
6. **性能未测**：每帧 160×120×77 次步进是 numpy 全图运算，估 30–80 ms/帧/环境；
   64 环境 × 25 Hz 大概率过慢。已提供 `Camera(80, 60)` 降分辨率与 `step(sense_mask=...)`
   只让 track 环境采样两条退路，但**未实测**。
7. 未做：图像域随机化标定（光照/噪声/模糊只留了参数）、真实 MaixCAM 的镜头畸变、
   卷帘快门、轮胎打滑对视觉的影响。

## 5. 怎么跑测试

```bash
cd rl_v1/team/vision
python test_vision.py -v          # 只依赖 numpy
# 真实赛道用例：默认在 ../../unity_track/unity_track0_lap.npz 查找，也可指定
ROLLER_TRACK_ASSET=/abs/path/unity_track0_lap.npz python test_vision.py -v
```

覆盖：解析走廊几何 / 相机对称性与深度序 / 横偏与航向符号（含"航向不得读成横偏"）/
头部偏航·俯仰补偿 / 左弯右弯曲率 / 环岛宽路面不收敛 / 岔口按侧选道 / 无效图与细条 /
延迟逐帧对齐 / 启动保持 / 丢线撤推进与重获 / 局部 reset 隔离 / 批形状与 mask /
同种子可复现 / 控制器 clip 与 PD / 无真值参数 / 兼容入口 / 打分统计 / 真实赛道栅格。
