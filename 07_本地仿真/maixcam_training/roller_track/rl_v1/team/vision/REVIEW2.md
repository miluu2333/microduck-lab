# REVIEW2 — team/vision 第二轮

状态：**代码已改完，本轮未运行任何测试**（会话只允许文件工具）。下面所有"应该/预期"
都不是实测结论；实测必须由主控在 WSL 里跑 `test_vision.py` / `test_fast_camera.py`。

## 1. 起点 (-0.28, 4.19, +pi/2) 的判定：不是透视，是取线

先回答"核查透视"：**透视公式是对的**，而且是精确针孔。`../vision.py` 的投影与
`vision.py` 的 `_ground_points` 同式：

```
right = u ,  forward = f·cos p − v·sin p ,  down = f·sin p + v·cos p
```

反投影 `u → 左向米` 与俯仰解耦（同一行里 `u` 与本体横坐标严格线性），所以 yaw 再大、
俯仰再深，也不会把"航向"读成"横偏"。本轮新增 `TestPerspective` 用**独立推导的正投影**
（从旋转矩阵推出 `u=-f·L/(C·F+S·h)`、`v=f(C·h−S·F)/(C·F+S·h)`）反解回 `(F, L)`，
要求误差 < 2 mm：这条把一个 0.6 m / 14° 的点算到 `v≈5.6 px`（与手算一致）才算过。

`tangent=-0.707 rad`（−40.5°）在直道上**不可能**由透视误差产生（那是 0.1° 级的量），
只能来自取线给出了一条"斜 40° 的假中心线"。两条机理，正好对上报告里的数字：

1. **单边**：一行里只看见路的一侧边界（另一侧被画面边框裁掉，或与另一片白区连通），
   此时"白段中点"不是车道中心，而是随深度线性漂移的假中心 → `b=sin(tangent)` 直接是大数。
2. **远点外推**：近端几行被裁/铺满而丢掉后，只剩 `X≈1.0–1.4 m` 的远点，却仍把
   `a,b,κ` 外推 1.2 m 回原点；κ 的像素量化误差在这一步被放大成 0.2 rad 以上。

上一轮代码的两处助推，本轮都已堵掉：

| 上一轮 | 本轮 |
| --- | --- |
| `wide_rows` 只计数，单边行照样进拟合 | `Camera.estimate` 按**逐行透视一致性**剔行：`米宽 = 宽度_px·深度/f` 应恒定，偏离中位数 > 40% 的行判为单边/合并，计入 `dropped_rows` |
| 无条件把 `a,b,κ` 外推到 `X=0` | ① 外推量 `|κ·X_min|` 限幅 0.25 rad；② `Y=a+bs+cs²` 拟合给出斜率的**标准差**（`(AᵀWA)⁻¹·残差²`），`σ_b>0.20 rad` 或 `σ_a>0.05 m` 即判"数据支撑不住"；③ 远场（最近行 > 0.55 m）且 `|tangent|>0.45` 判无支撑 |

判"支撑不住"时的输出语义（重要）：**退回参考实现的语义**，只报近场预瞄方位角
`error = wrap(bearing)`，并把 `tangent` 反写成与 `error` 自洽的值，同时 `fallback=True`、
置信度 ×0.4。`bearing` 只是"到 0.5–0.9 m 处车道中心的角度"，是测量值，物理上不可能
给出 40° 的假转向。

## 2. 实际修改（本轮）

`vision.py`
1. 新增常量 `WIDTH_TOL / NEAR_SUPPORT_M / EXTRAP_CAP / TANGENT_SIGMA / OFFSET_SIGMA /
   UNSUPPORTED_TANGENT / MAD_SIGMA / MIN_CONFIDENCE`。
2. `LaneReading` 增加 `widths`（逐行像素宽度）。
3. `LaneEstimate` 增加 `dropped_rows / near_support_m / fallback`（带默认值，
   旧的位置参数构造不受影响）。
4. 新增 `Camera._ground_points`（行 → (X, Y, 该行米宽, ok)）；`pixels_to_body` 改为调用它，
   两条路径不再可能漂移。
5. 新增 `_fit_sigma` / `_fit_lane`：稳健拟合 = 1 次 MAD 剔除 + 2 次弧长重参数化 +
   参数标准差；`_polyfit_y` 不变。
6. `Camera.estimate` 重写为 5 步（剔行 → 近场支撑 → 稳健拟合 → 外推限幅 → 支撑性判定），
   `width_m` 改用逐行米宽的中位数。
7. 检测器 `detect_lane` 补 `widths` 透传；`_runs`/选段/岔口按侧逻辑不改。
8. `assess` 增加 `fallback_frames / dropped_rows / median_near_support_m`。
9. `sample_poses` 两端的邻居由"回绕"改为"钳制"（开放折线不再取到 π 切线）。

`test_vision.py`（新增 3 个类）
* `TestPerspective`：正投影 ↔ 反投影往返（3 个俯角 × 16 个点）、头部偏航旋转。
* `TestExtrapolationGuards`：用人工 `LaneReading`（不依赖栅格）直接验收
  ① 远场 0.52 rad 切线必须 `fallback` 且 `error==bearing`；② 米宽 3 倍的行被剔掉；
  ③ 近场充分时不降级（横偏 5 cm 读出 5 cm）；④ 强弯的外推量被限幅到 0.25 rad。
* `TestStartPose`：① 合成直道 + 近端单边（偏 18 cm，近端右侧边界被裁）必须
  `|tangent|<0.20`、`offset≈0.18`、`error≈−atan2(0.18,0.6)`；② 真资产回放
  `(-0.28, 4.19, +pi/2)`，打印读数与真值，并断言**>0.25 rad 的切线必须带 fallback 标记**、
  估计误差与路线真值差 < 0.6 rad。

`fast_camera.py`（新文件，独立实现）
* `TorchWorld`：栅格（`from_npz`，一次性 H2D）与解析走廊两种形态；`sample/height_at`
  全张量 gather。
* `FastCamera.render`：平地面闭式求交 + 3 次定点修正高度场（替代 77 步逐距离循环），
  内参与 `vision.py` 完全一致，支持 `chunk=` 分块控显存。
* `FastCamera.scan/detect`：一次 `cummax/cummin` 求出每行白段边界 → 每行一次 `argmin`
  选段（带上一帧先验），行网格全环境共享；`fork/wide` 用段起点计数与远/近宽度比。
* `FastCamera.estimate`：带掩码的批量 3×3 WLS（`torch.linalg.solve`）＋ 2 次弧长重参数化，
  横偏/切线/曲率/预瞄方位角全闭式；与 numpy 版同一套剔行、限幅、fallback 规则。
* `FastSensor`：张量环形缓冲（`L=max_lat+1`）+ 逐环境 `filled` 实现 0–4 帧延迟、
  连续丢 3 帧撤推进、`reset(ids)` 局部重建；`sense_mask` 用 `nonzero` 选子集，
  全程无 `.item()/.cpu()/.numpy()`（有静态测试守住）。
* `test_fast_camera.py`：与 numpy 版**渲染与方向量对拍**（一致率 > 0.97、offset 差 < 3 cm）、
  512 环境 80×60 批量、`sense_mask` 保持、热路径无同步调用（`inspect.getsource` 静态检查）、
  延迟逐帧对齐、丢线撤推进、局部 reset 隔离。

## 3. 复现测试（主控执行）

```bash
cd rl_v1/team/vision
python test_vision.py -v                 # 需要 numpy；真资产用例自动 skip
python test_fast_camera.py -v            # 需要 torch
# 真资产（起点回归会打印一行 JSON，抄进 REPORT.md）：
ROLLER_TRACK_ASSET=/path/unity_track0_lap.npz python test_vision.py -v
```

起点回归的关键输出字段：`reading.{n_rows,error_px,width_px,wide_rows,fork}`、
`estimate.{offset,tangent,error,conf,near_support,dropped,fallback}`、`truth.{offset,error}`。
如果 `tangent` 仍在 0.5 rad 以上且 `fallback=false`，说明该帧被判定为"近场、数据充分"，
那就要看 `error_px` —— 此时是**检测到了一条真实存在的斜向白带**（环岛入口/支路），
不是估计器问题，需要课程级选道，见第 4 节。

## 4. 剩余风险（明确未解决）

1. **本轮零实测**。所有阈值（40% 米宽、0.20 rad 斜率标准差、0.55 m 近场、0.25 rad 限幅）
   都是量纲分析 + 合成算例定的，**没有用真实帧标定**。真实赛道的一段直道如果宽度沿
   深度明显变化（宽窄渐变、坡道口），`WIDTH_TOL=0.40` 可能误剔行 → 轨迹变短 →
   置信度下降 → 频繁 `fallback`。表现为 `assess()` 的 `fallback_frames` 偏高、
   `median_abs_error` 变大。优先看这两个数字再调阈值。
2. **近场完全缺失时的切线仍可能错**（只是被标记 `fallback`）。如果某帧近端只剩远场、
   且远场恰好是一条真实斜带（环岛入口），`error` 会退化成方位角——对环岛选道仍不够，
   需要课程层给左/右绕行信息，本组不猜。
3. **米宽假设**：单边判据假设"同一条路每行米宽恒定"。真实赛道有岔口/停车区/坡道口，
   那里米宽本来就变，会被当成异常剔掉（宁可少用行，不错误中心线）。
4. **坡道**：反投影仍是平地面假设，`trunk_pitch` 只能缓解；`fast_camera` 的渲染多了
   高度场定点修正，但**估计**同样用平地面反投影，横偏在坡上有系统偏差。
5. **`fast_camera` 未与真实栅格对拍**（只与解析走廊对拍），也**未在 GPU 上跑过**；
   `torch.nanmedian`/`cummax` 在大 batch 下的显存峰值只做了静态估算
   （160×120 建议 ≤256 环境，或 80×60 + `chunk=`）。
6. `fast_camera` 的延迟用"张量环形缓冲 + filled 计数"复刻 numpy 版语义，但**边角**
   （`sense_mask` 下延迟计数是否按采样帧推进）只做了静态推理，未跑。
7. `test_vision.py` 里 `TestSensor` 的若干断言依赖 `smoothing=0` 的精确等价；
   若主控改了默认 `SMOOTH`，需要同步。
