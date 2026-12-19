# REVIEW3 — team/vision3 第三轮

状态：**代码已改完，本轮零实测**（会话只允许内建文件工具，禁止起进程/跑测试）。
下面所有"应该/预期"都不是实测结论；实测必须由主控执行
`python test_vision.py -v`（有资产时再带 `ROLLER_TRACK_ASSET=`）。
本目录只含 `vision.py` / `test_vision.py` / `ACK3.md` / `REVIEW3.md`。

## 1. 退回项 → 实际改动对照

| 退回项 | 实际改动（文件:位置） | 为什么这样改 |
| --- | --- | --- |
| `_update_ring` 末尾重复代码、`narrow_now` 未定义 | `vision.py` `VisionSensor._update_ring` | 上一版闩锁写了两遍，第二遍引用函数里不存在的 `narrow_now`，**只要 ring 闩上就 NameError**。现在只有一份，`wide_now/fork/narrow_now` 全是显式局部变量，进入用一个计数器、退出用另一个。这是 5 个 error 的共同死因（`lost_then_dead_then_reacquire`、`ring_latch_enters_and_exits`、`batch_shapes_and_mask`、`determinism_with_same_seed`、`local_reset…`：丢帧 4 次就会把 ring 闩上）。 |
| 起点 `(-0.28, 4.19, +pi/2)` 误报 `error=-0.215 / tangent=-0.3769` | `Camera.estimate` 的单边中心重建 + `nominal` 只从双侧行取 + 三条支撑性判据 | 透视没错（`_ground_points`/`extra` 的往返自检仍在）。−0.377 rad 只能是取线假切线：单边行的段中点不是中心，而且上一版把这种行**整行丢掉**，近场被掏空、斜率全靠远点外推。现在按几何重建中心，并新增"拟合误差 vs 近场方位角冲突"等判据，冲突或支撑不足时只报近场方位角并标 `fallback`。 |
| 修正拟合 | `_fit_sigma` 改 `pinv`；`_fit_lane` 迭代上限 + 收敛判据 + 退化顺序 | `inv` 在近场行密/远场行稀时会抛 `LinAlgError`，而旧代码把"条件数大"当成"这帧不可用"整帧丢掉；`pinv` 给出大 sigma，正好走 `fallback`（语义正确）。重参数化循环加了 `allclose` 收敛判据，避免不收敛时把参数算飘。 |
| 修正丢线恢复 | `step` 的 `fresh` 重起步 + `dead` 时 `prior=-1` | 重捕后第一个样本直接当滤波初值（不再从上一帧的旧值慢慢爬）；长时间丢线把"上一帧在哪一侧"的先验作废，否则恢复时会按几秒前的一侧选道。 |
| 修正单边 | `LaneReading` 新增逐行 `lefts/rights`；`detect_lane` 区分"整行铺满"与"只裁一侧"；`estimate` 重建中心 | 整行铺满没有横向信息（跳过）；**只裁一侧的行仍然保留**，用可见那条边 + 该行透视半宽重建中心：`center = hi+0.5-half_px`（左边界被裁）/ `center = lo-0.5+half_px`（右边界被裁）。半宽先验 `nominal` 只在双侧可见行上取（双侧可见的宽度只会偏大，不会偏小——两车道合并才算偏大）。 |
| 提升起步稳定性 | `VisionSensor` 的 `fresh` + 新增用例 `test_startup_first_sample_is_not_smoothed` | 上一版 `filtered` 从 0 起：第一帧输出 = 0.4·测量值，第二帧才追上，低速小推力时表现为"先不动、再点一下"。 |
| 修 `thin_sliver` / `wide_throat` | `_threshold()`：直方图双类（Otsu）+ 两类均值中点；对比度判据 `max-min` | 上一版 `dark=p10 / light=p97`：宽路面（画面 98% 亮）时 `p10` 也取到 235；3 px 细缝（0.6% 亮点）时 `p97` 仍取到 25。两种都塌成 `light-dark==0` → `detect_lane` 返回 `None` → 用例在 `reading.valid` / `wide.far_width_px` 上抛 `AttributeError`。现在两种极端分布都能读出正确阈值：sliver → 有对比度、但 `min_run` 把 3 px 段全滤掉 → `n_rows=0`、`valid=False`；wide throat → 近端整行铺满计入 `wide_rows`，远端才收进画面 → `far/near ≈ 0.94 > WIDE_RATIO`。全 25 / 全 235 的均匀画面仍返回 `None`（`test_invalid_images` 契约不变）。 |
| 修 `prior fork` | `detect_lane` 的岔口侧保持逻辑不变；用例改为"整条轨迹都不许跑到先验的另一侧" | 单点 `error_px` 依赖像素级并列打破，改成对整条轨迹断言；实现侧真正的修复是单边重建（近场不再被掏空）。 |
| 修 `far_only` | 支撑性判据 + `bearing` 改用最近**重建轨迹行**（不再经 `int` 行号回投） | 上一版 `assertAlmostEqual(est.error, bearing_raw, places=9)` 必然差 ~3e-4——`bearing` 是拿 `int(round(row))` 的行号回投的，而期望值用的是连续行。现在用轨迹行的精确 (X, Y)，两边只剩浮点往返误差；用例容差也改成量纲合理的 1e-6。另外"只有 3 行远场"改为构造输入直接验收置信度。 |
| 渲染精度（本条是修单边时发现的连带问题） | `Camera.render`：2 cm 步进 → 平地面闭式 + 4 次定点修正高度场 | 步进法每 2 cm 才更新一次距离，近端一行（0.28 m）的相对量化 7%，路沿被"缩"进去 1–3.5 px；单边重建正好要用"可见边 → 中心"，这个偏差会变成 ~1 cm 的横向系统误差，甚至伪造出 slope。定点法与 `_ground_points` 是同一套射线参数，平地上是精确解，顺带快了约 20×（每帧 4 次 world.sample，而不是 77 次）。 |

## 2. 关键实现细节（便于 review）

* **单边重建的符号**：`lo==0` 表示左边界被裁 → 只剩右边界在 `hi` → `center = hi + 0.5 - half_px`；
  `hi==W-1` 表示右边界被裁 → `center = lo - 0.5 + half_px`；两侧都贴边 → 该行没有任何
  横向信息，跳过（计入 `wide_rows`）。
* **`nominal`**：先取双侧可见行 `Y 半宽` 的中位数，再剔除偏离 > `WIDTH_TOL` 的行重取一次中位数；
  若双侧行不足 2 行则退回先验 `HALF_WIDTH_M = 0.20`（对应 0.40 m 车道）。
  逐行筛选规则：`half_vis > nominal*(1+WIDTH_TOL)` 判"两车道合并/岔口"剔除；
  `both & half_vis < nominal*(1-WIDTH_TOL)` 判"只剩一条车道"剔除。
* **`dropped_rows`** = 总行数 − 最终进入拟合的行数（含两侧贴边、合并、重建行），`_fit_lane`
  的 MAD 剔除数另算，两者相加。
* **`fallback`（任一成立）**：`|offset|>1 m`、`|tangent|>1.2 rad`、`sigma_b>0.20 rad`、
  `sigma_a>0.05 m`、`|tangent|>0.45 且近场缺失`、`|拟合误差 − 近场方位角|>0.30 rad`、
  单边重建行占比 ≥ 0.55、拟合 RMS 残差 > 5 cm、`conf<0.15`。
  fallback 时 `error = wrap(bearing)`、`tangent = wrap(bearing + atan2(offset, preview))`、
  `conf *= 0.4`，即**只有测量值，没有外推量**。
* **`bearing`** 用"离 `reading.row` 最近的那条轨迹行"的重建 (X, Y)：`atan2(Y, X)`，`X ≤ 0.05` 时
  退回像素回投（这一条退化分支只会在极端近场上用到）。
* **渲染几何**：`down, fwd, left` 与 `_ground_points` 同式；`d` 是**射线参数**
  （`Zc = h/w_down`，不是水平距离），窗口 `[0.09, 1.62]` 米作用在 `d` 上；
  固定点收敛残差 `|cam_z - w_down*d - h| > 0.10 m` 的像素判为"没打到地面"。高度
  梯度 < 30% 的地形上 4 次迭代残差 < 1 mm。
* **真值隔离不变**：`estimate` / `LaneController` / `VisionSensor` 的方向输出只吃图像
  与自身历史；`render` 仍然只有它拿 (x, y, yaw)；`route_reference`/`assess` 的真值只用于打分。
  `test_no_truth_arguments` 继续守这条。

## 3. 复现测试（请主控执行）

```bash
cd rl_v1/team/vision3
python test_vision.py -v                      # 49 项；无资产时 TestUnityAsset/起点真位姿 2 项自动 skip
ROLLER_TRACK_ASSET=/abs/path/unity_track0_lap.npz python test_vision.py -v
```

49 项 = `TestAnalyticWorld(1) TestCamera(5) TestDetector(7) TestEstimate(7) TestController(4)
TestSensor(9) TestCompat(3) TestScoring(3) TestUnityAsset(1) TestPerspective(2)
TestExtrapolationGuards(4) TestStartPose(3)`。

本轮修改对应到用例：

```
test_thin_sliver_is_not_valid            -> _threshold
test_wide_throat_does_not_converge       -> _threshold
test_determinism_with_same_seed          -> _update_ring
test_prior_keeps_the_side_at_a_fork      -> 单边重建 + 岔口侧保持
test_far_only_steep_track_is_not_trusted -> 支撑性判据 + bearing 用轨迹行
test_far_only_patch_is_reported_as_low_confidence -> 同上
test_startup_first_sample_is_not_smoothed（新增） -> fresh 重起步
test_single_edge_straight_keeps_tangent_small     -> 单边重建 + 渲染精度
```

起点回归会打印一行 JSON（`START regression:`），要看的字段：
`reading.{n_rows,error_px,wide_rows,edge_rows,fork}`、
`estimate.{offset,tangent,error,conf,near_support,dropped,fallback}`、
`truth.{offset,error}`。**判定标准**：
`|tangent|>0.25` 时必须 `fallback=true`；`|error − truth.error| < 0.6`。
如果 `tangent` 仍大且 `fallback=false`，说明该帧被判成"近场、数据充分"，
那就要看 `edge_rows`——接近 0 表示这不是单边帧，而是真有一条斜向白带
（环岛入口/支路），属于课程级选道，本组不猜。

## 4. 剩余风险（明确未解决）

1. **本轮零实测**。所有阈值（`WIDTH_TOL=0.40`、`BEARING_CONFLICT=0.30`、
   `EDGE_TRUST=0.55`、`MAX_RESID_M=0.05`、`NEAR_SUPPORT_M=0.55`）都是量纲分析 +
   合成算例定的，没用真实帧标定。调参优先看 `assess()` 的
   `fallback_frames / dropped_rows / edge_rows / median_abs_error`。
2. **渲染器换了求交方式**（步进 → 定点）。图像整体更接近真值，但和上一轮渲染出的
   画面逐像素不同；如果有下游（策略/基线）是拿旧渲染标定的，需要重新看一遍。
   15° 以上坡道/陡坎上定点法可能不收敛（残差 > 0.10 m 的像素会被判为暗），
   目前只有 `test_trunk_pitch_compensation_on_ramp` 做冒烟。
3. **单边重建依赖 `nominal`**。如果一帧里双侧可见行不足 2 行（整帧都在单边状态），
   `nominal` 退回先验 0.20 m；真实赛道该处路宽若不是 0.40 m，重建中心会有
   `(0.20 − 真半宽)` 米的定常偏差——这一帧会被 `edge_frac ≥ 0.55` 判成 `fallback`，
   但 `error` 也只是"到近场车道中心的方位角"，横偏不再可信。
4. **两车道合并 vs 宽路面仍可能混淆**：`nominal` 取双侧行中位数，若岔口行占多数，
   基准会被拉向"单条带"（此时它反而是对的）；但"宽喉—收窄"的过渡带会被判合并而剔除，
   表现为 `dropped_rows` 偏高。
5. **坡道**：反投影仍是平地面假设（`trunk_pitch` 只能补偿俯仰，不补偿高度坡度），
   坡上横偏有系统偏差；渲染端有高度场，估计端没有。
6. **`fast_camera.py` / `test_fast_camera.py` 本轮不在交付里**（退回项全部在 numpy 版，
   49 项也对应 `test_vision.py`）。它自己那份 `TorchSensor` 不在这份 `vision.py` 里，
   本轮没有动、也没有验证；若要跑 torch 版，把 `team/vision/fast_camera.py` 拷到本目录
   即可（它 `import vision` 按名字解析，会用到这里的 `LaneEstimate`/阈值）。
7. **`detect_lane` 的 `jump_frac` 断轨**：单边帧的"段中点"本身会随深度漂移，
   极端单边（只剩一条很短的边）时仍可能在 `JUMP_FRAC=0.15` 处提前断轨，表现为
   `n_rows` 偏小、`conf` 下降；没有改成"沿边外推"是有意的（那会把假中心线再引进来）。
8. `test_prior_keeps_the_side_at_a_fork` 的"并列取左"依赖 `island_world` 的像素对称性；
   若主控改了 `island_world` 的尺寸/步长，断言可能要在两侧里放宽成"任取一侧但不摆"。
