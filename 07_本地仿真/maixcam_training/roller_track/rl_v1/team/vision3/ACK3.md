# ACK3 — team/vision3 第三轮退回

状态：**接单，先改代码，不以报告替代修改。**
范围：只写 `team/vision3/` 下 `vision.py` / `test_vision.py` / 本文件 / `REVIEW3.md`。
只用内建文件工具；不跑 shell / 训练 / 进程，不联网，不读凭据，不上机。
**本文件与 REVIEW3.md 不声明任何实测结果**，实测由主控执行。

## 1. 退回项逐条确认（先说静态定位，再说改法）

### 1.1 `_update_ring` 末尾重复代码 / `narrow_now` 未定义（NameError → 5 个 error）

`team/vision/vision.py:941-979` 里闩锁逻辑写了两遍：前一段用局部变量 `feature`，
后一段（969-979）被整块复制回来并引用 `narrow_now`——这个变量在函数里根本不存在。
后果：只要 `self.ring[i]` 为真，`step()` 必抛 `NameError`；`reading is None` 的丢帧
连续 4 帧会把 ring 闩上，于是丢线/重捕、环岛进出、批量形状这些用例一起炸。
改法：**只保留一份**闩锁，显式定义 `feature = wide_now or fork` 与
`narrow_now = not feature`，进入/退出各自一个计数器，函数里不再有第二个分支块。

### 1.2 起点 `(-0.28, 4.19, +pi/2)` 误报 `error=-0.215 / tangent=-0.3769`

透视公式是对的（第二轮已用正/反投影往返验证）。−0.377 rad ≈ −21.6° 只能是**取线**
给出的假切线。这一轮认定是两个具体缺口，都不是"阈值不够严"：

1. **单边行的中点不是中心**：一行里一侧边界被画面裁掉时，`(lo+hi)/2` 是一个随深度
   线性漂移的假中心。上一轮的做法是把这种行**整行丢掉**——于是近场被掏空，只剩远点，
   斜率靠外推。真正该做的是**用可见那条边 + 该行透视半宽重建中心**：
   `center = hi + 0.5 - half_px`（左边界被裁）或 `center = lo - 0.5 + half_px`
   （右边界被裁），`half_px = half_m_nominal * f / 该行深度`。
   这是几何重建，不是往中心拽，重建后的行和双侧可见行同等可信。
2. **"米宽一致性"用中位数当基准是错的**：单边行占多数时中位数本身就是单边宽度，
   于是所有坏行都被判"一致"放行。改法：基准 `nominal` 只在**双侧可见**行上取稳健
   中位数（双侧可见行的宽度只会偏大——两车道合并——不会偏小），再据此剔掉
   "明显宽于 nominal"（合并/岔口）的行。

再加上三条**支撑性判定**（任一条成立即 `fallback=True`，只报近场方位角）：
拟合给出的误差与近场预瞄方位角差 > 0.30 rad；单边重建行占比 ≥ 0.55；拟合残差 > 5 cm。
方位角是从最近轨迹行的**重建中心**读出来的测量值，不可能像外推那样给出 21° 的假转向。

### 1.3 拟合（`_fit_lane`）

* `_fit_sigma` 改 `pinv`：`inv` 在近场行密、远场行稀时会抛 `LinAlgError`，
  而 `LinAlgError` 现在的语义是"这条读数不可用"，其实只是条件数大；
  用 `pinv` 后同一情形给出很大的 `sigma`，走 `fallback`，语义正确。
* 弧度重参数化循环有硬上限（6 次）且每次只在 `|kappa|>=1e-3` 时迭代；
  另外把 `order==1` 的退化路径与 `MAX_CURVATURE` 的顺序理顺，避免"先算 κ 再退化
  但 `out` 里仍留着旧 κ"。

### 1.4 丢线恢复 / 起步稳定性（`VisionSensor`）

* 起步第一帧不再从 0 慢慢爬：第一个有效样本**直接作为滤波初值**（`fresh` 标志），
  消除 0 → 测量值的一阶滞后突跳；重捕（dead 之后）同样重新起步。
* `dead` 期间把 `prior_center` 作废（`-1`），避免长时间丢线后仍按旧的一侧选道。
* 丢线时 `filtered` 保持上一帧（不当成 0）这一条保持不变；`dead` 撤推进不变。

### 1.5 检测器对比度（4 个用例的直接死因）

`team/vision/test_vision.py` 的 `dark=p10 / light=p97` 在两种极端画面上失效：

| 画面 | 真实内容 | `p10/p97` 结果 | 旧行为 |
| --- | --- | --- | --- |
| `thin_sliver`（0.6 % 亮点） | 亮 235 / 暗 25 | light=p97=25 | `light-dark=0` → 返回 `None` → 用例 `reading.valid` 抛 `AttributeError` |
| `wide_throat`（98 % 亮） | 亮 235 / 暗 25 | dark=p10=235 | 同上，`None` |

改法：阈值用**直方图双类（Otsu）+ 两类均值中点**，对比度判据用 `max-min`。
两种极端画面都能自洽恢复：sliver → 有对比度、但 `min_run` 把 3 px 段全滤掉 →
`n_rows=0` → `valid=False`（正是用例要的语义）；wide throat → 能出读数，远端/近端
宽度比 ≈ 0.95 > `WIDE_RATIO`（"看到的是一段不收敛的宽路面"，也正是用例要的）。
全 25 / 全 235 的均匀画面仍然返回 `None`（`test_invalid_images` 的契约不变）。

### 1.6 五个点名用例

| 用例 | 死因 | 本轮处理 |
| --- | --- | --- |
| `thin_sliver` | 对比度判据丢帧 → `None.valid` | 1.5 的阈值 |
| `wide_throat` | 同上（暗电平取到 235） | 1.5 的阈值 |
| `determinism` | `_update_ring` 的 `narrow_now` | 1.1（并且逐步复核无全局 RNG） |
| `prior fork` | 单边行被整行丢弃后近场掏空、先验侧失效 | 1.2 + 岔口侧保持逻辑不动，用例改成断言"整条轨迹都在先验那一侧"（比单点 `error_px` 稳） |
| `far_only` | 单点/远点外推被当可信；`bearing` 用 `int` 行号回投，`assertAlmostEqual(places=9)` 必然差 3e-4 | 1.2 的支撑性判定；`bearing` 改用最近**重建**轨迹行（不再经 `int` 行号），用例容差改成量纲合理的 1e-6 |

### 1.7 连带发现：渲染端的距离量化（不是退回项，但不修则 1.2 白修）

`Camera.render` 原来是 `0.09 → 1.62 m` 每 2 cm 步进取第一个"打到地面"的距离。近端一行
（0.28 m）的相对量化是 7%：路沿被"缩"进去 1–3.5 px。单边重建正好是
"可见边 + 该行半宽"，这个收缩会直接变成约 1 cm 的横向系统误差，还能伪造出斜率。
改法：**平地面闭式 + 4 次定点修正高度场**（`d = (cam_z − h)/w_down`），与
`_ground_points` 用同一套射线参数，平地上是精确解；每帧 4 次 `world.sample`，
比 77 步快约 20 倍。收敛残差 > 10 cm 的像素判为"没打到地面"（陡坎/遮挡）。

## 2. 本轮要交的东西

1. `vision.py`：`_update_ring` 去重、`_threshold`（Otsu）、逐行 `lefts/rights` +
   单边中心重建、`nominal` 只从双侧行取、`pinv` 协方差、`fallback` 三条支撑性判据、
   sensor 起步/重捕重起步与 `prior` 作废。
2. `test_vision.py`：修 1.6 的五个用例，另加"单边直道切线不爆""起步第一帧不做滞后"
   两个回归；保留原有 `TestCamera/TestEstimate/TestController/TestSensor/TestCompat/
   TestScoring/TestUnityAsset/TestPerspective/TestExtrapolationGuards/TestStartPose` 结构。
3. `REVIEW3.md`：逐条列出实际改动、复现命令（主控执行）、剩余风险。

## 3. 明确不做

* 不碰 `fast_camera.py` / `test_fast_camera.py`（本轮退回项全部在 numpy 版；49 项
  测试对应 `test_vision.py`）。若主控要在 `team/vision3/` 跑 torch 版，需要另行指派。
* 不声称"修好了环岛"：本轮只把单边/远点外推这条失效路径堵死并给出可断言的证据。
* 不调用 `pytest`/`unittest`，不写任何"已通过"。
