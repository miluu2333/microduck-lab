"""Unity 原赛道仿真视觉传感 + 闭环方向控制（batch, 仅 numpy）—— 第三轮修复版。

链路
----
    TrackWorld (真实 road raster + height)  --render-->  160x120 灰度图
        --detect_lane-->  LaneReading  --Camera.estimate-->  LaneEstimate
        --VisionSensor（丢线 / 延迟 / 局部 reset）-->  obs[48:51] 与 twist 指令

第三轮相对于第二轮的改动（问题与依据见 ACK3.md / REVIEW3.md）
------------------------------------------------------------
1. `VisionSensor._update_ring` 去重：上一版闩锁逻辑被复制了两遍，第二遍引用未定义的
   `narrow_now`，只要 ring 一闩上就 `NameError`。现在只有一份，`wide_now / fork /
   narrow_now` 都是显式局部变量，进入/退出各一个计数器。
2. 检测器对比度改成**直方图双类阈值**（Otsu + 两类均值中点），对比度用 `max-min`：
   上一版 `p10/p97` 在"几乎全亮"（宽路面）和"几乎没有亮点"（细缝）两张图上都塌成
   `light-dark=0`，直接返回 `None`。
3. `LaneReading` 增加逐行 `lefts/rights`；`Camera.estimate` 对**一侧被画面裁掉**的行做
   **几何重建**（用可见那条边 + 该行透视半宽），不再整行丢弃把近场掏空。
4. 逐行"米宽一致性"的基准 `nominal` 只在**双侧可见**行上取稳健中位数（双侧可见的宽度
   只会偏大，不会偏小），据此剔掉两车道合并/岔口行。
5. 支撑性判定扩充：拟合误差与近场方位角冲突 > 0.30 rad、单边重建行占比 ≥ 0.55、
   拟合残差 > 5 cm 都走 `fallback`（只报近场方位角），并在 `_fit_sigma` 里用 `pinv`。
6. 起步稳定性：`VisionSensor` 第一个有效样本直接作为滤波初值（不再从 0 爬），重捕时
   同样重新起步，`dead` 期间作废旧的车道先验。

真值隔离
--------
位姿 (x, y, yaw) 只在仿真相机里用来**生成图像**；`Camera.estimate`、
`LaneController`、`VisionSensor` 的方向输出只吃图像与自身历史。横向偏差、路径切线、
yaw 真值都不进入估计器；`assess()` / `route_reference()` 用真值只为打分。

与既有调用点的兼容
-----------------
`road_image(x, y, yaw, curvature)`、`bearing(gray)`、`detect_wide_road(gray, w, h)`
保持 `rl_v1/vision_bridge.py` 与 `unity_track/evaluate_track_camera.py` 的签名。

本文件**未在本轮会话中运行过**（会话禁止起进程）；见 REVIEW3.md 的"复现测试"与
"剩余风险"，一切实测以主控输出为准。
"""
from __future__ import annotations

import math
import os
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# ----------------------------------------------------------------- 常量

WIDTH, HEIGHT = 160, 120          # 与 ../vision.py 一致
HFOV_DEG = 68.0                   # 水平视场，待实测的假设
MOUNT_PITCH_DEG = 14.0            # 相机安装俯角，待实测的假设
CAM_HEIGHT_M = 0.18               # 相机离地高度，待实测的假设

LOOKAHEAD = 0.58                  # 默认取远景行（占图像高度比例）
RING_LOOKAHEAD = 0.48             # 环岛/岔口内侧时缩短预瞄
PREVIEW_M = 0.6                   # 横偏 -> 方向角的预瞄距离，同 roller_course.TRACK_PREVIEW_M

RANGE_NEAR_M = 0.09               # 可视距离窗口近端
RANGE_FAR_M = 1.62                # 可视距离窗口远端（决定"看得多远"，2 m/s 时约 0.8 s）
RENDER_REFINE = 4                 # 渲染：平地面闭式 + 4 次定点修正高度场
RENDER_RESID_M = 0.10             # 渲染：定点收敛残差超过它就当作没打到地面

SCAN_FIRST = 0.38                 # 只扫图像 38%..92% 行，同 wide_track_vision
SCAN_LAST = 0.92
MIN_RUN_PX = 7                    # 一条白道至少 7 px 才算
MIN_ROWS = 3                      # 少于 3 行轨迹直接判丢线
JUMP_FRAC = 0.15                  # 相邻行中心跳变上限（占图像宽度）
LOST_LIMIT = 3                    # 连续丢 3 帧撤推进（同 vision_bridge.LOST_LIMIT）
SMOOTH = 0.6                      # 上一帧权重（同 vision_bridge.SMOOTH）
SENSE_HZ = 25.0                   # 相机 25 Hz，策略 50 Hz
RING_ENTER_FRAMES = 4             # 连续 4 帧"宽路面/岔口"判为环岛
RING_EXIT_FRAMES = 6              # 连续 6 帧恢复窄路面退出
WIDE_RATIO = 0.80                 # 远端宽度/近端宽度超过它就算"不收敛的宽路面"
MAX_CURVATURE = 4.0               # 1/m，比 0.25 m 半径更紧的弧不当作道路
BEARING_CLIP = 0.5                # obs[50] 的 clip，同 course.json
HALF_WIDTH_M = 0.20               # ../vision.py 的 |lateral| < .20；也是单边重建的先验半宽
# --- 对比度 / 单边 / 外推防护 ----------------------------------------------
CONTRAST_MIN = 24                 # 画面明暗差小于它 = 没有可用对比度（返回 None）
WIDTH_TOL = 0.40                  # 逐行米宽偏离 nominal 超过 40% 的行判为合并/异常
NEAR_SUPPORT_M = 0.55             # 最近有效轨迹行必须比这更近，否则切线与横偏都是外推
EXTRAP_CAP = 0.25                 # 从最近行回推原点时，|kappa * X_min| 的硬限幅（弧度）
TANGENT_SIGMA = 0.20              # 切线斜率标准差上限（rad）：超过 = 数据支撑不住
OFFSET_SIGMA = 0.05               # 截距（横偏）标准差上限（m）
UNSUPPORTED_TANGENT = 0.45        # 近场缺失时仍可接受的切线上限（rad）
BEARING_CONFLICT = 0.30           # 拟合误差与近场方位角的差超过它 -> 只信方位角（rad）
MAD_SIGMA = 3.0                   # 残差剔除阈值（中位数绝对偏差的倍数）
MIN_CONFIDENCE = 0.15             # 低于它只报 bearing，不给切线
EDGE_TRUST = 0.55                 # 单边（重建）行占比超过它 -> 整条轨迹靠猜，降级
MAX_RESID_M = 0.05                # 拟合残差上限（m）
ASSET_NAME = "unity_track0_lap.npz"


def wrap(a: float) -> float:
    """Wrap an angle to (-pi, pi]."""
    return math.atan2(math.sin(a), math.cos(a))


def _threshold(band: np.ndarray) -> int | None:
    """灰度带的明暗分界；没有可用对比度时返回 None。

    用直方图做**两类**划分（Otsu 最大化类间方差），再取两类均值的中点当阈值。
    上一版用 `p10 / p97` 两个百分位：画面几乎全亮（宽路面把画面铺满）时 `p10` 也是
    亮电平，几乎全暗（一道 3 px 细缝）时 `p97` 也是暗电平，两种都塌成
    `light-dark == 0` 而被当成"没有对比度"整帧丢弃。两类划分对这两种极端分布都成立。
    """
    arr = np.asarray(band)
    lo = int(arr.min())
    hi = int(arr.max())
    if hi - lo < CONTRAST_MIN:
        return None
    hist = np.bincount(arr.reshape(-1).astype(np.intp, copy=False),
                       minlength=256).astype(np.float64)
    levels = np.arange(hist.size, dtype=np.float64)
    total = float(hist.sum())
    if total <= 0.0:
        return None
    omega = np.cumsum(hist) / total
    mu = np.cumsum(hist * levels) / total
    mu_t = float(mu[-1])
    denom = omega * (1.0 - omega)
    score = np.where(denom > 1e-9, (mu_t * omega - mu) ** 2 / np.maximum(denom, 1e-9), 0.0)
    cut = int(np.argmax(score))
    below = levels <= cut
    if not below.any() or below.all():
        return None
    m0 = float(hist[below].dot(levels[below])) / max(1.0, float(hist[below].sum()))
    m1 = float(hist[~below].dot(levels[~below])) / max(1.0, float(hist[~below].sum()))
    thr = int(round(0.5 * (m0 + m1)))
    return int(min(max(thr, lo + 1), hi - 1))


# ----------------------------------------------------------------- 道路模型


class AnalyticRoad:
    """解析平地/单圆弧走廊：与 `../vision.py` 的 `offset()` 完全同一套几何。

    curvature > 0 左弯（圆心在 (0, +r)），0 为沿 +x 的直线；`ramp_deg` 让地面
    沿 +x 抬升，用于坡道冒烟测试。无限延伸，因此 `sample` 永远 valid。
    """

    def __init__(self, curvature: float = 0.0, half_width: float = HALF_WIDTH_M,
                 ramp_deg: float = 0.0, step: float = 0.01):
        self.curvature = float(curvature)
        self.half_width = float(half_width)
        self.ramp_deg = float(ramp_deg)
        self.step = float(step)
        self.route = None
        self.checkpoints = None

    # -- 几何 ------------------------------------------------------------
    def offset(self, x, y):
        """横向偏差，左正，同样本 ../vision.py:offset()."""
        k = self.curvature
        if k == 0.0:
            return np.asarray(y, dtype=float)
        r = 1.0 / k
        return (abs(r) - np.hypot(x, y - r)) * math.copysign(1.0, r)

    def height_at(self, x, y) -> float:
        return float(np.asarray(x, dtype=float) * math.tan(math.radians(self.ramp_deg)))

    # -- 渲染接口 ---------------------------------------------------------
    def sample(self, px, py, out=None):
        px = np.asarray(px, dtype=float)
        py = np.asarray(py, dtype=float)
        road = np.abs(self.offset(px, py)) < self.half_width
        height = px * math.tan(math.radians(self.ramp_deg))
        valid = np.isfinite(road) & np.isfinite(height)
        return valid, np.broadcast_to(height, road.shape), road


class TrackWorld:
    """Unity 原赛道栅格：`road` [ny, nx] 可见路面，`height` 同一网格的高度场。

    键名来自 `unity_track/build_track_lap.py` 的 `np.savez_compressed`：
    road / height / origin / step / route / checkpoint_indices。
    采样与 `unity_track/evaluate_track_camera.py` 一致：`rint((p - origin)/step)`。
    """

    def __init__(self, road, height, origin=(0.0, 0.0), step: float = 0.01,
                 route=None, checkpoints=None, name: str = "unity_track0"):
        self.road = np.asarray(road).astype(bool)
        self.height = np.asarray(height, dtype=float)
        if self.road.ndim != 2 or self.road.shape != self.height.shape:
            raise ValueError(f"road {self.road.shape} / height {self.height.shape} 形状不一致")
        self.origin = np.asarray(origin, dtype=float).reshape(2)
        self.step = float(step)
        self.route = None if route is None else np.asarray(route, dtype=float)
        self.checkpoints = None if checkpoints is None else np.asarray(checkpoints).astype(int)
        self.name = name
        self._ny, self._nx = self.road.shape

    # -- 构造 ------------------------------------------------------------
    @property
    def bounds(self):
        return (self.origin[0], self.origin[0] + self._nx * self.step,
                self.origin[1], self.origin[1] + self._ny * self.step)

    @classmethod
    def from_npz(cls, path, name: str | None = None) -> "TrackWorld":
        with np.load(str(path), allow_pickle=False) as src:
            data = {k: src[k] for k in src.files}
        return cls(road=data["road"], height=data["height"],
                   origin=data.get("origin", (0.0, 0.0)),
                   step=float(np.asarray(data.get("step", 0.01)).reshape(-1)[0]),
                   route=data.get("route"), checkpoints=data.get("checkpoint_indices"),
                   name=name or Path(path).stem)

    @classmethod
    def from_arrays(cls, road, height=None, origin=(0.0, 0.0), step: float = 0.01,
                    name: str = "arrays") -> "TrackWorld":
        road = np.asarray(road).astype(bool)
        if height is None:
            height = np.zeros(road.shape, dtype=float)
        return cls(road=road, height=height, origin=origin, step=step, name=name)

    # -- 采样 ------------------------------------------------------------
    def sample(self, px, py, out=None):
        px = np.asarray(px, dtype=float)
        py = np.asarray(py, dtype=float)
        i = np.rint((px - self.origin[0]) / self.step).astype(np.int64)
        j = np.rint((py - self.origin[1]) / self.step).astype(np.int64)
        valid = (i >= 0) & (j >= 0) & (i < self._nx) & (j < self._ny)
        ic = np.clip(i, 0, self._nx - 1)
        jc = np.clip(j, 0, self._ny - 1)
        height = self.height[jc, ic]
        road = self.road[jc, ic] & valid
        return valid, height, road

    def height_at(self, x, y) -> float:
        i = int(np.rint((x - self.origin[0]) / self.step))
        j = int(np.rint((y - self.origin[1]) / self.step))
        if not (0 <= i < self._nx and 0 <= j < self._ny):
            return 0.0
        return float(self.height[j, i])


# ----------------------------------------------------------------- 相机


class Camera:
    """理想针孔相机：向下俯视的灰度渲染 + 像素到本体坐标的反投影。

    像素 (u, v) 相对画面中心，v 向下为正。射线分量（与 `../vision.py` 同式）::

        w_down = sin(p) + cos(p) * v / f
        w_fwd  = cos(p) - sin(p) * v / f
        w_left = -u / f

    `p` 是总俯角 = 安装俯角 + 头部俯仰 + 躯干俯仰。地面点 = 相机原点 +
    d * (w_fwd * 前, w_left * 左)，落地于 cam_z - d * w_down。

    透视本身是精确针孔：同一行里 `u` 与"本体左向米"严格线性（俯仰只影响"前/下"
    分量），所以 yaw 再大也不会把横偏和航向混在一起。
    """

    def __init__(self, width: int = WIDTH, height: int = HEIGHT,
                 hfov_deg: float = HFOV_DEG, pitch_deg: float = MOUNT_PITCH_DEG,
                 height_m: float = CAM_HEIGHT_M):
        self.width = int(width)
        self.height = int(height)
        self.focal = self.width / (2.0 * math.tan(math.radians(hfov_deg) / 2.0))
        self.pitch = math.radians(pitch_deg)
        self.height_m = float(height_m)
        u, v = np.meshgrid(np.arange(self.width) - (self.width - 1) / 2.0,
                           np.arange(self.height) - (self.height - 1) / 2.0)
        self._u = u
        self._v = v
        self._rays: dict[float, tuple] = {}
        self.middle = (self.width - 1) / 2.0

    # -- 基础 ------------------------------------------------------------
    def rays(self, pitch: float):
        """按总俯角取（缓存）射线分量。"""
        key = round(float(pitch), 6)
        hit = self._rays.get(key)
        if hit is None:
            c, s = math.cos(key), math.sin(key)
            down = s + c * self._v / self.focal
            fwd = c - s * self._v / self.focal
            left = -self._u / self.focal
            hit = (down, fwd, left, down > 0.01)
            self._rays[key] = hit
        return hit

    def total_pitch(self, head_pitch: float = 0.0, trunk_pitch: float = 0.0) -> float:
        return self.pitch + float(head_pitch) + float(trunk_pitch)

    # -- 渲染 ------------------------------------------------------------
    def render(self, world, x: float, y: float, yaw: float, *,
               head_yaw: float = 0.0, head_pitch: float = 0.0, trunk_pitch: float = 0.0,
               mount: tuple = (0.0, 0.0), ground_z: float | None = None,
               gain: float = 1.0, offset: float = 0.0, noise: float = 0.0,
               rng: np.random.Generator | None = None, blur: int = 0,
               refine: int = RENDER_REFINE) -> np.ndarray:
        """从真值位姿渲染灰度图（真值只在这里出现，不进入估计器）。

        相机装在随头部偏航的支架上：cam = body + R(head_yaw) * mount，
        光轴方向 = yaw + head_yaw。

        求交用**平地面闭式 + `refine` 次定点修正高度场**（`d = (cam_z - h)/w_down`），
        与 `_ground_points` 是同一套射线参数，所以渲染和反投影严格互逆。上一版按
        2 cm 步进，近端一行会把路沿"缩"进去 1–3 px（2 cm/0.28 m 的相对量化），
        在单边重建里就是 1 cm 级的横向系统误差，索性换成精确解。
        """
        pitch = self.total_pitch(head_pitch, trunk_pitch)
        down, fwd, left, valid = self.rays(pitch)
        cam_yaw = float(yaw) + float(head_yaw)
        c, s = math.cos(cam_yaw), math.sin(cam_yaw)
        mf, ml = float(mount[0]), float(mount[1])
        mch, msh = math.cos(float(head_yaw)), math.sin(float(head_yaw))
        cam_x = float(x) + mch * mf - msh * ml
        cam_y = float(y) + msh * mf + mch * ml
        base_z = world.height_at(cam_x, cam_y) if ground_z is None else float(ground_z)
        cam_z = float(base_z) + self.height_m

        dx = fwd * c - left * s
        dy = fwd * s + left * c

        wd = np.maximum(down, 1e-3)
        far = 4.0 * RANGE_FAR_M
        dist = np.clip(cam_z / wd, 0.0, far)
        for _ in range(max(1, int(refine))):
            _, hh, _ = world.sample(cam_x + dx * dist, cam_y + dy * dist)
            dist = np.clip((cam_z - hh) / wd, 0.0, far)
        inside, height, on_road = world.sample(cam_x + dx * dist, cam_y + dy * dist)
        resid = np.abs((cam_z - wd * dist) - height)
        geom = (inside & valid & (dist >= RANGE_NEAR_M) & (dist <= RANGE_FAR_M)
                & (resid <= RENDER_RESID_M))
        road = geom & on_road
        img = np.where(road, 235.0, 25.0) * float(gain) + float(offset)
        if blur > 0:
            img = _box_blur(img, int(blur))
        if noise > 0.0:
            generator = np.random.default_rng() if rng is None else rng
            img = img + generator.normal(0.0, float(noise), img.shape)
        return np.clip(np.rint(img), 0, 255).astype(np.uint8)

    # -- 反投影 ----------------------------------------------------------
    def _ground_points(self, rows, cols, widths, *, head_yaw: float = 0.0,
                       head_pitch: float = 0.0, trunk_pitch: float = 0.0,
                       mount: tuple = (0.0, 0.0)):
        """行/列 -> 本体坐标 (X 前, Y 左) 与"该行按透视换算的米宽"。

        精确针孔：同一行里 `u` 与本体横坐标严格线性（俯仰只影响"前/下"分量），
        所以 yaw 再大也不会把横偏和航向混在一起。返回 (X, Y, width_m, ok)。
        """
        p = self.total_pitch(head_pitch, trunk_pitch)
        c, s = math.cos(p), math.sin(p)
        u = np.asarray(cols, dtype=float).reshape(-1) - self.middle
        v = np.asarray(rows, dtype=float).reshape(-1) - (self.height - 1) / 2.0
        down = s + c * v / self.focal
        ok = down > 1e-6
        dist = self.height_m / np.where(ok, down, 1.0)
        fwd = (c - s * v / self.focal) * dist + float(mount[0])
        left = (-u / self.focal) * dist + float(mount[1])
        width_m = np.asarray(widths, dtype=float).reshape(-1) * dist / self.focal
        ch, sh = math.cos(head_yaw), math.sin(head_yaw)
        X = ch * fwd - sh * left
        Y = sh * fwd + ch * left
        return X, Y, width_m, ok

    def pixels_to_body(self, rows, cols, *, head_yaw: float = 0.0,
                       head_pitch: float = 0.0, trunk_pitch: float = 0.0,
                       mount: tuple = (0.0, 0.0)) -> np.ndarray:
        """一批"落在地面上的像素"-> 本体坐标 (前, 左) [K, 2]，单位米。

        用平地面假设（不知道地面高度时这是唯一可用的假设）；坡道上深度会有偏差，
        方向量基本不受影响，见 REVIEW3.md 的限制。
        """
        cols_arr = np.asarray(cols, dtype=float)
        X, Y, _, ok = self._ground_points(rows, cols_arr, np.zeros_like(cols_arr),
                                          head_yaw=head_yaw, head_pitch=head_pitch,
                                          trunk_pitch=trunk_pitch, mount=mount)
        out = np.stack([X, Y], axis=-1)
        out[~ok] = np.nan
        return out

    def pixel_to_body(self, row: float, col: float, **kw):
        """单个像素的反投影，返回 (前, 左) 或 None。"""
        out = self.pixels_to_body([row], [col], **kw)[0]
        if not np.isfinite(out).all():
            return None
        return (float(out[0]), float(out[1]))

    # -- 从一张图得到方向 -------------------------------------------------
    def estimate(self, reading: "LaneReading | None", *, head_yaw: float = 0.0,
                 head_pitch: float = 0.0, trunk_pitch: float = 0.0,
                 mount: tuple = (0.0, 0.0), preview_m: float = PREVIEW_M,
                 clip: float = BEARING_CLIP) -> "LaneEstimate | None":
        """只用检测结果（图像行/列）计算方向量，不接受任何位姿。

        步骤（每一步都对应一条实测失效路径，见 ACK3.md）：

        1. **逐行反投影 + 单边重建**：一行里只有一侧边界被画面裁掉时，段中点不是
           车道中心。用可见那条边加"该行透视半宽"重建：左边界被裁 → `hi+0.5-half_px`，
           右边界被裁 → `lo-0.5+half_px`。上一版把这种行整行丢掉，结果是近场被掏空、
           只剩远点，斜率全靠外推（起点 −0.38 rad 假切线）。
        2. **基准半宽只从双侧可见行取**：双侧可见行的米宽只会偏大（两车道合并），
           不会偏小，所以 `nominal` 取它们的中位数再迭代一次，宽出 40% 的行判合并剔除。
        3. **稳健拟合** `Y(s)=a+b*s+c*s^2`（MAD 剔除 + 弧长重参数化），顺便给出参数标准差。
        4. **外推限幅** `|kappa*X_min| <= EXTRAP_CAP`。
        5. **支撑性判定**：参数标准差过大、近场缺失且切线过大、单边重建行占比过高、
           残差过大、或"拟合误差"与"近场方位角"冲突 > `BEARING_CONFLICT` 时判
           `fallback=True`，只报近场预瞄方位角——它是测量值，不可能像外推那样给出
           20° 的假转向。
        """
        if reading is None or not reading.valid or len(reading.rows) < MIN_ROWS:
            return None
        rows = np.asarray(reading.rows, dtype=float).reshape(-1)
        n = int(rows.size)
        centers = np.asarray(reading.centers, dtype=float).reshape(-1)
        if centers.size != n:
            return None
        if len(reading.widths) == n:
            widths = np.asarray(reading.widths, dtype=float).reshape(-1)
        else:
            widths = np.full(n, float(reading.width_px))
        if len(reading.lefts) == n:
            lefts = np.asarray(reading.lefts, dtype=float).reshape(-1)
        else:
            lefts = centers - 0.5 * widths
        if len(reading.rights) == n:
            rights = np.asarray(reading.rights, dtype=float).reshape(-1)
        else:
            rights = centers + 0.5 * widths

        p = self.total_pitch(head_pitch, trunk_pitch)
        c, s = math.cos(p), math.sin(p)
        v = rows - (self.height - 1) / 2.0
        down = s + c * v / self.focal
        ok = down > 1e-6
        dist = self.height_m / np.where(ok, down, 1.0)
        fwd = (c - s * v / self.focal) * dist + float(mount[0])
        half_vis = 0.5 * widths * dist / self.focal

        # --- 1) 单边判定与"基准半宽"
        lo_cut = lefts <= 0.5                 # 左边界被画面左沿裁掉
        hi_cut = rights >= (self.width - 1) - 0.5
        both = ok & ~lo_cut & ~hi_cut
        nominal = float(HALF_WIDTH_M)
        if int(both.sum()) >= 2:
            cand = half_vis[both]
            cand = cand[np.isfinite(cand) & (cand > 1e-6)]
            if cand.size >= 2:
                med = float(np.median(cand))
                if np.isfinite(med) and med > 1e-6:
                    tighter = cand[np.abs(cand / med - 1.0) <= WIDTH_TOL]
                    nominal = float(np.median(tighter)) if tighter.size >= 2 else med
        if not (np.isfinite(nominal) and nominal > 1e-6):
            nominal = float(HALF_WIDTH_M)
        half_px = nominal * self.focal / np.maximum(dist, 1e-6)

        # --- 2) 单边行的中心重建（几何，不是往画面中心拽）
        col = centers.copy()
        one_left = ok & lo_cut & ~hi_cut      # 只剩右边界可见
        one_right = ok & hi_cut & ~lo_cut     # 只剩左边界可见
        col[one_left] = rights[one_left] + 0.5 - half_px[one_left]
        col[one_right] = lefts[one_right] - 0.5 + half_px[one_right]
        edge = (one_left | one_right)

        # --- 3) 行筛选：整行铺满（无横向信息）/ 明显宽于基准（两车道合并）
        use = ok & ~(lo_cut & hi_cut)
        use &= ~(half_vis > nominal * (1.0 + WIDTH_TOL))
        use &= ~(both & (half_vis < nominal * (1.0 - WIDTH_TOL)))
        if int(use.sum()) < MIN_ROWS:
            use = ok & ~(lo_cut & hi_cut)     # 筛得太狠就退回"所有有横向信息的行"
            if int(use.sum()) < MIN_ROWS:
                return None
        u = col - self.middle
        left_m = (-u / self.focal) * dist + float(mount[1])
        ch, sh = math.cos(float(head_yaw)), math.sin(float(head_yaw))
        X = ch * fwd - sh * left_m
        Y = sh * fwd + ch * left_m
        use &= np.isfinite(X) & np.isfinite(Y)
        dropped = int(n - int(use.sum()))
        if int(use.sum()) < MIN_ROWS:
            return None

        # --- 4) 稳健拟合 + 外推限幅
        fit = _fit_lane(X[use], Y[use])
        if fit is None:
            return None
        a, b, kappa = fit["a"], fit["b"], fit["kappa"]
        mad_dropped = int(fit["keep"].size - int(fit["keep"].sum()))
        quality = 1.0 if fit["order"] == 2 else 0.75
        near_support = float(X[use].min())
        if near_support > 1e-3 and abs(kappa) * near_support > EXTRAP_CAP:
            kappa = math.copysign(EXTRAP_CAP / near_support, kappa)
            quality *= 0.6
        offset_m = float(-a)
        tangent = math.atan(b)
        edge_frac = float(np.count_nonzero(edge & use)) / float(max(1, int(use.sum())))

        # --- 5) 预瞄方位角：用最近 reading.row 的重建轨迹行，绕开 int 行号量化
        k = int(np.argmin(np.abs(rows - float(reading.row))))
        if not bool(use[k]):
            idx = np.flatnonzero(use)
            k = int(idx[np.argmin(np.abs(rows[idx] - float(reading.row)))])
        bearing = None
        if X[k] > 0.05:
            bearing = math.atan2(float(Y[k]), float(X[k]))
        if bearing is None or not np.isfinite(bearing):
            prev = self.pixels_to_body([reading.row], [self.middle + reading.error_px],
                                       head_yaw=head_yaw, head_pitch=head_pitch,
                                       trunk_pitch=trunk_pitch, mount=mount)[0]
            if not np.isfinite(prev).all():
                return None
            bearing = math.atan2(float(prev[1]), float(prev[0]))

        # --- 6) 置信度 + 支撑性
        sigma_a, sigma_b = fit["sigma_a"], fit["sigma_b"]
        conf = min(1.0, reading.n_rows / 8.0) * quality
        conf *= 1.0 / (1.0 + (fit["resid"] / 0.02) ** 2)
        if reading.fork:
            conf *= 0.5
        if near_support > NEAR_SUPPORT_M:
            conf *= 0.6
        if edge_frac > 0.35:
            conf *= 0.7
        predicted = wrap(tangent - math.atan2(offset_m, float(preview_m)))
        conflict = abs(wrap(predicted - bearing))
        unsupported = (abs(tangent) > UNSUPPORTED_TANGENT and near_support > NEAR_SUPPORT_M)
        fallback = bool(not np.isfinite(offset_m) or abs(offset_m) > 1.0
                        or abs(tangent) > 1.2
                        or sigma_b > TANGENT_SIGMA or sigma_a > OFFSET_SIGMA
                        or unsupported
                        or conflict > BEARING_CONFLICT
                        or edge_frac >= EDGE_TRUST
                        or fit["resid"] > MAX_RESID_M
                        or conf < MIN_CONFIDENCE)
        if fallback:
            # 信不过切线时，退回**参考实现**的语义：只报预瞄点方位角。
            offset_m = max(-1.0, min(1.0, float(offset_m)))
            tangent = wrap(bearing + math.atan2(offset_m, float(preview_m)))
            error = wrap(bearing)
            conf *= 0.4
        else:
            error = predicted
        return LaneEstimate(bearing=max(-clip, min(clip, bearing)), tangent=float(tangent),
                            offset_m=float(offset_m), curvature=float(kappa),
                            width_m=float(2.0 * nominal), error=float(error),
                            confidence=float(min(1.0, conf)), row=int(reading.row),
                            n_rows=int(reading.n_rows),
                            dropped_rows=int(dropped + mad_dropped),
                            near_support_m=float(near_support),
                            fallback=bool(fallback),
                            edge_rows=int(reading.edge_rows))


# ----------------------------------------------------------------- 拟合


def _polyfit_y(xs, ys, order: int):
    """最小二乘多项式拟合 ys ~ [1, x, x^2]，返回 (系数, RMS 残差, 设计矩阵)。"""
    A = np.stack([np.ones_like(xs)] + [xs ** k for k in range(1, order + 1)], axis=1)
    coef, *_ = np.linalg.lstsq(A, ys, rcond=None)
    resid = float(np.sqrt(np.mean((A @ coef - ys) ** 2)))
    return coef, resid, A


def _fit_sigma(A, resid: float):
    """拟合参数的标准差 (sigma_a, sigma_b)：cov = resid^2 * pinv(A^T A)。

    用 `pinv` 而不是 `inv`：近场行密、远场行稀时 `A^T A` 条件数很大，`inv` 会抛
    `LinAlgError`，而"这条读数不可用"和"条件数大所以斜率没支撑"是两件事——
    后者应该得到一个很大的 sigma，走 fallback，而不是整帧丢掉。resid 是 RMS 残差，
    只用来判断"这个斜率是不是由数据支撑的"，不做严格统计推断。
    """
    try:
        cov = np.linalg.pinv(A.T @ A) * float(max(resid, 0.0)) ** 2
    except np.linalg.LinAlgError:                       # pragma: no cover - 防御
        return float("inf"), float("inf")
    diag = np.clip(np.diag(cov), 0.0, None)
    return float(np.sqrt(diag[0])), float(np.sqrt(diag[1]))


def _fit_lane(X, Y, max_curvature: float = MAX_CURVATURE):
    """`Y(s) = a + b*s + c*s^2` 的稳健拟合（MAD 剔除 + 弧长重参数化）。

    s 是"自本体的弧长"：精确圆弧上 `X = sin(kappa*s)/kappa`，所以
    `s = X + kappa^2*X^3/6`；用拟合出的 kappa 迭代，把圆弧在 X 上的三次项消掉。
    迭代有硬上限且一旦重参数化不再变化就退出，避免不收敛时把参数算飘。

    返回 dict(a, b, kappa, resid, keep, order, sigma_a, sigma_b)；点太少/退化返回 None。
    `keep` 是传入点集上的布尔掩码（被 MAD 剔掉的是 False）。
    """
    n = int(X.size)
    if n < max(MIN_ROWS, 2):
        return None
    span = float(X.max() - X.min())
    order = 2 if (n >= 5 and span >= 0.10) else 1
    keep = np.ones(n, dtype=bool)
    s = np.asarray(X, dtype=float).copy()
    out = dict(a=0.0, b=0.0, kappa=0.0, resid=0.0, keep=keep, order=order,
               sigma_a=0.0, sigma_b=0.0)
    rejected = 0
    for _ in range(6):
        if int(keep.sum()) < order + 1:
            return None
        try:
            coef, resid, A = _polyfit_y(s[keep], Y[keep], order)
        except np.linalg.LinAlgError:
            return None
        a, b = float(coef[0]), float(coef[1])
        c2 = float(coef[2]) if order == 2 else 0.0
        kappa = 2.0 * c2 / (1.0 + b * b) ** 1.5 if order == 2 else 0.0
        if not (np.isfinite(a) and np.isfinite(b) and np.isfinite(kappa)):
            return None
        sigma_a, sigma_b = _fit_sigma(A, resid)
        out.update(a=a, b=b, kappa=kappa, resid=resid, keep=keep.copy(), order=order,
                   sigma_a=sigma_a, sigma_b=sigma_b)
        if order == 2 and abs(kappa) > max_curvature:
            order = 1                 # 比 0.25 m 半径更紧：参数退化，退回线性
            continue
        fit = a + b * s[keep] + (c2 * s[keep] ** 2 if order == 2 else 0.0)
        r = Y[keep] - fit
        mad = float(np.median(np.abs(r - np.median(r)))) * 1.4826
        if mad > 1e-6 and rejected < 2:
            bad = np.abs(r) > MAD_SIGMA * mad
            if 0 < int(bad.sum()) < r.size - 2:
                idx = np.flatnonzero(keep)
                keep[idx[bad]] = False
                rejected += 1
                continue
        if order == 2 and abs(kappa) >= 1e-3:
            s2 = X + kappa * kappa * X ** 3 / 6.0
            if np.allclose(s2, s):    # 重参数化不再变化 -> 已收敛
                break
            s = s2
            continue
        break
    return out


def _box_blur(img: np.ndarray, radius: int) -> np.ndarray:
    """竖直/水平各一次盒式模糊，用累积和实现（与 PIL 无关）。"""
    k = 2 * int(radius) + 1
    pad = np.pad(img, ((radius, radius), (0, 0)), mode="edge")
    cs = np.cumsum(pad, axis=0)
    cs = np.vstack([np.zeros((1, img.shape[1])), cs])
    img = (cs[k:] - cs[:-k]) / k
    pad = np.pad(img, ((0, 0), (radius, radius)), mode="edge")
    cs = np.cumsum(pad, axis=1)
    cs = np.hstack([np.zeros((img.shape[0], 1)), cs])
    return (cs[:, k:] - cs[:, :-k]) / k


# ----------------------------------------------------------------- 检测


@dataclass(frozen=True)
class LaneReading:
    """一帧的车道读数（像素域）。

    字段名与 `unity_track/wide_track_vision.py:RoadReading` 对齐（row/left/right/
    error_px/near_error_px/heading_px），多出的字段给方向估计与环岛判断用。
    `lefts/rights` 是逐行白段的左右端点像素，供估计器判断"哪一侧被画面裁掉"并重建中心。
    """

    row: int
    left: int
    right: int
    error_px: float
    near_error_px: float
    heading_px: float
    near_row: float
    near_center: float
    mid_row: float
    mid_center: float
    far_row: float
    far_center: float
    width_px: float
    near_width_px: float
    far_width_px: float
    n_rows: int
    wide_rows: int
    edge_rows: int
    fork: bool = False
    rows: tuple = ()
    centers: tuple = ()
    widths: tuple = ()          # 逐行像素宽度，供"透视一致性"筛行（单边/合并行剔除）
    lefts: tuple = ()           # 逐行白段左端点（像素列）
    rights: tuple = ()          # 逐行白段右端点（像素列）

    @property
    def valid(self) -> bool:
        return self.n_rows >= MIN_ROWS


RoadReading = LaneReading       # wide_track_vision 的兼容别名


@dataclass(frozen=True)
class LaneEstimate:
    """本体坐标系下的方向量（弧度，左正）。"""

    bearing: float        # 到预瞄点的方位角（等价 ../vision.py:bearing）
    tangent: float        # 回推到本体的道路切线（即 track 模式的目标角）
    offset_m: float       # 横向偏差估计，左正，米
    curvature: float      # 1/m，左正
    width_m: float        # 车道宽估计，米
    error: float          # wrap(tangent - atan2(offset, PREVIEW_M))，即 obs[50]
    confidence: float
    row: int
    n_rows: int
    # --- 诊断（带默认值，旧的按位置构造不受影响） -------------------------
    dropped_rows: int = 0        # 被"单边重建/一致性/MAD"剔除或重建的行数
    near_support_m: float = 0.0  # 最近有效轨迹点的前进距离
    fallback: bool = False       # True = 切线被否决，改报预瞄方位角
    edge_rows: int = 0           # 其中"被画面裁掉一侧"的行数（诊断用）


def _as_image(gray, width: int, height: int) -> np.ndarray | None:
    if isinstance(gray, (bytes, bytearray, memoryview)):
        arr = np.frombuffer(gray, dtype=np.uint8)
    else:
        arr = np.asarray(gray)
        if arr.ndim == 2:
            if arr.shape != (height, width):
                raise ValueError(f"image {arr.shape} != ({height}, {width})")
            return arr.astype(np.uint8, copy=False)
        arr = arr.reshape(-1)
        if arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
    if arr.size != width * height:
        raise ValueError(f"packed image {arr.size} != {width * height}")
    return arr.reshape(height, width)


def _runs(row_pixels: np.ndarray, cutoff: int, min_run: int) -> list[tuple[int, int]]:
    """一行里连续 >= cutoff 的像素段 [lo, hi]。"""
    light = np.asarray(row_pixels) >= cutoff
    if not light.any():
        return []
    edges = np.diff(np.concatenate(([0], light.view(np.int8), [0])))
    starts = np.flatnonzero(edges == 1)
    ends = np.flatnonzero(edges == -1) - 1
    return [(int(s), int(e)) for s, e in zip(starts, ends) if e - s + 1 >= min_run]


def detect_lane(gray, width: int = WIDTH, height: int = HEIGHT, *,
                lookahead: float = LOOKAHEAD, min_run: int = MIN_RUN_PX,
                prior_center: float | None = None,
                jump_frac: float = JUMP_FRAC) -> LaneReading | None:
    """自下而上追白道，返回一帧读数；图像无对比度时返回 None。

    相对 `wide_track_vision.detect_wide_road` 的三处改动：

    * **整行铺满**（左右都贴边）的行不进轨迹，计进 `wide_rows`——这种行没有任何横向
      信息；**只裁掉一侧**的行保留（计进 `edge_rows`），由 `Camera.estimate` 用可见那条
      边重建中心，不再整行丢掉把近场掏空；
    * 支持 `prior_center`：上一帧的车道中心作为起始先验，岔口处靠连续性选道，
      不会被"离画面中心最近"带偏；
    * 轨迹一次给出近/中/远三点与整条中心线，方向量由几何而非单一像素偏移得出。
    """
    img = _as_image(gray, width, height)
    if img is None:
        return None
    first = int(round((height - 1) * SCAN_FIRST))
    last = int(round((height - 1) * SCAN_LAST))
    cutoff = _threshold(img[first:last])
    if cutoff is None:
        return None
    middle = (width - 1) / 2.0
    center = float(prior_center) if prior_center is not None else middle
    jump_px = max(jump_frac * width, 6.0)

    trace: list[tuple[int, int, int, float]] = []
    wide_rows = edge_rows = 0
    fork = False
    for row in range(last, first - 1, -1):
        runs = _runs(img[row], cutoff, min_run)
        if not runs:
            if len(trace) >= MIN_ROWS:
                break
            continue
        if any(lo == 0 or hi == width - 1 for lo, hi in runs):
            edge_rows += 1
        # 左右都贴边 = 整行铺满，没有横向信息；只贴一边的行仍然能用（单边重建）
        inner = [(lo, hi) for lo, hi in runs if not (lo == 0 and hi == width - 1)]
        if not inner:
            wide_rows += 1
            continue
        multi = len(inner) > 1
        if multi:
            fork = True
            if prior_center is not None:
                # 岔口/环岛：多条互不相连的白带同时出现时，沿上一帧所在的一侧走，
                # 不按"离画面中心最近"重选，否则会在岛尖左右摆。
                side = 1.0 if prior_center >= middle else -1.0
                same = [r for r in inner if ((r[0] + r[1]) / 2.0 - middle) * side >= 0.0]
                if same:
                    inner = same
        pick = min(inner, key=lambda r: (max(r[0] - center, center - r[1], 0.0),
                                         abs((r[0] + r[1]) / 2.0 - center)))
        current = (pick[0] + pick[1]) / 2.0
        # 岔口处换到选定车道是一次有意的跳变，不当作噪声打断轨迹
        if trace and not multi and abs(current - center) > jump_px:
            break
        center = current
        trace.append((row, pick[0], pick[1], current))

    n = len(trace)
    if n == 0:
        return LaneReading(row=int(round((height - 1) * lookahead)), left=0, right=0,
                           error_px=0.0, near_error_px=0.0, heading_px=0.0,
                           near_row=0.0, near_center=middle, mid_row=0.0, mid_center=middle,
                           far_row=0.0, far_center=middle, width_px=0.0,
                           near_width_px=0.0, far_width_px=0.0, n_rows=0,
                           wide_rows=int(wide_rows), edge_rows=int(edge_rows))
    rows_arr = np.array([t[0] for t in trace], dtype=float)
    ls_arr = np.array([t[1] for t in trace], dtype=float)
    rs_arr = np.array([t[2] for t in trace], dtype=float)
    cent = np.array([t[3] for t in trace], dtype=float)
    widths = rs_arr - ls_arr + 1.0
    if n >= 5:
        g_near, g_far = slice(0, 2), slice(n - 2, n)
    else:
        g_near, g_far = slice(0, 1), slice(n - 1, n)
    mid = slice(n // 2, n // 2 + 1)
    near_row = float(rows_arr[g_near].mean())
    near_center = float(cent[g_near].mean())
    mid_row = float(rows_arr[mid].mean())
    mid_center = float(cent[mid].mean())
    far_row = float(rows_arr[g_far].mean())
    far_center = float(cent[g_far].mean())
    near_width = float(widths[g_near].mean())
    far_width = float(widths[g_far].mean())
    requested = (height - 1) * lookahead
    k = int(np.argmin(np.abs(rows_arr - requested)))
    row, lo, hi, col = trace[k]
    return LaneReading(row=int(row), left=int(lo), right=int(hi),
                       error_px=float(col - middle),
                       near_error_px=float(near_center - middle),
                       heading_px=float(far_center - near_center),
                       near_row=near_row, near_center=near_center,
                       mid_row=mid_row, mid_center=mid_center,
                       far_row=far_row, far_center=far_center,
                       width_px=float(hi - lo + 1),
                       near_width_px=near_width, far_width_px=far_width,
                       n_rows=int(n),
                       wide_rows=int(wide_rows), edge_rows=int(edge_rows),
                       fork=bool(fork),
                       rows=tuple(int(t[0]) for t in trace),
                       centers=tuple(float(t[3]) for t in trace),
                       widths=tuple(float(w) for w in widths),
                       lefts=tuple(float(v) for v in ls_arr),
                       rights=tuple(float(v) for v in rs_arr))


def detect_wide_road(gray, width: int = WIDTH, height: int = HEIGHT, *,
                     lookahead: float = LOOKAHEAD, min_run: int = MIN_RUN_PX,
                     prior_center: float | None = None):
    """`wide_track_vision.detect_wide_road` 的兼容入口：无效读数返回 None。"""
    reading = detect_lane(gray, width, height, lookahead=lookahead, min_run=min_run,
                          prior_center=prior_center)
    return reading if (reading is not None and reading.valid) else None


# ----------------------------------------------------------------- 闭环控制


class LaneController:
    """把一条 LaneEstimate 变成 obs[48:51] / twist 指令的纯方向环。

    输入只有估计量（图像派生物）；接口刻意不接受 (x, y, yaw)，防止真值泄漏。
    mode="direct" 与 vision_bridge 的语义一致（obs[50] = 误差本身）；
    mode="pd" 给独立闭环基线用。
    """

    def __init__(self, kp: float = 1.0, kd: float = 0.0, clip: float = BEARING_CLIP,
                 mode: str = "direct"):
        if mode not in ("direct", "pd"):
            raise ValueError(f"unknown mode {mode!r}")
        self.kp = float(kp)
        self.kd = float(kd)
        self.clip = float(clip)
        self.mode = mode
        self.prev: float | None = None

    def reset(self) -> None:
        self.prev = None

    def clone(self) -> "LaneController":
        return LaneController(kp=self.kp, kd=self.kd, clip=self.clip, mode=self.mode)

    def command_from_error(self, error: float, push: float = 0.0, dt: float = 0.04):
        error = float(error)
        if self.mode == "direct":
            steer = error
        else:
            rate = 0.0 if (self.prev is None or dt <= 0.0) else (error - self.prev) / float(dt)
            steer = self.kp * error + self.kd * rate
        self.prev = error
        steer = wrap(max(-self.clip, min(self.clip, steer)))
        return np.array([max(-0.6, min(0.6, float(push))), 0.0, steer], dtype=np.float32)

    def command(self, estimate: "LaneEstimate | None", push: float = 0.0, dt: float = 0.04):
        error = 0.0 if estimate is None else float(estimate.error)
        return self.command_from_error(error, push=push, dt=dt)


# ----------------------------------------------------------------- 批量传感


class VisionSensor:
    """批量视觉传感器：25 Hz 采样、逐环境延迟、丢线撤推进、按局部 reset。

    每个环境拥有独立的延迟帧数、随机数流与一阶滤波状态；`reset(ids)` 只重建
    这些环境，不影响同批其他环境（对应"局部 reset"）。

    第三轮补的两条**起步稳定性**（`fresh` 标志）：第一个有效样本直接作为滤波初值，
    不再让 `filtered` 从 0 爬到测量值（否则起步第一帧的转向指令被压扁、第二帧才追上，
    在低速小推力时表现为左右点动）；长时间丢线后重捕也一样重新起步。`dead` 期间
    把车道先验作废，避免恢复时按几秒前的一侧选道。
    """

    def __init__(self, world, n: int, camera: Camera | None = None, *,
                 latency_range: tuple[int, int] = (0, 4), seed: int = 0,
                 smoothing: float = SMOOTH, lost_limit: int = LOST_LIMIT,
                 preview_m: float = PREVIEW_M, ring_latch: bool = True,
                 controller: LaneController | None = None,
                 min_run: int = MIN_RUN_PX):
        self.world = world
        self.camera = camera or Camera()
        self.n = int(n)
        self.latency_range = (int(latency_range[0]), int(latency_range[1]))
        if self.latency_range[0] > self.latency_range[1]:
            raise ValueError("latency_range 下限大于上限")
        self.max_latency = max(1, self.latency_range[1])
        self.smoothing = float(smoothing)
        self.lost_limit = int(lost_limit)
        self.preview_m = float(preview_m)
        self.ring_latch = bool(ring_latch)
        self.controller = controller or LaneController()
        self.min_run = int(min_run)
        self.seed = int(seed)

        self._buf = [deque(maxlen=self.max_latency + 1) for _ in range(self.n)]
        self._controllers = [self.controller.clone() for _ in range(self.n)]
        self.latency = np.zeros(self.n, dtype=np.int64)
        self.filtered = np.zeros(self.n)
        self.raw = np.zeros(self.n)
        self.lost = np.zeros(self.n, dtype=np.int64)
        self.dead = np.zeros(self.n, dtype=bool)
        self.ring = np.zeros(self.n, dtype=bool)
        self.wide = np.zeros(self.n, dtype=bool)
        self.prior = np.full(self.n, -1.0)
        self.valid = np.zeros(self.n, dtype=bool)
        self.confidence = np.zeros(self.n)
        self.bearing = np.zeros(self.n)
        self.offset = np.zeros(self.n)
        self.tangent = np.zeros(self.n)
        self.curvature = np.zeros(self.n)
        self.reading = [None] * self.n
        self.resets = np.zeros(self.n, dtype=np.int64)
        self._ring_frames = np.zeros(self.n, dtype=np.int64)
        self._narrow_frames = np.zeros(self.n, dtype=np.int64)
        self.fork = np.zeros(self.n, dtype=bool)
        self.fresh = np.ones(self.n, dtype=bool)     # 下一个有效样本 = 滤波初值
        self._rng = [np.random.default_rng([self.seed, i]) for i in range(self.n)]
        for i in range(self.n):
            self.latency[i] = self._draw_latency(i)
        self.command = np.zeros((self.n, 3), dtype=np.float32)

    # -- 随机与 reset ----------------------------------------------------
    def _draw_latency(self, i: int) -> int:
        lo, hi = self.latency_range
        if hi <= 0:
            return 0
        return int(self._rng[i].integers(lo, hi + 1))

    def reset(self, env_ids=None) -> None:
        """只重建给定环境；None = 全部。其他环境的状态逐位不动。"""
        ids = range(self.n) if env_ids is None else np.asarray(env_ids).reshape(-1)
        for raw_id in ids:
            i = int(raw_id)
            if not (0 <= i < self.n):
                raise IndexError(f"env id {i} out of range")
            self.resets[i] += 1
            self._rng[i] = np.random.default_rng([self.seed, i, int(self.resets[i])])
            self.latency[i] = self._draw_latency(i)
            self._buf[i].clear()
            self.filtered[i] = 0.0
            self.raw[i] = 0.0
            self.lost[i] = 0
            self.dead[i] = False
            self.ring[i] = False
            self.wide[i] = False
            self.prior[i] = -1.0
            self.valid[i] = False
            self.confidence[i] = 0.0
            self.bearing[i] = 0.0
            self.offset[i] = 0.0
            self.tangent[i] = 0.0
            self.curvature[i] = 0.0
            self.reading[i] = None
            self._ring_frames[i] = 0
            self._narrow_frames[i] = 0
            self.fork[i] = False
            self.fresh[i] = True
            self._controllers[i].reset()
            self.command[i] = 0.0

    # -- 主循环 ----------------------------------------------------------
    def step(self, poses, *, sense_mask=None, head_yaw=None, head_pitch=None,
             trunk_pitch=None, mount=None, push=None, dt: float = 0.04) -> dict:
        """`poses` 为 [N, 3] (x, y, yaw)，只在渲染时使用。

        返回 dict：error（obs[50] 用值，丢线时归零）、push、bearing、offset、
        tangent、curvature、confidence、valid、wide、ring、lost、dead、
        command [N, 3]。未参与本帧采样的环境保持上一帧输出。
        """
        poses = np.asarray(poses, dtype=float).reshape(-1, 3)
        if poses.shape[0] != self.n:
            raise ValueError(f"poses {poses.shape[0]} != n {self.n}")
        mask = np.ones(self.n, dtype=bool) if sense_mask is None else np.asarray(sense_mask, bool)
        if mask.shape[0] != self.n:
            raise ValueError("sense_mask 长度与 n 不一致")
        push_arr = np.zeros(self.n) if push is None else np.asarray(push, dtype=float).reshape(-1)
        if push_arr.shape[0] == 1:
            push_arr = np.full(self.n, float(push_arr[0]))
        if push_arr.shape[0] != self.n:
            raise ValueError("push 长度与 n 不一致")

        for i in np.flatnonzero(mask).tolist():
            x, y, yaw = poses[i]
            hy = _item(head_yaw, i)
            hp = _item(head_pitch, i)
            tp = _item(trunk_pitch, i)
            mt = _mount(mount, i)
            frame = self.camera.render(self.world, x, y, yaw, head_yaw=hy,
                                       head_pitch=hp, trunk_pitch=tp, mount=mt)
            prior = None if self.prior[i] < 0.0 else float(self.prior[i])
            reading = detect_lane(frame, self.camera.width, self.camera.height,
                                  lookahead=RING_LOOKAHEAD if self.ring[i] else LOOKAHEAD,
                                  min_run=self.min_run, prior_center=prior)
            self.reading[i] = reading
            self.fork[i] = bool(reading is not None and reading.fork)
            # 环岛/岔口状态先更新，再决定下一帧的预瞄
            self._update_ring(i, reading)
            if reading is not None and reading.valid:
                # 岔口帧要记住"选定车道"的中心，否则下一帧会在岛尖左右摆
                self.prior[i] = ((reading.error_px + self.camera.middle) if reading.fork
                                 else reading.near_center)
            est = self.camera.estimate(reading, head_yaw=hy, head_pitch=hp,
                                       trunk_pitch=tp, mount=mt, preview_m=self.preview_m)
            self._buf[i].append(est)
            delayed = self._delayed(i)
            if delayed is None:
                self.lost[i] += 1
                self.valid[i] = False
            else:
                self.lost[i] = 0
                self.valid[i] = True
                self.raw[i] = delayed.error
                self.bearing[i] = delayed.bearing
                self.offset[i] = delayed.offset_m
                self.tangent[i] = delayed.tangent
                self.curvature[i] = delayed.curvature
                self.confidence[i] = delayed.confidence
            self.dead[i] = bool(self.lost[i] >= self.lost_limit)
            # 起步/重捕：第一个有效样本直接当滤波初值，不做一阶滞后
            if self.valid[i]:
                if self.fresh[i]:
                    self.filtered[i] = float(self.raw[i])
                    self.fresh[i] = False
                else:
                    self.filtered[i] = (self.smoothing * self.filtered[i]
                                        + (1.0 - self.smoothing) * self.raw[i])
            if self.dead[i]:
                self.fresh[i] = True
                self.prior[i] = -1.0        # 长时间丢线：旧的一侧先验作废
            error = 0.0 if self.dead[i] else float(self.filtered[i])
            push_i = 0.0 if self.dead[i] else float(push_arr[i])
            self.command[i] = self._controllers[i].command_from_error(
                error, push=push_i, dt=dt)

        return dict(error=self.command[:, 2].astype(np.float32).copy(),
                    push=self.command[:, 0].copy(),
                    bearing=self.bearing.copy(), offset=self.offset.copy(),
                    tangent=self.tangent.copy(), curvature=self.curvature.copy(),
                    confidence=self.confidence.copy(), valid=self.valid.copy(),
                    wide=self.wide.copy(), ring=self.ring.copy(), fork=self.fork.copy(),
                    lost=self.lost.copy(), dead=self.dead.copy(),
                    command=self.command.copy())

    # -- 内部 ------------------------------------------------------------
    def _delayed(self, i: int):
        buf = self._buf[i]
        if not buf:
            return None
        idx = min(self.latency[i], len(buf) - 1)
        return buf[-1 - idx]

    def _update_ring(self, i: int, reading) -> None:
        """环岛/岔口闩锁（只有**一份**逻辑；上一版这里被复制成两段并引用未定义的
        `narrow_now`，ring 一闩上就 NameError）。

        判据不是绝对路宽，而是"透视收敛"：正常路面远端一定比近端窄，环岛/岔口
        的远端仍然铺开（`far_width_px / near_width_px` 接近 1），或有两条以上
        互不相连的白带（`fork`）。近端几行铺满画面是相机贴地的常态，不算证据。
        """
        if reading is None:
            wide_now, fork = True, False
        else:
            ratio = reading.far_width_px / max(1.0, reading.near_width_px)
            fork = bool(reading.fork)
            wide_now = bool(reading.n_rows < 4 or ratio > WIDE_RATIO)
        narrow_now = not (wide_now or fork)
        self.wide[i] = bool(wide_now)
        if not self.ring_latch:
            return
        if self.ring[i]:
            # 退出：连续 RING_EXIT_FRAMES 帧"既不宽也没岔口"
            self._narrow_frames[i] = self._narrow_frames[i] + 1 if narrow_now else 0
            if self._narrow_frames[i] >= RING_EXIT_FRAMES:
                self.ring[i] = False
                self._narrow_frames[i] = 0
        else:
            # 进入：连续 RING_ENTER_FRAMES 帧"宽或者有岔口"
            self._ring_frames[i] = 0 if narrow_now else self._ring_frames[i] + 1
            if self._ring_frames[i] >= RING_ENTER_FRAMES:
                self.ring[i] = True
                self._ring_frames[i] = 0
                self._narrow_frames[i] = 0


def _item(value, i: int) -> float:
    """标量或 [N] 数组取第 i 个。"""
    if value is None:
        return 0.0
    arr = np.asarray(value, dtype=float).reshape(-1)
    return float(arr[i]) if arr.size > 1 else float(arr[0])


def _mount(value, i: int) -> tuple:
    if value is None:
        return (0.0, 0.0)
    arr = np.asarray(value, dtype=float).reshape(-1, 2)
    row = arr[i] if arr.shape[0] > 1 else arr[0]
    return (float(row[0]), float(row[1]))


# ----------------------------------------------------------------- 真值评估


def route_reference(route, x: float, y: float, yaw: float, preview_m: float = PREVIEW_M) -> dict:
    """用参考路线打分的真值（**只用于评估/奖励**，不得进入控制器）。

    与 `roller_course.path_geometry` 的语义一致：offset 左正，target =
    tangent - atan2(offset, preview_m)，error = wrap(target - yaw)。
    """
    route = np.asarray(route, dtype=float)
    if route.ndim != 2 or route.shape[0] < 3:
        raise ValueError("route 需要 >= 3 个点")
    d2 = (route[:, 0] - x) ** 2 + (route[:, 1] - y) ** 2
    i = int(np.argmin(d2))
    nxt = route[(i + 1) % route.shape[0]]
    prv = route[(i - 1) % route.shape[0]]
    tangent = math.atan2(nxt[1] - prv[1], nxt[0] - prv[0])
    left = (-math.sin(tangent), math.cos(tangent))
    offset = (x - route[i, 0]) * left[0] + (y - route[i, 1]) * left[1]
    target = wrap(tangent - math.atan2(offset, float(preview_m)))
    return dict(index=i, offset=offset, tangent=tangent, target=target,
                error=wrap(target - yaw))


def sample_poses(route, count: int = 16) -> np.ndarray:
    """沿参考路线均匀取位姿 (x, y, yaw)，用于批量评估视觉。

    切线用前后各 2 个采样点（约 2 cm 基线）；两端做 clamp 而不是回绕，开放折线
    与闭环赛道都不会在端点取到反向切线（闭环首尾本来相邻，clamp 误差可忽略）。
    """
    route = np.asarray(route, dtype=float)
    n = int(route.shape[0])
    idx = np.linspace(0, n - 1, int(count)).astype(int)
    poses = np.zeros((len(idx), 3))
    for k, i in enumerate(idx):
        nxt = route[min(n - 1, i + 2)]
        prv = route[max(0, i - 2)]
        poses[k] = (route[i, 0], route[i, 1],
                    math.atan2(nxt[1] - prv[1], nxt[0] - prv[0]))
    return poses


def assess(world, poses, *, camera: Camera | None = None, lookahead: float = LOOKAHEAD,
           preview_m: float = PREVIEW_M, expect=None, sample_hz: float = SENSE_HZ) -> dict:
    """批量跑一遍渲染+检测+估计，返回命中率与（可选）对真值的误差统计。

    `expect` 是每个位姿的期望 obs[50]（真值，**仅用于打分**）。统计量都带样本数，
    没有样本时返回 None 而不是 0，避免"没测到"被读成"误差为零"。
    """
    cam = camera or Camera()
    poses = np.asarray(poses, dtype=float).reshape(-1, 3)
    truth = None if expect is None else np.asarray(expect, dtype=float).reshape(-1)
    if truth is not None and truth.shape[0] != poses.shape[0]:
        raise ValueError("expect 长度与 poses 不一致")
    errors, offsets, bearings = [], [], []
    detections = wide = rings = fallbacks = 0
    dropped, support, edges = [], [], []
    for k in range(poses.shape[0]):
        x, y, yaw = poses[k]
        frame = cam.render(world, x, y, yaw)
        reading = detect_lane(frame, cam.width, cam.height, lookahead=lookahead)
        if reading is None or not reading.valid:
            continue
        detections += 1
        ratio = reading.far_width_px / max(1.0, reading.near_width_px)
        wide += int(reading.n_rows < 4 or ratio > WIDE_RATIO)
        rings += int(ratio > WIDE_RATIO or reading.fork)
        est = cam.estimate(reading, preview_m=preview_m)
        if est is None:
            continue
        bearings.append(est.bearing)
        offsets.append(est.offset_m)
        fallbacks += int(est.fallback)
        dropped.append(est.dropped_rows)
        support.append(est.near_support_m)
        edges.append(est.edge_rows)
        if truth is not None:
            errors.append(wrap(est.error - truth[k]))
    err = np.abs(np.asarray(errors, dtype=float)) if errors else np.zeros(0)
    off = np.abs(np.asarray(offsets, dtype=float)) if offsets else np.zeros(0)
    return dict(frames=int(poses.shape[0]), detections=int(detections),
                estimates=int(len(bearings)),
                detection_rate=float(detections / max(1, poses.shape[0])),
                wide_frames=int(wide), ring_frames=int(rings),
                fallback_frames=int(fallbacks),
                dropped_rows=int(np.sum(dropped)) if dropped else 0,
                edge_rows=int(np.sum(edges)) if edges else 0,
                median_near_support_m=float(np.median(support)) if support else None,
                median_abs_error=float(np.median(err)) if err.size else None,
                p95_abs_error=float(np.quantile(err, 0.95)) if err.size else None,
                mean_abs_error=float(err.mean()) if err.size else None,
                median_abs_offset_m=float(np.median(off)) if off.size else None,
                sample_hz=float(sample_hz), lookahead=float(lookahead),
                truth_used="scoring only")


# ----------------------------------------------------------------- 兼容入口


_ASSET: list = [None, False]        # [path, resolved]


def find_asset() -> Path | None:
    """定位 `unity_track0_lap.npz`：环境变量优先，其次往上找 unity_track/。"""
    if _ASSET[1]:
        return _ASSET[0]
    env = os.environ.get("ROLLER_TRACK_ASSET")
    here = Path(__file__).resolve().parent
    candidates = []
    if env:
        candidates.append(Path(env))
    for depth in range(1, 6):
        try:
            base = here.parents[depth - 1]
        except IndexError:
            break
        candidates.append(base / "unity_track" / ASSET_NAME)
        candidates.append(base / ASSET_NAME)
    for cand in candidates:
        try:
            if cand.is_file():
                _ASSET[0] = cand
                _ASSET[1] = True
                return cand
        except OSError:              # 无权限的祖先后缀不该让整条链失败
            continue
    _ASSET[0] = None
    _ASSET[1] = True
    return None


_DEFAULT: dict = {}


def default_camera() -> Camera:
    cam = _DEFAULT.get("camera")
    if cam is None:
        cam = Camera()
        _DEFAULT["camera"] = cam
    return cam


def default_world(curvature: float = 0.0):
    """真实赛道栅格优先；缺失时退回解析走廊（`curvature` 只影响后者）。"""
    world = _DEFAULT.get("world")
    if world is None:
        path = find_asset()
        if path is not None:
            world = TrackWorld.from_npz(path)
            _DEFAULT["asset"] = str(path)
        else:
            world = AnalyticRoad(0.0)
        _DEFAULT["world"] = world
    if isinstance(world, AnalyticRoad) and world.curvature != float(curvature):
        cache = _DEFAULT.setdefault("analytic", {})
        key = float(curvature)
        if key not in cache:
            cache[key] = AnalyticRoad(key, world.half_width, world.ramp_deg)
        return cache[key]
    return world


def road_image(x: float, y: float, yaw: float, curvature: float = 0.0) -> np.ndarray:
    """`../vision.py:road_image` 的兼容版：真赛道栅格或解析走廊。"""
    return default_camera().render(default_world(curvature), x, y, yaw)


def bearing(gray) -> float | None:
    """`../vision.py:bearing` 的兼容版：图像 -> 方位角（rad，左正，±0.5）。"""
    cam = default_camera()
    reading = detect_lane(gray, cam.width, cam.height, lookahead=LOOKAHEAD)
    est = cam.estimate(reading)
    if est is None:
        return None
    return max(-BEARING_CLIP, min(BEARING_CLIP, float(est.bearing)))


def describe() -> dict:
    return dict(image=[WIDTH, HEIGHT], hfov_deg=HFOV_DEG, pitch_deg=MOUNT_PITCH_DEG,
                cam_height_m=CAM_HEIGHT_M, lookahead=LOOKAHEAD,
                range_m=[RANGE_NEAR_M, RANGE_FAR_M], lost_limit=LOST_LIMIT,
                smoothing=SMOOTH, sense_hz=SENSE_HZ, preview_m=PREVIEW_M,
                asset=str(_DEFAULT.get("asset")) if _DEFAULT.get("asset") else None,
                defaults="latency 0..4 frame @25 Hz, ring latch on, per-env reset",
                verified=False)


__all__ = [
    "WIDTH", "HEIGHT", "HFOV_DEG", "MOUNT_PITCH_DEG", "CAM_HEIGHT_M", "LOOKAHEAD",
    "RING_LOOKAHEAD", "PREVIEW_M", "LOST_LIMIT", "SMOOTH", "SENSE_HZ",
    "WIDTH_TOL", "NEAR_SUPPORT_M", "EXTRAP_CAP", "TANGENT_SIGMA", "OFFSET_SIGMA",
    "UNSUPPORTED_TANGENT", "BEARING_CONFLICT", "EDGE_TRUST", "HALF_WIDTH_M",
    "CONTRAST_MIN", "MIN_RUN_PX", "MIN_ROWS", "WIDE_RATIO",
    "AnalyticRoad", "TrackWorld", "Camera", "LaneReading", "RoadReading",
    "LaneEstimate", "LaneController", "VisionSensor", "detect_lane",
    "detect_wide_road", "route_reference", "sample_poses", "assess",
    "find_asset", "default_camera", "default_world", "road_image", "bearing",
    "describe", "wrap",
]
