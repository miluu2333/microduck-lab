"""合成场景 + 光线投射渲染器 + 步态抖动模型。

为什么先做合成
--------------
硬件不在线时，管线必须能跑、能量化。合成数据的三个用途：
1. 有**真值位姿与真值平面图**，可以算建图漂移、轨迹误差，而不是"看着像"；
2. 抖动可参数化（频率/幅度/方向），增稳算法的收益能直接量出来；
3. 相机、ToF、IMU 的噪声模型可控，便于做鲁棒性扫描。

渲染的是几何真值：每个像素对若干竖直面片 + 地面 + 天花板求交，取最近交点。
深度按**沿光轴的 z 深度**输出（ToF 常见输出），单位毫米。
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .types import Intrinsics, Pose


# --------------------------------------------------------------------------- #
# 场景
# --------------------------------------------------------------------------- #
@dataclass
class Quad:
    """一块竖直面片：线段 a→b，高度区间 [z0, z1]。"""

    a: np.ndarray          # (2,) 世界 xy
    b: np.ndarray          # (2,)
    z0: float
    z1: float
    normal: np.ndarray     # (2,) 单位法向，指向"正面"
    color: tuple[int, int, int]
    tex: float = 0.0
    name: str = "wall"

    def __post_init__(self) -> None:
        d = self.b - self.a
        self.length = float(np.linalg.norm(d))
        self.dir = d / max(self.length, 1e-9)
        self.inv_len = 1.0 / max(self.length, 1e-9)   # 投影到单位方向后归一到 [0,1]


def _norm2(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-9 else np.array([1.0, 0.0])


class Scene:
    """一组竖直面片 + 地面 + 天花板。"""

    def __init__(self, name: str = "scene"):
        self.name = name
        self.quads: list[Quad] = []
        self.floor_z = 0.0
        self.ceil_z = 2.4
        self.bounds = (-5.0, -5.0, 5.0, 5.0)   # x0, y0, x1, y1
        self.floor_color = (118, 118, 118)
        self.ceil_color = (196, 196, 196)

    def add_wall(
        self,
        a,
        b,
        z0: float = 0.0,
        z1: float | None = None,
        color=(210, 208, 200),
        facing=(0.0, 0.0),
        tex: float | None = None,
        name: str = "wall",
    ) -> Quad:
        a = np.asarray(a, dtype=np.float64)
        b = np.asarray(b, dtype=np.float64)
        z1 = self.ceil_z if z1 is None else z1
        d = _norm2(b - a)
        n = np.array([d[1], -d[0]])
        mid = 0.5 * (a + b)
        if float(n @ (np.asarray(facing, dtype=np.float64) - mid)) < 0:
            n = -n
        q = Quad(a, b, z0, z1, n, tuple(int(c) for c in color),
                 tex=float(abs(hash(name)) % 97) if tex is None else tex, name=name)
        self.quads.append(q)
        return q

    def add_box(self, x0, y0, x1, y1, z0=0.0, z1=None, color=(205, 205, 200),
                name="box", **kw):
        """矩形柱体（四面墙，法向一律朝外）。"""
        z1 = self.ceil_z if z1 is None else z1
        cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
        pts = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
        for i in range(4):
            a, b = pts[i], pts[(i + 1) % 4]
            mx, my = (a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0
            outward = (cx + 2.0 * (mx - cx), cy + 2.0 * (my - cy))
            self.add_wall(a, b, z0, z1, color=color, facing=outward, name=f"{name}{i}", **kw)

    def wall_segments(self) -> np.ndarray:
        """真值平面图：所有面片的 (x1,y1,x2,y2)，用于建图评估。"""
        return np.array([[q.a[0], q.a[1], q.b[0], q.b[1]] for q in self.quads], dtype=np.float64)


def build_corridor_scene(room=(6.0, 5.0), island=(2.2, 1.9, 3.8, 3.1)) -> Scene:
    """6×5 m 房间 + 中央岛，四周留 ~1.4 m 通道。岛可绕一圈，适合考验建图闭环。"""
    W, H = room
    s = Scene("corridor_loop")
    s.bounds = (0.0, 0.0, W, H)
    c = (W / 2, H / 2)
    # 外墙（法向朝内）
    s.add_wall((0, 0), (W, 0), color=(214, 210, 198), facing=c, name="south")
    s.add_wall((W, 0), (W, H), color=(208, 206, 200), facing=c, name="east")
    s.add_wall((W, H), (0, H), color=(214, 210, 198), facing=c, name="north")
    s.add_wall((0, H), (0, 0), color=(208, 206, 200), facing=c, name="west")
    # 中央岛（法向朝外，即朝通道）
    x0, y0, x1, y1 = island
    s.add_box(x0, y0, x1, y1, color=(150, 148, 140), name="island")
    # 岛底踢脚线：给近距离深度一点结构
    s.add_wall((x0, y0), (x1, y0), 0.10, 0.45, color=(40, 40, 45), tex=3.0,
               facing=(3.0, y0 - 1.0), name="island_skirt")
    # 三个色块路标：东墙红、北墙绿、西墙蓝 —— 供规则/VLM/VLN 三档对照
    # 注意：颜色按 **BGR** 给（渲染结果直接交给 cv2，别再当成 RGB 写）
    s.add_wall((W - 0.02, 1.55), (W - 0.02, 2.05), 0.35, 0.95, color=(40, 40, 200), tex=11.0,
               facing=c, name="sign_red")
    s.add_wall((3.35, H - 0.02), (3.85, H - 0.02), 0.35, 0.95, color=(60, 190, 60), tex=12.0,
               facing=c, name="sign_green")
    s.add_wall((0.02, 2.6), (0.02, 3.1), 0.35, 0.95, color=(200, 80, 40), tex=13.0,
               facing=c, name="sign_blue")
    return s


def build_room_scene() -> Scene:
    """更简单的矩形房间，用于冒烟测试。"""
    s = Scene("room")
    s.bounds = (0.0, 0.0, 4.0, 3.0)
    c = (2.0, 1.5)
    s.add_wall((0, 0), (4, 0), facing=c, name="s")
    s.add_wall((4, 0), (4, 3), facing=c, name="e")
    s.add_wall((4, 3), (0, 3), facing=c, name="n")
    s.add_wall((0, 3), (0, 0), facing=c, name="w")
    return s


# --------------------------------------------------------------------------- #
# 渲染
# --------------------------------------------------------------------------- #
def _cast_all(scene: Scene, pose: Pose, dw: np.ndarray, max_range: float,
              chunk: int = 4096):
    """向量化光线投射（float32 + 分块）。

    分块让 (C,Q) 中间数组留在缓存里：256×192、Q=12 时整帧一次性算是 92 ms，
    按 4096 条分块后约 26 ms。
    """
    o = pose.t.astype(np.float32)
    dw = dw.astype(np.float32, copy=False)
    N = dw.shape[0]
    Q = len(scene.quads)
    best_t = np.full(N, np.inf, dtype=np.float32)
    best_sid = np.full(N, -3, dtype=np.int32)
    best_s = np.zeros(N, dtype=np.float32)
    best_z = np.zeros(N, dtype=np.float32)
    best_ndot = np.zeros(N, dtype=np.float32)

    if Q:
        nrm = np.stack([q.normal for q in scene.quads]).astype(np.float32)
        anc = np.stack([q.a for q in scene.quads]).astype(np.float32)
        qdir = np.stack([q.dir for q in scene.quads]).astype(np.float32)
        inv = np.array([q.inv_len for q in scene.quads], dtype=np.float32)
        z0 = np.array([q.z0 for q in scene.quads], dtype=np.float32)
        z1 = np.array([q.z1 for q in scene.quads], dtype=np.float32)
        num = np.sum((anc - o[:2]) * nrm, axis=1)
        rows = np.arange(chunk)

        for start in range(0, N, chunk):
            d = dw[start:start + chunk]
            c = d.shape[0]
            dn = d[:, :2] @ nrm.T
            with np.errstate(divide="ignore", invalid="ignore"):
                tt = num[None, :] / dn
            px = o[0] + tt * d[:, 0:1]
            py = o[1] + tt * d[:, 1:2]
            pz = o[2] + tt * d[:, 2:3]
            s = ((px - anc[:, 0]) * qdir[:, 0] + (py - anc[:, 1]) * qdir[:, 1]) * inv
            ok = ((dn < -1e-9) & (tt > 0.03) & (tt < max_range)
                  & (pz >= z0) & (pz <= z1) & (s >= 0.0) & (s <= 1.0))
            tt[~ok] = np.inf
            rr = rows[:c]
            arg = tt.argmin(axis=1)
            tmin = tt[rr, arg]
            hit = np.isfinite(tmin)
            if np.any(hit):
                h = np.nonzero(hit)[0] + start
                best_t[h] = tmin[hit]
                best_sid[h] = arg[hit]
                best_s[h] = s[rr[hit], arg[hit]]
                best_z[h] = pz[rr[hit], arg[hit]]
                best_ndot[h] = dn[rr[hit], arg[hit]]

    dz = dw[:, 2].astype(np.float32)
    x0, y0, x1, y1 = scene.bounds
    with np.errstate(divide="ignore", invalid="ignore"):
        tf = (np.float32(scene.floor_z) - o[2]) / dz
    okf = np.isfinite(tf) & (tf > 0.03) & (tf < max_range) & (dz < -1e-6)
    if np.any(okf):
        idx = np.nonzero(okf)[0]
        px = o[0] + tf[idx] * dw[idx, 0]
        py = o[1] + tf[idx] * dw[idx, 1]
        idx = idx[(px >= x0) & (px <= x1) & (py >= y0) & (py <= y1) & (tf[idx] < best_t[idx])]
        best_t[idx] = tf[idx]
        best_sid[idx] = -2
        best_z[idx] = scene.floor_z
        best_ndot[idx] = dz[idx]

    with np.errstate(divide="ignore", invalid="ignore"):
        tc = (np.float32(scene.ceil_z) - o[2]) / dz
    okc = np.isfinite(tc) & (tc > 0.03) & (tc < max_range) & (dz > 1e-6)
    if np.any(okc):
        idx = np.nonzero(okc)[0]
        px = o[0] + tc[idx] * dw[idx, 0]
        py = o[1] + tc[idx] * dw[idx, 1]
        idx = idx[(px >= x0) & (px <= x1) & (py >= y0) & (py <= y1) & (tc[idx] < best_t[idx])]
        best_t[idx] = tc[idx]
        best_sid[idx] = -1
        best_z[idx] = scene.ceil_z
        best_ndot[idx] = dz[idx]

    return best_t, best_sid, best_s, best_z, best_ndot


def _shade(scene: Scene, sid: np.ndarray, s: np.ndarray, z: np.ndarray,
           px: np.ndarray, py: np.ndarray, t: np.ndarray, ndot: np.ndarray) -> np.ndarray:
    """向量化上色（程序纹理 + 法向明暗 + 距离雾）。"""
    N = sid.shape[0]
    rgb = np.zeros((N, 3), dtype=np.float64)
    fog = np.exp(-0.10 * np.clip(t, 0.0, None))
    lam = 0.45 + 0.55 * np.clip(-ndot, 0.0, 1.0)
    hg = 0.85 + 0.15 * np.clip(z / max(scene.ceil_z, 1e-6), 0.0, 1.0)

    m = sid == -2
    if np.any(m):
        chk = ((np.floor(px * 2.0) + np.floor(py * 2.0)) % 2).astype(np.float64)
        tex = 0.80 + 0.20 * chk
        rgb[m] = np.array(scene.floor_color)[None, :] * (tex * fog * 0.95)[m, None]

    m = sid == -1
    if np.any(m):
        tex = 0.85 + 0.15 * np.sin(px * 9.1) * np.cos(py * 7.7)
        rgb[m] = np.array(scene.ceil_color)[None, :] * (tex * fog)[m, None]

    m = sid >= 0
    if np.any(m):
        base = np.array([q.color for q in scene.quads], dtype=np.float64)
        seeds = np.array([q.tex for q in scene.quads], dtype=np.float64)
        qi = sid[m]
        te = seeds[qi]
        u = s[m]
        v = z[m]
        texval = (0.86
                  + 0.10 * np.sin(te * 1.7 + u * 26.0)
                  + 0.06 * np.sin(te * 0.9 + v * 41.0)
                  + 0.04 * np.cos(u * 7.0 + v * 5.0))
        gain = texval * lam[m] * hg[m] * fog[m]
        rgb[m] = base[qi] * gain[:, None]
    return np.clip(rgb, 0, 255)


def render(
    scene: Scene,
    pose: Pose,
    intr: Intrinsics,
    max_range: float = 8.0,
    rng: np.random.Generator | None = None,
    rgb_noise: float = 2.0,
    jpeg_quality: int = 72,
    depth_noise_base_mm: float = 4.0,
    depth_noise_rel: float = 0.005,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """渲染一帧。

    返回 (rgb uint8 HxWx3, depth_mm uint16 HxW, semantic int16 HxW)。
    深度是**沿光轴的 z 深度**，单位毫米；无效处 0。
    """
    h, w = intr.h, intr.w
    rays = intr.rays().reshape(-1, 3)
    dw = rays @ pose.R.T
    o = pose.t

    t, sid, s, z, ndot = _cast_all(scene, pose, dw, max_range)
    hit = np.isfinite(t)
    tt = np.where(hit, t, 0.0)
    px = o[0] + tt * dw[:, 0]
    py = o[1] + tt * dw[:, 1]

    rgb_lin = _shade(scene, sid, s, z, px, py, tt, ndot)
    rgb_lin[~hit] = 18.0

    rgb = rgb_lin.reshape(h, w, 3)
    if rgb_noise > 0 and rng is not None:
        rgb = rgb + rng.normal(0.0, rgb_noise, rgb.shape)
    rgb = np.clip(rgb, 0, 255).astype(np.uint8)
    rgb = cv2.GaussianBlur(rgb, (3, 3), 0.6)
    if jpeg_quality > 0:
        ok, enc = cv2.imencode(".jpg", rgb, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality])
        if ok:
            rgb = cv2.imdecode(enc, cv2.IMREAD_COLOR)

    depth = np.where(hit, tt, 0.0) * rays[:, 2]      # 径向距离 → z 深度
    depth = depth * 1000.0
    if rng is not None and (depth_noise_base_mm > 0 or depth_noise_rel > 0):
        sigma = depth_noise_base_mm + depth_noise_rel * np.clip(depth, 0, None)
        depth = depth + rng.normal(0.0, 1.0, depth.shape) * sigma * hit
    depth = np.clip(np.round(depth), 0, 65534).astype(np.uint16)
    depth[~hit] = 0

    return rgb, depth.reshape(h, w), sid.reshape(h, w).astype(np.int16)


def downsample_depth(depth_mm: np.ndarray, w: int, h: int) -> np.ndarray:
    """把高分辨率深度降到 ToF 分辨率（最近邻，避免把远近混在一起）。"""
    if depth_mm.shape[1] == w and depth_mm.shape[0] == h:
        return depth_mm
    return cv2.resize(depth_mm, (w, h), interpolation=cv2.INTER_NEAREST)


# --------------------------------------------------------------------------- #
# 运动：绕岛步态行走 + 抖动 + 刻意转头
# --------------------------------------------------------------------------- #
@dataclass
class GaitParams:
    speed: float = 0.15            # m/s，实测约 0.1，这里略快以便采数据
    gait_hz: float = 1.8           # 步态频率
    yaw_amp_deg: float = 2.4       # 头部偏航抖动
    pitch_amp_deg: float = 3.0     # 俯仰抖动
    roll_amp_deg: float = 2.6      # 横滚抖动
    bob_m: float = 0.009           # 垂直起伏
    sway_m: float = 0.010          # 左右摆动
    base_pitch_deg: float = 4.0    # 头默认略抬头（看路标）
    height: float = 0.32           # 相机离地高度
    noise_deg: float = 0.6         # 随机抖动底噪


@dataclass
class LookEvent:
    """刻意转头：在 [t0,t1] 内平滑转到 yaw/pitch 偏移，再转回。"""

    t0: float
    t1: float
    yaw_deg: float = 0.0
    pitch_deg: float = 0.0


class LoopWalker:
    """沿闭合折线匀速行走，叠加步态抖动。

    折线顶点处的朝向是**突变的**（一段结束立刻换下一段）。真实机器人不会瞬转
    90°，而且这种不连续会让 IMU 的有限差分把"瞬转"当成一个巨大的角速度脉冲，
    姿态滤波器来不及跟上——实测在顶点处姿态一次性差 90°，之后再也不回来。
    所以这里预先把手测的航向做成表格并做时间平均（约 1 s 的转弯过程）。
    """

    def __init__(self, path: list[tuple[float, float]], gait: GaitParams | None = None,
                 look_events: list[LookEvent] | None = None, seed: int = 7,
                 turn_time_s: float = 1.0):
        self.pts = np.asarray(path, dtype=np.float64)
        seg = np.linalg.norm(np.diff(self.pts, axis=0), axis=1)
        self.cum = np.concatenate([[0.0], np.cumsum(seg)])
        self.total = float(self.cum[-1])
        self.gait = gait or GaitParams()
        self.look = look_events or []
        # 漂移用固定相位的正弦和，保证 pose_at(t) 是 t 的纯函数
        self.ph = np.random.default_rng(seed).uniform(0.0, 2.0 * np.pi, size=(6,))
        self._build_table(turn_time_s)

    def _build_table(self, turn_time_s: float) -> None:
        """预计算 (位置, 航向) 表，航向做时间平均，且**严格周期**。

        绕一圈航向累计 2π，所以直接对 s 采样会得到不周期序列，接缝处必然突跳。
        做法：先去趋势 ``g(s) = h(s) - 2π·s/L``（g 是周期的），对 g 做环形平滑，
        取用时再加回 2π·s/L。这样接缝处天然连续，绕几圈都不会跳。
        """
        step = 0.02
        n = max(8, int(round(self.total / step)))
        self._tab_s = np.arange(n) * (self.total / n)      # 严格周期，不含端点
        pos = np.zeros((n, 2))
        head = np.zeros(n)
        for i, s in enumerate(self._tab_s):
            p, h = self._point_raw(s)
            pos[i] = p
            head[i] = h
        head = np.unwrap(head)
        turn = 2.0 * np.pi * (self.total / self.total)      # 一圈的累计转角 = 2π
        g = head - turn * (self._tab_s / self.total)        # 周期分量

        w = max(1, int(round(0.5 * turn_time_s * self.gait.speed * n / self.total)))
        if w > 0:
            k = np.ones(2 * w + 1) / (2 * w + 1)
            padded = np.concatenate([g[-w:], g, g[:w]])     # 周期填充
            g = np.convolve(padded, k, mode="valid")
        self._tab_pos = pos
        self._tab_g = g                                     # 存去趋势后的周期航向

    def _point_at(self, s: float) -> tuple[np.ndarray, float]:
        s = s % self.total
        n = len(self._tab_s)
        i = int(np.searchsorted(self._tab_s, s, side="right") - 1)
        i = min(max(i, 0), n - 1)
        nxt = (i + 1) % n
        span = self._tab_s[nxt] - self._tab_s[i]
        if span <= 0:
            span += self.total
        u = (s - self._tab_s[i]) / span
        p = self._tab_pos[i] + u * (self._tab_pos[nxt] - self._tab_pos[i])
        g = self._tab_g[i] + u * (self._tab_g[nxt] - self._tab_g[i])
        h = g + 2.0 * np.pi * (s / self.total)              # 加回趋势
        return p, float(h)

    def _point_raw(self, s: float) -> tuple[np.ndarray, float]:
        s = s % self.total
        i = int(np.searchsorted(self.cum, s, side="right") - 1)
        i = min(max(i, 0), len(self.pts) - 2)
        seg_len = max(self.cum[i + 1] - self.cum[i], 1e-9)
        u = (s - self.cum[i]) / seg_len
        p = self.pts[i] + u * (self.pts[i + 1] - self.pts[i])
        d = (self.pts[i + 1] - self.pts[i]) / seg_len
        return p, float(np.arctan2(d[1], d[0]))

    def _drift(self, t: float) -> tuple[float, float, float]:
        a = np.deg2rad(self.gait.noise_deg * 2.0)
        p = self.ph
        return (
            a * (np.sin(0.53 * t + p[0]) + 0.5 * np.sin(1.7 * t + p[1])),
            a * (np.sin(0.61 * t + p[2]) + 0.5 * np.sin(1.3 * t + p[3])),
            a * (np.sin(0.47 * t + p[4]) + 0.5 * np.sin(1.9 * t + p[5])),
        )

    def _look_offset(self, t: float) -> tuple[float, float]:
        yaw = pitch = 0.0
        for e in self.look:
            if e.t0 <= t <= e.t1:
                ramp = 0.35
                k = min(np.clip((t - e.t0) / ramp, 0, 1), np.clip((e.t1 - t) / ramp, 0, 1))
                yaw += np.deg2rad(e.yaw_deg) * k
                pitch += np.deg2rad(e.pitch_deg) * k
        return yaw, pitch

    def pose_at(self, t: float) -> Pose:
        g = self.gait
        t = max(float(t), 0.0)          # 负时间会在闭合折线上绕到终点，必须钉住
        p, heading = self._point_at(g.speed * t)
        phase = 2.0 * np.pi * g.gait_hz * t

        sh_yaw = np.deg2rad(g.yaw_amp_deg) * (np.sin(phase) + 0.35 * np.sin(2 * phase + 1.1))
        sh_pitch = np.deg2rad(g.pitch_amp_deg) * (np.sin(2 * phase + 0.6) + 0.30 * np.sin(3 * phase))
        sh_roll = np.deg2rad(g.roll_amp_deg) * np.sin(phase + 2.1)
        d_yaw, d_pitch, d_roll = self._drift(t)
        sh_yaw += d_yaw
        sh_pitch += d_pitch
        sh_roll += d_roll

        look_yaw, look_pitch = self._look_offset(t)

        bob = g.bob_m * np.sin(2 * phase)
        sway = g.sway_m * np.sin(phase)
        pos = np.array([p[0], p[1], g.height + bob])
        left = np.array([-np.sin(heading), np.cos(heading)])
        pos[:2] += sway * left

        yaw = heading + sh_yaw + look_yaw
        pitch = np.deg2rad(g.base_pitch_deg) + sh_pitch + look_pitch
        return Pose.look_at(pos, yaw, pitch, sh_roll)

    def gyro_accel(self, t: float, dt: float = 1.0 / 30.0) -> tuple[np.ndarray, np.ndarray]:
        """有限差分近似 IMU：机体系角速度 + 比力（含重力）。"""
        p0 = self.pose_at(t - dt)
        p1 = self.pose_at(t)
        dR = p0.R.T @ p1.R
        ang = np.arccos(np.clip((np.trace(dR) - 1) / 2, -1, 1))
        if ang < 1e-9:
            omega = np.zeros(3)
        else:
            axis = np.array([dR[2, 1] - dR[1, 2], dR[0, 2] - dR[2, 0], dR[1, 0] - dR[0, 1]])
            omega = axis / (2 * np.sin(ang)) * ang / dt
        accel = p1.R.T @ np.array([0.0, 0.0, 9.81])
        return omega, accel
