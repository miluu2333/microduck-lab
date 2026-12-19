"""独立批量视觉：torch 全向量化渲染 + 取线 + 方向估计（512–1024 环境）。

和 `vision.py` 的关系：**独立实现**，共享同一套约定（左正、obs[48:51]、单元与符号），
但整条链路是张量化的：
  * `FastCamera.render`   —— 平地面闭式求交 + `steps` 次定点修正高度场，
                             取代"77 个距离步的逐像素循环"；
  * `FastCamera.detect`   —— 累积扫描 (cummax/cummin) 一次求出每行的白段边界，
                             每行只做一次 `argmin` 选段；
  * `FastCamera.estimate` —— 带掩码的批量 3×3 最小二乘（含 2 次弧长重参数化），
                             横偏/切线/曲率/预瞄方位角全部闭式；
  * `FastSensor`          —— 张量环形缓冲实现 0–4 帧延迟、丢线撤推进、逐环境 reset。

**没有任何 `.item()` / `float(tensor)` / `.cpu()` / `.numpy()`**：整条链路不产生
CPU 同步；唯一的同步点是调用方自己在日志里取数。真值（位姿）只进 `render`，
`detect/estimate` 只吃图像张量。

内存：单帧需要约 `N*H*W*4B * ~12` 的临时量。160x120 时 256 环境≈1.2 GB，
1024 环境建议 `FastCamera(80, 60)`（≈300 MB）或给 `render/detect` 传 `chunk=`.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch

W, H = 160, 120
HFOV_DEG = 68.0
MOUNT_PITCH_DEG = 14.0
CAM_HEIGHT_M = 0.18
LOOKAHEAD = 0.58
RING_LOOKAHEAD = 0.48
PREVIEW_M = 0.6
RANGE_NEAR_M = 0.09
RANGE_FAR_M = 1.62
MIN_RUN_PX = 7
MIN_ROWS = 3
LOST_LIMIT = 3
SMOOTH = 0.6
WIDE_RATIO = 0.80
WIDTH_TOL = 0.40
NEAR_SUPPORT_M = 0.55
EXTRAP_CAP = 0.25
UNSUPPORTED_TANGENT = 0.45
TANGENT_SIGMA = 0.20
OFFSET_SIGMA = 0.05
MIN_CONFIDENCE = 0.15
BEARING_CLIP = 0.5
MAX_CURVATURE = 4.0
RING_ENTER = 4
RING_EXIT = 6


def wrap(a: torch.Tensor) -> torch.Tensor:
    return torch.atan2(torch.sin(a), torch.cos(a))


def _vec(value, n: int, device, dtype, default: float = 0.0) -> torch.Tensor:
    """标量/长度 1/长度 N -> [N] 张量。"""
    if value is None:
        return torch.full((n,), float(default), device=device, dtype=dtype)
    t = torch.as_tensor(value, device=device, dtype=dtype).reshape(-1)
    return t if t.numel() == n else t.expand(n)


class TorchWorld:
    """张量化道路。两种形态：栅格（真实 Unity 赛道）与解析走廊（测试/回退）。"""

    def __init__(self, road=None, height=None, origin=(0.0, 0.0), step: float = 0.01,
                 *, curvature: float = 0.0, half_width: float = 0.2, ramp_deg: float = 0.0,
                 device=None, dtype=torch.float32):
        self.device = device
        self.dtype = dtype
        self.analytic = road is None
        self.curvature = float(curvature)
        self.half_width = float(half_width)
        self.ramp = math.tan(math.radians(float(ramp_deg)))
        self.step = float(step)
        self.origin = torch.as_tensor(origin, device=device, dtype=dtype).reshape(2)
        self.route = None
        if self.analytic:
            self.road = None
            self.height = None
            self.nx = self.ny = 0
        else:
            self.road = road.to(device=device).bool()
            self.height = height.to(device=device, dtype=dtype)
            if self.road.ndim != 2 or self.road.shape != self.height.shape:
                raise ValueError(f"road {tuple(self.road.shape)} / height "
                                 f"{tuple(self.height.shape)} 形状不一致")
            self.ny, self.nx = self.road.shape

    # -- 构造 ------------------------------------------------------------
    @classmethod
    def from_npz(cls, path, *, device=None, dtype=torch.float32,
                 route_on_device: bool = True) -> "TorchWorld":
        """从 `unity_track0_lap.npz` 载入（一次性 H2D 拷贝，之后不再碰 CPU）。"""
        with np.load(str(path), allow_pickle=False) as src:
            data = {k: src[k] for k in src.files}
        world = cls(torch.as_tensor(np.asarray(data["road"]).astype(bool), device=device),
                    torch.as_tensor(np.asarray(data["height"], dtype=np.float32),
                                    device=device),
                    origin=np.asarray(data.get("origin", (0.0, 0.0)), dtype=np.float32),
                    step=float(np.asarray(data.get("step", 0.01)).reshape(-1)[0]),
                    device=device, dtype=dtype)
        route = data.get("route")
        if route is not None:
            keep = torch.as_tensor(np.asarray(route, dtype=np.float32), device=device)
            world.route = keep if route_on_device else keep.cpu()
            world.route = world.route.to(dtype=dtype)
        return world

    @classmethod
    def analytic_road(cls, curvature: float = 0.0, half_width: float = 0.2,
                      ramp_deg: float = 0.0, *, device=None, dtype=torch.float32) -> "TorchWorld":
        return cls(None, None, curvature=curvature, half_width=half_width,
                   ramp_deg=ramp_deg, device=device, dtype=dtype)

    # -- 几何 ------------------------------------------------------------
    def offset(self, x, y):
        """横向偏差，左正（与 `../vision.py:offset` 同式）。"""
        k = self.curvature
        if k == 0.0:
            return y
        r = 1.0 / k
        return (abs(r) - torch.hypot(x, y - r)) * math.copysign(1.0, r)

    def height_at(self, x, y):
        if self.analytic:
            return x * self.ramp
        i = torch.round((x - self.origin[0]) / self.step).long().clamp(0, self.nx - 1)
        j = torch.round((y - self.origin[1]) / self.step).long().clamp(0, self.ny - 1)
        return self.height[j, i]

    def sample(self, x, y):
        """-> (valid, height, road)，与 x 同形状。栅格用 rint 最近邻（同 evaluate_track_camera）。"""
        if self.analytic:
            road = self.offset(x, y).abs() < self.half_width
            height = x * self.ramp
            return torch.isfinite(x) & torch.isfinite(y), height, road
        i = torch.round((x - self.origin[0]) / self.step).long()
        j = torch.round((y - self.origin[1]) / self.step).long()
        valid = (i >= 0) & (j >= 0) & (i < self.nx) & (j < self.ny)
        flat = (j.clamp(0, self.ny - 1) * self.nx + i.clamp(0, self.nx - 1)).reshape(-1)
        height = self.height.reshape(-1).gather(0, flat).reshape(x.shape)
        road = self.road.reshape(-1).gather(0, flat).reshape(x.shape) & valid
        return valid, height, road
def _cut(value, lo: int, hi: int, n: int, device, dtype):
    """批量切片时把逐环境量也切一刀（标量 / [k] 常量原样返回）。"""
    if value is None:
        return None
    t = torch.as_tensor(value, device=device, dtype=dtype)
    if t.numel() == 1 or t.ndim == 0:
        return t
    return t[lo:hi] if t.shape[0] == n else t


class FastCamera:
    """张量化针孔相机：`down=sin p+cos p*v/f`、`fwd=cos p-sin p*v/f`、`left=-u/f`。"""

    def __init__(self, width: int = W, height: int = H, hfov_deg: float = HFOV_DEG,
                 pitch_deg: float = MOUNT_PITCH_DEG, height_m: float = CAM_HEIGHT_M,
                 *, device=None, dtype=torch.float32):
        self.width, self.height = int(width), int(height)
        self.focal = self.width / (2.0 * math.tan(math.radians(hfov_deg) / 2.0))
        self.pitch = math.radians(pitch_deg)
        self.height_m = float(height_m)
        self.device = device
        self.dtype = dtype
        u = torch.arange(self.width, device=device, dtype=dtype) - (self.width - 1) / 2.0
        v = torch.arange(self.height, device=device, dtype=dtype) - (self.height - 1) / 2.0
        self._u = u.view(1, -1)                    # [1,W]
        self._v = v.view(-1, 1)                    # [H,1]
        self.middle = (self.width - 1) / 2.0
        self.first = int(round((self.height - 1) * 0.38))
        self.last = int(round((self.height - 1) * 0.92))
        self.rows = torch.arange(self.first, self.last, device=device, dtype=dtype)

    # -- 设备 ------------------------------------------------------------
    def to_device(self, device):
        """把缓存的行/列网格搬到目标设备（只在设备不一致时发生一次）。"""
        if self._u.device != device:
            self._u = self._u.to(device)
            self._v = self._v.to(device)
            self.rows = self.rows.to(device)

    # -- 相机外参 --------------------------------------------------------
    def _poses(self, poses, head_yaw, head_pitch, trunk_pitch, mount, device, dtype):
        poses = poses.reshape(-1, 3)
        n = poses.shape[0]
        x, y, yaw = poses[:, 0], poses[:, 1], poses[:, 2]
        hy = _vec(head_yaw, n, device, dtype)
        hp = _vec(head_pitch, n, device, dtype)
        tp = _vec(trunk_pitch, n, device, dtype)
        if mount is None:
            mf = torch.zeros(n, device=device, dtype=dtype)
            ml = torch.zeros(n, device=device, dtype=dtype)
        else:
            m = torch.as_tensor(mount, device=device, dtype=dtype).reshape(-1, 2)
            mf = m[0, 0].expand(n) if m.shape[0] == 1 else m[:, 0]
            ml = m[0, 1].expand(n) if m.shape[0] == 1 else m[:, 1]
        cam_yaw = yaw + hy
        ch, sh = torch.cos(hy), torch.sin(hy)
        cam_x = x + ch * mf - sh * ml                     # 相机随头部偏航的支架
        cam_y = y + sh * mf + ch * ml
        return x, y, cam_x, cam_y, cam_yaw, self.pitch + hp + tp

    def _rays(self, pitch):
        """总俯角 [N] -> (down, fwd, left) 三个 [N,H,W] 分量（横向与俯仰解耦）。"""
        p = pitch.reshape(-1, 1, 1)
        c, s = torch.cos(p), torch.sin(p)
        v = self._v.unsqueeze(0)
        down = s + c * v / self.focal
        fwd = c - s * v / self.focal
        left = -self._u.unsqueeze(0) / self.focal
        return down, fwd, left

    # -- 渲染（真值只进这里）---------------------------------------------
    def render(self, world, poses, *, head_yaw=None, head_pitch=None, trunk_pitch=None,
               mount=None, ground_z=None, gain: float = 1.0, offset: float = 0.0,
               steps: int = 3, chunk: int | None = None) -> torch.Tensor:
        """位姿 [N,3] -> 灰度图 uint8 [N,H,W]。

        平地面闭式求交 + `steps` 次定点修正高度场：`d = (cam_z - h(x(d),y(d)))/down`。
        15° 坡上 3 次迭代与 77 步步进差 < 1 cm（见 README）；不需要逐像素/逐距离循环。
        """
        poses = poses.reshape(-1, 3)
        n = poses.shape[0]
        dev, dt = poses.device, (self.dtype or poses.dtype)
        if chunk and n > int(chunk):
            parts = []
            for lo in range(0, n, int(chunk)):
                hi = min(n, lo + int(chunk))
                parts.append(self.render(
                    world, poses[lo:hi],
                    head_yaw=_cut(head_yaw, lo, hi, n, dev, dt),
                    head_pitch=_cut(head_pitch, lo, hi, n, dev, dt),
                    trunk_pitch=_cut(trunk_pitch, lo, hi, n, dev, dt),
                    mount=_cut(mount, lo, hi, n, dev, dt),
                    ground_z=_cut(ground_z, lo, hi, n, dev, dt),
                    gain=gain, offset=offset, steps=steps))
            return torch.cat(parts, dim=0)
        self.to_device(dev)
        _, _, cam_x, cam_y, cam_yaw, pitch = self._poses(
            poses, head_yaw, head_pitch, trunk_pitch, mount, dev, dt)
        down, fwd, left = self._rays(pitch)
        c3 = torch.cos(cam_yaw).view(-1, 1, 1)
        s3 = torch.sin(cam_yaw).view(-1, 1, 1)
        dx = fwd * c3 - left * s3
        dy = fwd * s3 + left * c3
        base_z = (world.height_at(cam_x, cam_y) if ground_z is None
                  else _vec(ground_z, n, dev, dt)) + self.height_m
        z0 = base_z.view(-1, 1, 1)
        bx = cam_x.view(-1, 1, 1)
        by = cam_y.view(-1, 1, 1)
        wd = down.clamp_min(1e-3)
        d = z0 / wd
        for _ in range(max(1, int(steps))):
            _, hh, _ = world.sample(bx + dx * d, by + dy * d)
            d = (z0 - hh) / wd
        inside, height, road = world.sample(bx + dx * d, by + dy * d)
        resid = (z0 - wd * d) - height
        # 与 numpy 版同一套距离窗口：作用在"1/垂直"参数 d 上（不是水平距离）
        valid = (down > 0.01) & (d >= RANGE_NEAR_M) & (d <= RANGE_FAR_M)
        road_px = inside & (resid.abs() <= 0.05) & valid & road
        img = road_px.to(dt) * 210.0 + 25.0
        if gain != 1.0:
            img = img * float(gain)
        if offset != 0.0:
            img = img + float(offset)
        return img.clamp(0.0, 255.0).round().to(torch.uint8)
    # -- 取线（全张量：累积扫描求白段 + 每行一次 argmin）------------------
    def scan(self, img, *, min_run: int = MIN_RUN_PX):
        """灰度 [N,H,W] -> 每行每个像素所在白段的 (中心, 宽度) 及"是否为可用内段"。

        一次 `cummax/cummin` 就得到全部白段边界（向左右找最近的暗像素），
        没有逐像素/逐行 Python 循环。
        """
        n, h, w = img.shape
        band = img[:, self.first:self.last, :]
        if band.dtype != self.dtype:
            band = band.to(self.dtype)
        flat = band.reshape(n, -1)
        k = flat.shape[1]
        srt, _ = torch.sort(flat, dim=1)
        dark = srt[:, k // 10]
        light = srt[:, min(k - 1, (k * 97) // 100)]
        cutoff = (dark + light) * 0.5
        contrast = (light - dark) >= 24.0
        lit = band >= cutoff.view(-1, 1, 1)
        idx = torch.arange(w, device=band.device, dtype=self.dtype).view(1, 1, w)
        idx_b = idx.expand_as(lit)
        left_dark = torch.cummax(torch.where(lit, torch.full_like(idx_b, -1.0), idx_b),
                                 dim=2).values
        right_dark = torch.cummin(
            torch.where(lit, torch.full_like(idx_b, float(w)), idx_b).flip(2),
            dim=2).values.flip(2)
        lo = left_dark + 1.0
        hi = right_dark - 1.0
        width = hi - lo + 1.0
        inner = lit & (lo > 0.0) & (hi < w - 1) & (width >= float(min_run))
        center = (lo + hi) * 0.5
        return dict(inner=inner, center=center, width=width, contrast=contrast)

    def detect(self, img, *, lookahead: float = LOOKAHEAD, min_run: int = MIN_RUN_PX,
               prior=None):
        """灰度 [N,H,W] -> 逐行车道读数（张量字典）。

        `prior`：上一帧选中的车道中心（像素列），岔口处靠它保持同一侧。
        返回的 `rows` 是全环境共享的行坐标（行网格与 env 无关），其余是 [N,R]。
        """
        n, h, w = img.shape
        dev, dt = img.device, self.dtype
        self.to_device(dev)
        s = self.scan(img, min_run=min_run)
        inner, center, width = s["inner"], s["center"], s["width"]
        mid = (w - 1) / 2.0
        prior_t = (torch.full((n,), mid, device=dev, dtype=dt) if prior is None
                   else _vec(prior, n, dev, dt, mid))
        inf = torch.full_like(center, float("inf"))
        score = torch.where(inner, (center - prior_t.view(-1, 1, 1)).abs(), inf)
        best, j = score.min(dim=2)                       # [N,R]
        ok = torch.isfinite(best)
        g = j.unsqueeze(2)
        center_sel = center.gather(2, g).squeeze(2)
        width_sel = width.gather(2, g).squeeze(2)
        # 两条以上互不相连的白带 = 岔口/环岛：统计"内段起点"个数
        start = inner & ~torch.cat(
            [torch.zeros_like(inner[:, :, :1]), inner[:, :, :-1]], dim=2)
        fork = (start.sum(dim=2) >= 2).any(dim=1)
        n_rows = ok.sum(dim=1)
        wide_rows = (~ok).sum(dim=1)
        # 近端（行号最大）/远端（行号最小）的可读段宽度：透视是否收敛
        r = torch.arange(ok.shape[1], device=dev, dtype=dt).view(1, -1)
        near_idx = torch.where(ok, r, torch.full_like(r, -1.0)).max(dim=1).values.long()
        far_idx = torch.where(ok, r, torch.full_like(r, float(r.shape[1]))).min(dim=1).values.long()
        any_ok = ok.any(dim=1)
        cl = near_idx.clamp_min(0)
        cf = far_idx.clamp(0, ok.shape[1] - 1)
        near_width = width_sel.gather(1, cl.unsqueeze(1)).squeeze(1)
        far_width = width_sel.gather(1, cf.unsqueeze(1)).squeeze(1)
        ratio = far_width / near_width.clamp_min(1.0)
        wide = any_ok & ((n_rows < 4) | (ratio > WIDE_RATIO))
        # 下一帧先验：岔口用预瞄行（选定车道），否则用最近行（扫描起点）
        near_center = center_sel.gather(1, cl.unsqueeze(1)).squeeze(1)
        look_row = (self.height - 1) * float(lookahead)
        sc = torch.where(ok, (self.rows.view(1, -1) - look_row).abs(),
                         torch.full_like(center_sel, float("inf")))
        jl = sc.argmin(dim=1).unsqueeze(1)
        ahead_center = center_sel.gather(1, jl).squeeze(1)
        prior_out = torch.where(fork, ahead_center, near_center)
        return dict(rows=self.rows, center=center_sel, width=width_sel, ok=ok,
                    n_rows=n_rows, wide_rows=wide_rows, fork=fork, valid=n_rows >= MIN_ROWS,
                    near_width=near_width, far_width=far_width, wide=wide,
                    prior_out=prior_out, contrast=s["contrast"], lookahead=lookahead)
    # -- 方向估计（只吃读数）---------------------------------------------
    @staticmethod
    def _wls(ones, xs, ys, w):
        """批量加权最小二乘 Y ~ [1, x, x^2]：返回 (coef [N,3], resid [N], M [N,3,3])。"""
        A = torch.stack([ones, xs, xs * xs], dim=2)          # [N,R,3]
        Aw = A * w.unsqueeze(2)
        M = torch.einsum("nrp,nrq->npq", Aw, A)
        M = M + 1e-9 * torch.eye(3, device=M.device, dtype=M.dtype)
        rhs = torch.einsum("nrp,nr->np", Aw, ys)
        coef = torch.linalg.solve(M, rhs)
        fit = (A * coef.unsqueeze(1)).sum(dim=2)
        r = ys - fit
        sw = w.sum(dim=1).clamp_min(1.0)
        resid = ((w * r * r).sum(dim=1) / sw).clamp_min(0.0).sqrt()
        return coef, resid, M

    @staticmethod
    def _kappa(coef):
        b = coef[:, 1]
        return 2.0 * coef[:, 2] / (1.0 + b * b).pow(1.5)

    def estimate(self, det, *, head_yaw=None, head_pitch=None, trunk_pitch=None,
                 mount=None, preview_m: float = PREVIEW_M):
        """逐行读数 -> 方向量（张量字典）。**不接受位姿**，与 numpy 版同一套防护。"""
        rows_shared, center_sel, width_sel = det["rows"], det["center"], det["width"]
        ok = det["ok"]
        n = center_sel.shape[0]
        dev, dt = center_sel.device, self.dtype
        hy = _vec(head_yaw, n, dev, dt)
        hp = _vec(head_pitch, n, dev, dt)
        tp = _vec(trunk_pitch, n, dev, dt)
        if mount is None:
            mf = torch.zeros(n, device=dev, dtype=dt)
            ml = torch.zeros(n, device=dev, dtype=dt)
        else:
            m = torch.as_tensor(mount, device=dev, dtype=dt).reshape(-1, 2)
            mf = m[0, 0].expand(n) if m.shape[0] == 1 else m[:, 0]
            ml = m[0, 1].expand(n) if m.shape[0] == 1 else m[:, 1]
        p = (self.pitch + hp + tp).view(-1, 1)
        c, s = torch.cos(p), torch.sin(p)
        v = rows_shared.view(1, -1) - (self.height - 1) / 2.0
        down = s + c * v / self.focal
        good = ok & (down > 1e-6)
        dist = self.height_m / down.clamp_min(1e-6)
        u = center_sel - self.middle
        fwd = (c - s * v / self.focal) * dist + mf.view(-1, 1)
        left = (-u / self.focal) * dist + ml.view(-1, 1)
        ch, sh = torch.cos(hy).view(-1, 1), torch.sin(hy).view(-1, 1)
        X = ch * fwd - sh * left
        Y = sh * fwd + ch * left
        width_m = width_sel * dist / self.focal
        # --- 1) 透视一致性：每行米宽应恒定（单边/合并行会偏很多）
        nan = torch.full_like(width_m, float("nan"))
        wmed = torch.nanmedian(torch.where(good, width_m, nan), dim=1).values
        wmed = torch.where(torch.isfinite(wmed) & (wmed > 0), wmed, torch.ones_like(wmed))
        keep = good & ((width_m / wmed.view(-1, 1) - 1.0).abs() <= WIDTH_TOL)
        keep = torch.where(keep.sum(dim=1, keepdim=True) >= MIN_ROWS, keep, good)
        # --- 2) 近场支撑
        inf = torch.full_like(X, float("inf"))
        near = torch.where(keep, X, inf).amin(dim=1)
        near = torch.where(torch.isfinite(near), near, torch.zeros_like(near))
        # --- 3) 批量 WLS + 2 次弧长重参数化
        ones = torch.ones_like(X)
        wgt = keep.to(dt)
        coef, resid, M = self._wls(ones, X, Y, wgt)
        kappa = self._kappa(coef)
        for _ in range(2):
            arc = X + kappa.view(-1, 1) ** 2 * X ** 3 / 6.0
            coef, resid, M = self._wls(ones, arc, Y, wgt)
            kappa = self._kappa(coef)
        offset = -coef[:, 0]
        tangent = torch.atan(coef[:, 1])
        # --- 4) 外推限幅：|kappa * X_min| <= EXTRAP_CAP
        lim = EXTRAP_CAP / near.clamp_min(1e-3)
        kappa = kappa.sign() * kappa.abs().clamp_max(lim)
        # --- 5) 预瞄方位角（近场测量值，永不外推）
        look_row = (self.height - 1) * float(det["lookahead"])
        score_p = torch.where(keep, (rows_shared.view(1, -1) - look_row).abs(), inf)
        jp = score_p.argmin(dim=1)
        gp = jp.unsqueeze(1)
        Xp = X.gather(1, gp).squeeze(1)
        Yp = Y.gather(1, gp).squeeze(1)
        bearing = torch.atan2(Yp, Xp)
        return self._guard(det, dict(bearing=bearing, tangent=tangent, offset=offset,
                                     kappa=kappa, width=wmed, near=near, resid=resid,
                                     M=M, keep=keep, good=good, preview_m=preview_m))
    def _guard(self, det, st):
        """协方差不确定性 + "远场大切线"判定 -> [N] 张量输出（含 fallback 语义）。"""
        keep, good = st["keep"], st["good"]
        n = keep.shape[0]
        dev, dt = keep.device, self.dtype
        inv_m = torch.linalg.inv(st["M"])
        cov = inv_m * (st["resid"] ** 2).view(-1, 1, 1)
        sigma_a = cov[:, 0, 0].clamp_min(0.0).sqrt()
        sigma_b = cov[:, 1, 1].clamp_min(0.0).sqrt()
        conf = (det["n_rows"].to(dt) / 8.0).clamp(max=1.0)
        conf = conf * (1.0 / (1.0 + (st["resid"] / 0.02) ** 2))
        conf = torch.where(det["fork"], conf * 0.5, conf)
        conf = torch.where(st["near"] > NEAR_SUPPORT_M, conf * 0.6, conf)
        tangent, bearing = st["tangent"], st["bearing"]
        offset = st["offset"].clamp(-1.0, 1.0)
        unsupported = (tangent.abs() > UNSUPPORTED_TANGENT) & (st["near"] > NEAR_SUPPORT_M)
        fallback = ((sigma_b > TANGENT_SIGMA) | (sigma_a > OFFSET_SIGMA)
                    | (st["offset"].abs() > 1.0) | unsupported
                    | (conf < MIN_CONFIDENCE)
                    | ~torch.isfinite(tangent) | ~torch.isfinite(offset))
        has = good.any(dim=1)
        fallback = fallback & has
        # 信不过切线时只报近场方位角（与 numpy 版同一语义）
        tangent_out = torch.where(fallback, wrap(bearing + torch.atan2(offset, st["preview_m"])),
                                  tangent)
        error = torch.where(fallback, wrap(bearing),
                            wrap(tangent - torch.atan2(offset, st["preview_m"])))
        conf = torch.where(fallback, conf * 0.4, conf)
        valid = det["valid"] & has
        zero = torch.zeros(n, device=dev, dtype=dt)
        return dict(
            valid=valid,
            error=torch.where(valid, error, zero),
            bearing=torch.where(valid, bearing, zero).clamp(-BEARING_CLIP, BEARING_CLIP),
            tangent=torch.where(valid, tangent_out, zero),
            offset=torch.where(valid, offset, zero),
            curvature=torch.where(valid, st["kappa"], zero),
            width=st["width"],
            confidence=torch.where(valid, conf, zero),
            near_support=torch.where(valid, st["near"], zero),
            n_rows=det["n_rows"],
            dropped=good.sum(dim=1) - keep.sum(dim=1),
            fallback=fallback & valid,
            wide=det["wide"],
            fork=det["fork"],
            prior_out=det["prior_out"],
            ok=det["ok"],
        )
def _sel(value, idx, n: int, device, dtype):
    """按 idx 取逐环境量的子集（标量 / [k] 常量原样返回，便于广播）。"""
    if value is None:
        return None
    t = torch.as_tensor(value, device=device, dtype=dtype)
    if t.ndim == 0 or t.numel() == 1:
        return t
    return t.index_select(0, idx) if t.shape[0] == n else t


class FastSensor:
    """批量视觉传感器：0–4 帧延迟、连续丢帧撤推进、逐环境 reset。全张量，无 CPU 同步。"""

    FIELDS = 7      # valid, error, bearing, offset, tangent, curvature, confidence

    def __init__(self, world, n: int, camera: FastCamera | None = None, *,
                 latency_range=(0, 4), seed: int = 0, smoothing: float = SMOOTH,
                 lost_limit: int = LOST_LIMIT, preview_m: float = PREVIEW_M,
                 device=None, dtype=torch.float32):
        self.world = world
        self.camera = camera or FastCamera(device=device, dtype=dtype)
        self.n = int(n)
        self.device = device if device is not None else self.camera.device
        self.dtype = dtype
        self.latency_range = (int(latency_range[0]), int(latency_range[1]))
        self.lost_limit = int(lost_limit)
        self.smoothing = float(smoothing)
        self.preview_m = float(preview_m)
        self.lookahead = LOOKAHEAD
        self.L = max(1, self.latency_range[1]) + 1
        self.buf = torch.zeros((self.L, self.n, self.FIELDS),
                               device=self.device, dtype=dtype)
        self.filled = torch.zeros(self.n, dtype=torch.long, device=self.device)
        self.cursor = 0
        self._gen = torch.Generator(self.device if self.device is not None else "cpu")
        self._gen.manual_seed(int(seed))
        self.latency = self._draw(self.n)
        self.prior = torch.full((self.n,), -1.0, device=self.device, dtype=dtype)
        self.lost = torch.zeros(self.n, dtype=torch.long, device=self.device)
        self.dead = torch.zeros(self.n, dtype=torch.bool, device=self.device)
        self.filtered = torch.zeros(self.n, device=self.device, dtype=dtype)
        self.valid = torch.zeros(self.n, dtype=torch.bool, device=self.device)
        self.wide = torch.zeros(self.n, dtype=torch.bool, device=self.device)
        self.fork = torch.zeros(self.n, dtype=torch.bool, device=self.device)
        self.command = torch.zeros((self.n, 3), device=self.device, dtype=dtype)
        for key in self._keys():
            setattr(self, "last_" + key, torch.zeros(self.n, device=self.device, dtype=dtype))

    @staticmethod
    def _keys():
        return ("error", "bearing", "offset", "tangent", "curvature", "confidence")

    def _draw(self, count: int) -> torch.Tensor:
        lo, hi = self.latency_range
        if hi <= 0 or count <= 0:
            return torch.zeros(max(count, 0), dtype=torch.long, device=self.device)
        return torch.randint(lo, hi + 1, (int(count),), generator=self._gen,
                             device=self.device)

    def reset(self, env_ids=None) -> None:
        """只重建指定环境（`env_ids=None` 为全部）；其余环境状态不动。"""
        dev = self.device
        ids = (torch.arange(self.n, device=dev) if env_ids is None
               else torch.as_tensor(env_ids, device=dev).reshape(-1).long())
        self.buf[:, ids] = 0.0
        self.filled.index_fill_(0, ids, 0)
        self.lost.index_fill_(0, ids, 0)
        self.dead.index_fill_(0, ids, False)
        self.filtered.index_fill_(0, ids, 0.0)
        self.prior.index_fill_(0, ids, -1.0)
        self.valid.index_fill_(0, ids, False)
        self.wide.index_fill_(0, ids, False)
        self.fork.index_fill_(0, ids, False)
        self.command.index_fill_(0, ids, 0.0)
        for key in self._keys():
            getattr(self, "last_" + key).index_fill_(0, ids, 0.0)
        self.latency.index_copy_(0, ids, self._draw(ids.numel()))
    # -- 主循环 ----------------------------------------------------------
    def step(self, poses, *, sense_mask=None, push=None, head_yaw=None, head_pitch=None,
             trunk_pitch=None, mount=None, dt: float = 0.04) -> dict:
        """`poses` [N,3] 只用于渲染；返回 obs[48:51] 与全部诊断量（全是张量）。

        `sense_mask` 为 False 的环境本帧不渲染、不写缓冲，输出保持上一帧。
        `dt` 只为与其它模块签名对齐（滤波用逐帧权重，不按 dt 积分）。
        """
        poses = poses.reshape(-1, 3)
        dev, dt_ = poses.device, self.dtype
        n = self.n
        if poses.shape[0] != n:
            raise ValueError(f"poses {poses.shape[0]} != n {n}")
        idx = (torch.arange(n, device=dev) if sense_mask is None
               else torch.as_tensor(sense_mask, device=dev, dtype=torch.bool)
               .nonzero().flatten())
        if idx.numel():
            hy = _sel(head_yaw, idx, n, dev, dt_)
            hp = _sel(head_pitch, idx, n, dev, dt_)
            tp = _sel(trunk_pitch, idx, n, dev, dt_)
            mt = _sel(mount, idx, n, dev, dt_)
            img = self.camera.render(self.world, poses.index_select(0, idx),
                                     head_yaw=hy, head_pitch=hp, trunk_pitch=tp, mount=mt)
            det = self.camera.detect(img, lookahead=self.lookahead,
                                     prior=self.prior.index_select(0, idx))
            est = self.camera.estimate(det, head_yaw=hy, head_pitch=hp, trunk_pitch=tp,
                                       mount=mt, preview_m=self.preview_m)
            vals = torch.stack([est["valid"].to(dt_), est["error"], est["bearing"],
                                est["offset"], est["tangent"], est["curvature"],
                                est["confidence"]], dim=1)
            self.buf[self.cursor].index_copy_(0, idx, vals)
            filled = self.filled.index_select(0, idx) + 1
            self.filled.index_copy_(0, idx, filled.clamp_max(self.L - 1))
            self.prior.index_copy_(0, idx, torch.where(
                est["valid"], est["prior_out"], self.prior.index_select(0, idx)))
            self.cursor = (self.cursor + 1) % self.L
            lag = torch.minimum(self.latency.index_select(0, idx),
                                filled - 1).clamp_min(0)
            out = self.buf[(self.cursor - 1 - lag).remainder(self.L), idx]
            got = out[:, 0] > 0.5
            prev_lost = self.lost.index_select(0, idx)
            self.lost.index_copy_(0, idx, torch.where(got, torch.zeros_like(prev_lost),
                                                     prev_lost + 1))
            prev_f = self.filtered.index_select(0, idx)
            self.filtered.index_copy_(0, idx, torch.where(
                got, self.smoothing * prev_f + (1.0 - self.smoothing) * out[:, 1], prev_f))
            self.valid.index_copy_(0, idx, got)
            self.wide.index_copy_(0, idx, est["wide"])
            self.fork.index_copy_(0, idx, est["fork"])
            for col, key in enumerate(self._keys(), start=1):
                getattr(self, "last_" + key).index_copy_(0, idx, out[:, col])
        zeros = torch.zeros(n, device=dev, dtype=dt_)
        self.dead = self.lost >= self.lost_limit
        error = torch.where(self.dead, zeros, self.filtered)
        push_t = zeros if push is None else _vec(push, n, dev, dt_)
        push_out = torch.where(self.dead, zeros, push_t).clamp(-0.6, 0.6)
        cmd = torch.stack([push_out, zeros,
                           wrap(error).clamp(-BEARING_CLIP, BEARING_CLIP)], dim=1)
        self.command = cmd
        return dict(error=cmd[:, 2], push=cmd[:, 0], command=cmd,
                    bearing=self.last_bearing, offset=self.last_offset,
                    tangent=self.last_tangent, curvature=self.last_curvature,
                    confidence=self.last_confidence, valid=self.valid,
                    wide=self.wide, fork=self.fork, lost=self.lost, dead=self.dead)


def load_world(path=None, *, device=None, dtype=torch.float32) -> TorchWorld:
    """真实赛道栅格优先（同 `vision.find_asset` 的搜索），缺失时退回解析直道。"""
    import os
    candidates = []
    if path is not None:
        candidates.append(Path(path))
    else:
        env = os.environ.get("ROLLER_TRACK_ASSET")
        if env:
            candidates.append(Path(env))
        here = Path(__file__).resolve().parent
        for depth in range(1, 6):
            try:
                base = here.parents[depth - 1]
            except IndexError:
                break
            candidates.append(base / "unity_track" / "unity_track0_lap.npz")
    for cand in candidates:
        try:
            if cand.is_file():
                return TorchWorld.from_npz(cand, device=device, dtype=dtype)
        except OSError:
            continue
    return TorchWorld.analytic_road(0.0, device=device, dtype=dtype)


def describe() -> dict:
    return dict(image=[W, H], hfov_deg=HFOV_DEG, pitch_deg=MOUNT_PITCH_DEG,
                cam_height_m=CAM_HEIGHT_M, lookahead=LOOKAHEAD,
                range_m=[RANGE_NEAR_M, RANGE_FAR_M], lost_limit=LOST_LIMIT,
                smoothing=SMOOTH, sense_hz=25.0, preview_m=PREVIEW_M,
                vectorized="torch, no per-pixel loop, no CPU sync",
                render="flat-plane closed form + 3 fixed-point heightfield steps",
                verified=False)


__all__ = ["W", "H", "TorchWorld", "FastCamera", "FastSensor", "load_world",
           "describe", "wrap", "LOOKAHEAD", "RING_LOOKAHEAD", "PREVIEW_M",
           "LOST_LIMIT", "SMOOTH", "NEAR_SUPPORT_M", "EXTRAP_CAP", "WIDTH_TOL"]
# ===ENDFILE===






