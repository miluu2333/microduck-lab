"""2D 占据栅格：深度 → 射线投射（log-odds）。

鸭子只有一个前向深度传感器（ToF 100×100，约 60° 视场），没有旋转雷达。
这里把每一条深度射线投影到地面平面上做 2D 投射：打到的点记 occupied，
沿途记 free。等价于"用一帧深度当几万条短激光"。

局限（写在这里免得以后被误读）
* 只能看见视场内的东西，背后靠不走过的路径保持 unknown；
* 头会动，俯仰角大时地面点会被误当障碍——所以只接受 |z| 在 [0.08, 2.25] 的点；
* 没有回环检测，长走廊会累积旋转误差（3D 点云也一样）。
"""

from __future__ import annotations

import numpy as np

from .types import Intrinsics, Pose


class OccupancyGrid:
    def __init__(self, bounds=(0.0, 0.0, 6.0, 5.0), res: float = 0.05,
                 l_hit: float = 1.0, l_miss: float = -0.25,
                 l_clip: float = 4.0):
        self.x0, self.y0, self.x1, self.y1 = bounds
        self.res = res
        self.w = int(np.ceil((self.x1 - self.x0) / res))
        self.h = int(np.ceil((self.y1 - self.y0) / res))
        self.L = np.zeros((self.h, self.w), dtype=np.float32)
        self.l_hit = l_hit
        self.l_miss = l_miss
        self.l_clip = l_clip
        self.n_updates = 0

    # ------------------------------------------------------------------ #
    def update(self, depth_m: np.ndarray, intr: Intrinsics, pose: Pose,
               stride: int = 2, max_range: float = 4.0,
               z_min: float = 0.08, z_max: float = 2.25) -> int:
        """一帧深度更新栅格，返回打到的障碍点数。"""
        d = depth_m[::stride, ::stride].astype(np.float32)
        u = ((np.arange(0, intr.w, stride, dtype=np.float32) - intr.cx) / intr.fx)
        v = ((np.arange(0, intr.h, stride, dtype=np.float32) - intr.cy) / intr.fy)
        uu, vv = np.meshgrid(u, v)
        valid = np.isfinite(d) & (d > 0.15) & (d < max_range)
        if not np.any(valid):
            return 0
        pc = np.stack([uu[valid] * d[valid], vv[valid] * d[valid], d[valid]], axis=1)
        pw = pc @ pose.R.T + pose.t
        return self.add_points(pw, pose.t[0], pose.t[1], z_min, z_max)

    def add_points(self, pw: np.ndarray, ox: float, oy: float,
                   z_min: float = 0.08, z_max: float = 2.25) -> int:
        """直接用世界点云做一次 2D 投射（回环后重建地图时走这条路）。"""
        if len(pw) == 0:
            return 0
        ex, ey = pw[:, 0], pw[:, 1]
        seg = np.hypot(ex - ox, ey - oy)
        step = self.res * 0.75
        n_steps = int(np.clip(np.ceil(seg.max() / step) + 1, 3, 200))

        ts = np.linspace(0.0, 1.0, n_steps, dtype=np.float32)
        xs = ox + (ex - ox)[:, None] * ts[None, :]
        ys = oy + (ey - oy)[:, None] * ts[None, :]
        ix = ((xs - self.x0) / self.res).astype(np.int32)
        iy = ((ys - self.y0) / self.res).astype(np.int32)
        inside = (ix >= 0) & (ix < self.w) & (iy >= 0) & (iy < self.h)
        inside[:, 0] = False            # 起点所在格不算 free（很可能是机器人自己）

        free_flat = np.zeros(self.h * self.w, dtype=bool)
        free_flat[iy[:, :-1][inside[:, :-1]] * self.w + ix[:, :-1][inside[:, :-1]]] = True

        hz = pw[:, 2]
        hit_row = (hz > z_min) & (hz < z_max)
        ok_end = hit_row & inside[:, -1]
        hit_flat = np.zeros(self.h * self.w, dtype=bool)
        hit_flat[iy[:, -1][ok_end] * self.w + ix[:, -1][ok_end]] = True

        free_flat &= ~hit_flat
        n_hits = int(hit_flat.sum())
        self.L += self.l_miss * free_flat.reshape(self.h, self.w)
        self.L += self.l_hit * hit_flat.reshape(self.h, self.w)
        np.clip(self.L, -self.l_clip, self.l_clip, out=self.L)
        self.n_updates += 1
        return n_hits

    # ------------------------------------------------------------------ #
    def probability(self) -> np.ndarray:
        return 1.0 - 1.0 / (1.0 + np.exp(self.L))

    def occupied(self, p: float = 0.70) -> np.ndarray:
        return self.probability() >= p

    def free(self, p: float = 0.35) -> np.ndarray:
        return self.probability() <= p

    def world_to_cell(self, x: float, y: float) -> tuple[int, int]:
        return int((y - self.y0) / self.res), int((x - self.x0) / self.res)

    def cell_to_world(self, r: int, c: int) -> tuple[float, float]:
        return self.x0 + (c + 0.5) * self.res, self.y0 + (r + 0.5) * self.res

    # ------------------------------------------------------------------ #
    def to_pgm(self, path: str, path_trace: np.ndarray | None = None) -> None:
        """标准 PGM：障碍 0、free 254、unknown 205（和 ROS map 一致）。"""
        p = self.probability()
        img = np.full(p.shape, 205, dtype=np.uint8)
        img[self.free()] = 254
        img[self.occupied()] = 0
        if path_trace is not None:
            for x, y in path_trace:
                r, c = self.world_to_cell(x, y)
                if 0 <= r < self.h and 0 <= c < self.w:
                    img[max(0, r - 1):r + 2, max(0, c - 1):c + 2] = 100
        img = np.flipud(img)      # PGM 行序：从上到下 = 世界 +y 到 -y
        with open(path, "wb") as f:
            f.write(f"P5\n{self.w} {self.h}\n255\n".encode())
            f.write(img.tobytes())

    def to_rgb(self, path: str, path_trace: np.ndarray | None = None,
               truth_segments: np.ndarray | None = None) -> None:
        import cv2

        p = self.probability()
        img = np.zeros((self.h, self.w, 3), dtype=np.uint8)
        img[:] = (70, 70, 70)                       # unknown
        img[self.free()] = (235, 235, 235)          # free
        img[self.occupied()] = (20, 20, 20)         # occupied
        if truth_segments is not None:
            for x_a, y_a, x_b, y_b in truth_segments:
                n = int(max(abs(x_b - x_a), abs(y_b - y_a)) / self.res * 2) + 2
                for k in range(n + 1):
                    t = k / n
                    x = x_a + (x_b - x_a) * t
                    y = y_a + (y_b - y_a) * t
                    r, c = self.world_to_cell(x, y)
                    if 0 <= r < self.h and 0 <= c < self.w:
                        img[r, c] = (0, 140, 255)   # 真值墙=橙
        if path_trace is not None:
            for x, y in path_trace:
                r, c = self.world_to_cell(x, y)
                if 0 <= r < self.h and 0 <= c < self.w:
                    img[max(0, r - 1):r + 2, max(0, c - 1):c + 2] = (60, 200, 60)
        cv2.imwrite(path, np.flipud(img))

    # ------------------------------------------------------------------ #
    def evaluate(self, truth_segments: np.ndarray, tol_cells: int = 1) -> dict:
        """把真值墙栅格化后，算占据栅格的检出率/误检率/平均偏差。"""
        from scipy.spatial import cKDTree

        gt = np.zeros((self.h, self.w), dtype=bool)
        for x_a, y_a, x_b, y_b in truth_segments:
            n = int(max(abs(x_b - x_a), abs(y_b - y_a)) / self.res * 2) + 2
            for k in range(n + 1):
                t = k / n
                r, c = self.world_to_cell(x_a + (x_b - x_a) * t, y_a + (y_b - y_a) * t)
                if 0 <= r < self.h and 0 <= c < self.w:
                    gt[r, c] = True
        est = self.occupied()
        known = self.free() | est

        gt_pts = np.argwhere(gt)
        est_pts = np.argwhere(est)
        if len(est_pts) == 0 or len(gt_pts) == 0:
            return {"recall": 0.0, "precision": 0.0, "mean_dev_m": 9.9,
                    "p95_dev_m": 9.9, "unknown_ratio": 1.0,
                    "n_occ": int(len(est_pts)), "n_gt": int(gt.sum())}

        # 漏检：真值墙附近 tol 格内有没有占据
        t_est = cKDTree(est_pts)
        d_gt, _ = t_est.query(gt_pts, k=1)
        recall = float(np.mean(d_gt <= tol_cells))

        # 误检/偏差：每个占据格到最近真值墙的距离
        t_gt = cKDTree(gt_pts)
        d_est, _ = t_gt.query(est_pts, k=1)
        tp = d_est <= tol_cells
        precision = float(np.mean(tp))
        dev = d_est[tp] if np.any(tp) else d_est

        return {
            "recall": recall,
            "precision": precision,
            "mean_dev_m": float(np.mean(dev) * self.res),
            "p95_dev_m": float(np.percentile(dev, 95) * self.res),
            "unknown_ratio": float(1.0 - known.mean()),
            "n_occ": int(est.sum()),
            "n_gt": int(gt.sum()),
        }
