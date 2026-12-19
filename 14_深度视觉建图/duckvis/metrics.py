"""指标：轨迹误差（Umeyama 对齐的 ATE）、抖动、稳像残余像素位移、耗时统计。"""

from __future__ import annotations

import numpy as np

from .types import Pose


def _umeyama(src: np.ndarray, dst: np.ndarray, with_scale: bool = False):
    """求 dst ≈ s·R·src + t（最小二乘）。src/dst 均为 (N,3)。"""
    mu_s = src.mean(axis=0)
    mu_d = dst.mean(axis=0)
    S = src - mu_s
    D = dst - mu_d
    C = D.T @ S / len(src)
    U, sing, Vt = np.linalg.svd(C)
    S_ = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S_[2, 2] = -1
    R = U @ S_ @ Vt
    if with_scale:
        var_s = (S ** 2).sum() / len(src)
        s = float(np.trace(np.diag(sing) @ S_) / var_s) if var_s > 1e-12 else 1.0
    else:
        s = 1.0
    t = mu_d - s * (R @ mu_s)
    return s, R, t


def ate(est: list[Pose], gt: list[Pose], align: bool = True) -> dict:
    """绝对轨迹误差。align=True 时先做 SE(3) 对齐（只去初始位姿差，不去尺度）。"""
    if len(est) < 3:
        return {"rmse_m": 0.0, "max_m": 0.0, "final_m": 0.0, "n": len(est)}
    pe = np.array([p.t for p in est], dtype=np.float64)
    pg = np.array([p.t for p in gt], dtype=np.float64)
    if align:
        _, R, t = _umeyama(pe, pg, with_scale=False)
        pe = pe @ R.T + t
    err = np.linalg.norm(pe - pg, axis=1)
    err_xy = np.linalg.norm(pe[:, :2] - pg[:, :2], axis=1)
    err_z = np.abs(pe[:, 2] - pg[:, 2])
    return {
        "rmse_m": float(np.sqrt(np.mean(err ** 2))),
        "rmse_xy_m": float(np.sqrt(np.mean(err_xy ** 2))),
        "rmse_z_m": float(np.sqrt(np.mean(err_z ** 2))),
        "max_m": float(err.max()),
        "final_m": float(err[-1]),
        "final_xy_m": float(err_xy[-1]),
        "final_z_m": float(err_z[-1]),
        "path_gt_m": float(np.linalg.norm(np.diff(pg, axis=0), axis=1).sum()),
        "n": len(est),
    }


def rotation_error_deg(est: list[Pose], gt: list[Pose], align: bool = False) -> dict:
    """姿态误差（度）。

    默认比较**相对姿态** R(t)·R(0)^T：世界系里的常量偏移（起始朝向未知）
    在相对量里自动抵消，比绝对姿态更有意义。
    """
    if len(est) < 3:
        return {"mean_deg": 0.0, "final_deg": 0.0}
    Re = np.array([p.R for p in est])
    Rg = np.array([p.R for p in gt])
    if align:
        pe = np.array([p.t for p in est], dtype=np.float64)
        pg = np.array([p.t for p in gt], dtype=np.float64)
        _, R, _ = _umeyama(pe, pg, with_scale=False)
        Re = R[None, :, :] @ Re
    errs = []
    for a, b in zip(Re, Rg):
        rel_a = Re[0].T @ a
        rel_b = Rg[0].T @ b
        c = (np.trace(rel_a.T @ rel_b) - 1) / 2
        errs.append(np.rad2deg(np.arccos(np.clip(c, -1, 1))))
    errs = np.array(errs)
    return {"mean_deg": float(errs.mean()), "max_deg": float(errs.max()),
            "final_deg": float(errs[-1])}


def rms_angular_speed(R_seq: list[np.ndarray], dt) -> float:
    """角速度 RMS（deg/s）——抖动强度的直接度量。

    ``dt`` 可以是常数，也可以是逐帧时间戳序列（实时链路会跳帧，必须按真实间隔算，
    否则用中位数会高估抖动：实测跳帧时 5.5 → 13.4 °/s 有相当一部分是除错了）。
    """
    if len(R_seq) < 2:
        return 0.0
    dts = (np.full(len(R_seq) - 1, float(dt)) if np.isscalar(dt)
           else np.asarray(dt, dtype=np.float64))
    a = []
    for i, (A, B) in enumerate(zip(R_seq[:-1], R_seq[1:])):
        c = (np.trace(A.T @ B) - 1) / 2
        a.append(np.rad2deg(np.arccos(np.clip(c, -1, 1))) / max(float(dts[i]), 1e-9))
    return float(np.sqrt(np.mean(np.square(a))))


class FlowResidual:
    """连续两帧的稀疏光流平均位移，衡量画面"晃"的程度。"""

    def __init__(self, grid: int = 8, step: int = 12):
        self.pts = None
        self.grid = grid
        self.step = step
        self.vals: list[float] = []

    def _make_pts(self, h: int, w: int):
        ys = np.linspace(self.step, h - self.step, self.grid)
        xs = np.linspace(self.step, w - self.step, self.grid)
        gx, gy = np.meshgrid(xs, ys)
        return np.stack([gx.ravel(), gy.ravel()], axis=1).astype(np.float32).reshape(-1, 1, 2)

    def add(self, prev_gray: np.ndarray, cur_gray: np.ndarray) -> float:
        import cv2

        if self.pts is None:
            self.pts = self._make_pts(*cur_gray.shape)
        p1, st, _ = cv2.calcOpticalFlowPyrLK(prev_gray, cur_gray, self.pts, None)
        if p1 is None:
            return float("nan")
        ok = st.ravel() > 0
        if not np.any(ok):
            return float("nan")
        d = np.linalg.norm((p1.reshape(-1, 2) - self.pts.reshape(-1, 2))[ok], axis=1)
        v = float(np.mean(d))
        self.vals.append(v)
        return v

    def summary(self) -> dict:
        if not self.vals:
            return {"mean_px": 0.0, "p95_px": 0.0}
        a = np.array([v for v in self.vals if np.isfinite(v)])
        if a.size == 0:
            return {"mean_px": 0.0, "p95_px": 0.0}
        return {"mean_px": float(a.mean()), "p95_px": float(np.percentile(a, 95))}


class Timings:
    """分阶段耗时统计（毫秒）。"""

    def __init__(self):
        self.data: dict[str, list[float]] = {}

    def add(self, name: str, ms: float) -> None:
        self.data.setdefault(name, []).append(ms)

    def summary(self) -> dict:
        out = {}
        for k, v in self.data.items():
            a = np.array(v, dtype=np.float64)
            out[k] = {"p50": float(np.percentile(a, 50)),
                      "p95": float(np.percentile(a, 95)),
                      "mean": float(a.mean()), "n": int(len(a))}
        return out
