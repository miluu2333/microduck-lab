"""深度 ICP 里程计：点到面 + Huber 鲁棒权重。

输入是两帧的相机系点云和法向，输出相机系下的相对位姿 delta：
``p_prev ≈ delta.R @ p_cur + delta.t``
初值一般用 IMU 陀螺积分给出，能让 ICP 在 20 ms 内收敛。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from .types import Pose


@dataclass
class ICPResult:
    delta: Pose
    iterations: int
    inliers: int
    ratio: float          # 内点占参与点比例
    rmse: float           # 内点残差 RMS（米）
    ok: bool


def _huber(r: np.ndarray, delta: float) -> np.ndarray:
    a = np.abs(r)
    w = np.ones_like(a)
    m = a > delta
    w[m] = delta / np.maximum(a[m], 1e-12)
    return w


def icp_point_to_plane(
    src_pts: np.ndarray,
    src_nrm: np.ndarray,
    dst_pts: np.ndarray,
    dst_nrm: np.ndarray,
    init: Pose | None = None,
    prior: Pose | None = None,
    prior_weight: float = 0.05,
    prior_weight_vec: tuple[float, float, float] | None = None,
    prior_rot: Pose | None = None,
    prior_weight_rot: float | None = None,
    max_iter: int = 15,
    dist_start: float = 0.35,
    dist_min: float = 0.06,
    huber: float = 0.02,
    min_inlier_ratio: float = 0.25,
    max_step_m: float = 0.08,
    max_step_deg: float = 3.0,
) -> ICPResult:
    """把 src 对齐到 dst。返回的 delta 满足 p_dst ≈ delta ∘ p_src。

    ``prior`` 是整段增量的先验（一般取"上一帧增量"＝恒定速度模型）。
    为什么必须有：走廊里只有两面平行墙 + 地面时，沿走廊方向的平移在点到面
    残差里**完全不可观测**（孔径问题），无先验时实测会滑出 0.5 m。
    加一个相对权重 5% 的先验即可把滑移压到厘米级。
    """
    if len(src_pts) < 30 or len(dst_pts) < 30:
        return ICPResult(Pose.identity(), 0, 0, 0.0, 9.9, False)

    T = (init or Pose.identity()).copy()
    tree = cKDTree(dst_pts.astype(np.float64))
    thresh = dist_start
    inliers = 0
    rmse = 9.9
    it = 0
    prior = prior or Pose.identity()

    for it in range(1, max_iter + 1):
        p = src_pts @ T.R.T + T.t
        # 注意：workers=-1 在 300 点级别反而慢 14 倍（每次调用都起线程池）
        dist, idx = tree.query(p, workers=1)
        keep = dist < thresh
        n_in = int(keep.sum())
        if n_in < 30:
            return ICPResult(T, it, n_in, n_in / len(src_pts), 9.9, False)

        pp = p[keep]
        qq = dst_pts[idx[keep]]
        nn = dst_nrm[idx[keep]]
        r = np.sum(nn * (pp - qq), axis=1)
        w = _huber(r, huber)

        J = np.concatenate([np.cross(pp, nn), nn], axis=1)      # (K,6)
        H = J.T @ (w[:, None] * J)
        g = J.T @ (w * r)

        # --- 先验项 ---
        # 旋转先验用陀螺增量（短时极准）；平移先验**按相机轴分别给权重**。
        #
        # 为什么要分轴：鸭子腿式步态不能横移（velstand 不支持 vy），这条运动学
        # 事实比任何点云约束都硬。把相机 x（机体左右）压死、y（上下）中等、
        # z（前进）只给很弱的先验，既消掉了走廊里的"沿墙滑移"，又不会把前进
        # 方向压小——第一版用标量 λ 一视同仁，19 m 路径累计误差 1.6 m。
        if prior_weight > 0 or (prior_weight_rot or 0) > 0:
            D_t = prior.compose(T.inverse())
            dx_target = np.zeros(6)
            dx_target[3:] = D_t.t
            if prior_rot is not None:
                D_r = prior_rot.compose(T.inverse())
                dx_target[:3] = _log_rot(D_r.R)
            elif prior_weight_rot:
                dx_target[:3] = _log_rot(D_t.R)

            wr = prior_weight if prior_weight_rot is None else prior_weight_rot
            lam_r = wr * max(np.trace(H[:3, :3]) / 3.0, 1e-9)
            H[:3, :3] += np.eye(3) * lam_r
            g[:3] -= lam_r * dx_target[:3]

            if prior_weight > 0:
                base = max(np.trace(H[3:, 3:]) / 3.0, 1e-9)
                wv = (prior_weight_vec if prior_weight_vec is not None
                      else (prior_weight, prior_weight, prior_weight))
                lam_t = base * np.asarray(wv, dtype=np.float64)
                H[3:, 3:] += np.diag(lam_t)
                g[3:] -= lam_t * dx_target[3:]

        H += np.eye(6) * 1e-9 * max(np.trace(H), 1.0)            # 数值正则
        try:
            dx = np.linalg.solve(H, -g)
        except np.linalg.LinAlgError:
            break

        # 单步限幅，防止第一次对应就飞出去
        rot_n = np.linalg.norm(dx[:3])
        tr_n = np.linalg.norm(dx[3:])
        s = 1.0
        if rot_n > np.deg2rad(max_step_deg):
            s = min(s, np.deg2rad(max_step_deg) / rot_n)
        if tr_n > max_step_m:
            s = min(s, max_step_m / tr_n)
        dx = dx * s

        dT = Pose(Pose.rotvec(dx[:3]), dx[3:])
        T = dT.compose(T)
        inliers = n_in
        rmse = float(np.sqrt(np.mean(r ** 2)))
        thresh = max(dist_min, thresh * 0.72)
        if np.linalg.norm(dx[:3]) < 2e-4 and np.linalg.norm(dx[3:]) < 2e-4:
            break

    ratio = inliers / max(len(src_pts), 1)
    ok = ratio >= min_inlier_ratio and rmse < 0.06
    return ICPResult(T, it, inliers, ratio, rmse, ok)


def correlative_shift(cur_xy: np.ndarray, ref_xy: np.ndarray,
                      res: float = 0.05, pad_m: float = 1.2) -> tuple[float, float, float]:
    """2D 互相关求平移（粗配准）。

    为什么需要：回环两帧可能已经漂了 0.7 m，而且朝向差 90°、视野只重叠一半，
    点到面 ICP 的对应搜索根本立不住（实测 3 次迭代就掉到 <30 个对应）。
    先把两片局部占据图做 FFT 互相关，把平移误差压到几厘米，再交给 ICP 精修。

    返回 (dx, dy, 峰值质量 0..1)，dx/dy 是"把 cur 平移到 ref"的量（米）。
    """
    from scipy import signal

    if len(cur_xy) < 50 or len(ref_xy) < 50:
        return 0.0, 0.0, 0.0
    allp = np.vstack([cur_xy, ref_xy])
    x0, y0 = allp.min(axis=0) - pad_m
    x1, y1 = allp.max(axis=0) + pad_m
    w = int(np.ceil((x1 - x0) / res))
    h = int(np.ceil((y1 - y0) / res))
    if w * h > 4_000_000:
        return 0.0, 0.0, 0.0

    A = np.zeros((h, w), dtype=np.float32)
    B = np.zeros((h, w), dtype=np.float32)
    for pts, img in ((cur_xy, A), (ref_xy, B)):
        ix = ((pts[:, 0] - x0) / res).astype(np.int32).clip(0, w - 1)
        iy = ((pts[:, 1] - y0) / res).astype(np.int32).clip(0, h - 1)
        np.add.at(img, (iy, ix), 1.0)
    A = signal.convolve2d(A, np.ones((3, 3), np.float32), mode="same", boundary="fill")
    B = signal.convolve2d(B, np.ones((3, 3), np.float32), mode="same", boundary="fill")

    corr = signal.fftconvolve(B, A[::-1, ::-1], mode="same")
    cy, cx = h // 2, w // 2
    peak = np.unravel_index(int(np.argmax(corr)), corr.shape)
    dx = (peak[1] - cx) * res
    dy = (peak[0] - cy) * res
    q = float(corr[peak] / (np.linalg.norm(A) * np.linalg.norm(B) + 1e-9))
    return float(dx), float(dy), q


def _log_rot(R: np.ndarray) -> np.ndarray:
    """旋转矩阵 → 旋转向量。"""
    c = (np.trace(R) - 1.0) / 2.0
    ang = float(np.arccos(np.clip(c, -1.0, 1.0)))
    if ang < 1e-9:
        return np.zeros(3)
    if abs(ang - np.pi) < 1e-3:
        # 180° 附近用特征向量求轴，避免 sin 除零
        A = (R + np.eye(3)) / 2.0
        axis = np.sqrt(np.clip(np.diag(A), 0.0, None))
        return axis / max(np.linalg.norm(axis), 1e-9) * ang
    axis = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    return axis / (2.0 * np.sin(ang)) * ang


def gyro_delta(gyro: np.ndarray, dt: float) -> Pose:
    """陀螺积分给出 ICP 的旋转初值。

    推导：p_prev = R_prev^T R_cur p_cur，而 R_prev^T R_cur = exp(ω·dt)，
    所以增量的旋转是 **+ω·dt**。写成 -ω 会让 ICP 从错误方向起步，
    加上旋转先验后会把 0° 的初值拽到 7°。
    """
    omega = np.asarray(gyro, dtype=np.float64) * dt
    return Pose(Pose.rotvec(omega), np.zeros(3))


def icp_between_frames(prev, cur, init: Pose | None = None, **kw) -> ICPResult:
    """prev/cur 是深度模块产出的 (pts, nrm) 元组，返回 cur→prev 的相对位姿。"""
    return icp_point_to_plane(cur[0], cur[1], prev[0], prev[1], init=init, **kw)
