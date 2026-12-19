"""深度处理：z 深度 → 点云 + 法向，滤掉边缘与无效值。"""

from __future__ import annotations

import cv2
import numpy as np

from .types import Intrinsics


def depth_to_cloud(depth_m: np.ndarray, intr: Intrinsics, stride: int = 1):
    """把 z 深度图变成相机坐标系点云。

    返回 (pts (N,3), uv (N,2), valid (N,) bool)。depth_m 里的 nan/inf/<=0 视为无效。
    """
    d = np.asarray(depth_m, dtype=np.float32)[::stride, ::stride]
    u = (np.arange(0, intr.w, stride, dtype=np.float32) - intr.cx) / intr.fx
    v = (np.arange(0, intr.h, stride, dtype=np.float32) - intr.cy) / intr.fy
    uu, vv = np.meshgrid(u, v)
    valid = np.isfinite(d) & (d > 0.05)
    dd = np.where(valid, d, 0.0)
    pts = np.stack([uu * dd, vv * dd, dd], axis=-1).reshape(-1, 3)
    uv = np.stack([uu, vv], axis=-1).reshape(-1, 2)
    return pts, uv, valid.reshape(-1)


def _fill_holes(d: np.ndarray, valid: np.ndarray, iters: int = 3) -> np.ndarray:
    """把无效像素用邻域有效值均值补上（只用于算差分，不改变哪些点有效）。

    为什么必须补：黑衣服/反光面会让 ToF 成片返回 0。不补的话，缺失像素旁边的
    好点会因为"邻居深度跳变"被当成边缘扔掉——实测 30% 丢点就足以让可用点掉到
    三成以下、ICP 大面积失败（161/300 帧丢失、ATE 1.26 m）。
    """
    d = d.astype(np.float32).copy()
    v = valid.astype(np.float32)
    for _ in range(iters):
        if bool(v.min() > 0.5):
            break
        num = cv2.filter2D(d * v, -1, np.ones((3, 3), np.float32), borderType=cv2.BORDER_REPLICATE)
        den = cv2.filter2D(v, -1, np.ones((3, 3), np.float32), borderType=cv2.BORDER_REPLICATE)
        fill = num / np.maximum(den, 1e-6)
        newly = (v < 0.5) & (den > 1e-6)
        d[newly] = fill[newly]
        v[newly] = 1.0
    return d


def cloud_normals(pts: np.ndarray, intr: Intrinsics, stride: int = 1,
                  max_jump_rel: float = 0.06, min_jump: float = 0.06) -> tuple[np.ndarray, np.ndarray]:
    """用相邻像素差分算法向（网格深度本来就该这么做，比 PCA 快一个量级）。

    返回 (normals (N,3), ok (N,) bool)。法向统一朝相机（n·p < 0）。
    深度跳变处（遮挡边缘、掠射的地面）法向不可信，用**随距离放大的阈值**剔除：
    固定 5 cm 阈值在 4 m 外会把整片墙判成边缘，这是第一版只活下来 52 个点的原因。

    对**成片缺失**的处理：先补洞再差分（见 ``_fill_holes``），且跳变判定只在
    "两侧都有效"的像素对之间做——缺失不算跳变。
    """
    h = (intr.h + stride - 1) // stride
    w = (intr.w + stride - 1) // stride
    P = pts.reshape(h, w, 3)
    d = P[..., 2]
    V = d > 0.05

    df = _fill_holes(d, V)
    u = (np.arange(0, intr.w, stride, dtype=np.float32) - intr.cx) / intr.fx
    v = (np.arange(0, intr.h, stride, dtype=np.float32) - intr.cy) / intr.fy
    uu, vv = np.meshgrid(u, v)
    Pf = np.stack([uu * df, vv * df, df], axis=-1)

    du = np.zeros_like(Pf)
    dv = np.zeros_like(Pf)
    du[:, 1:-1] = Pf[:, 2:] - Pf[:, :-2]
    dv[1:-1, :] = Pf[2:, :] - Pf[:-2, :]

    thr = min_jump + max_jump_rel * np.abs(df)
    jump = np.zeros((h, w), dtype=bool)
    both_x = V[:, 2:] & V[:, :-2]
    both_y = V[2:, :] & V[:-2, :]
    jump[:, 1:-1] |= both_x & (np.abs(d[:, 2:] - d[:, :-2]) > thr[:, 1:-1])
    jump[1:-1, :] |= both_y & (np.abs(d[2:, :] - d[:-2, :]) > thr[1:-1, :])

    n = np.cross(du, dv)
    norm = np.linalg.norm(n, axis=-1, keepdims=True)
    good = (norm[..., 0] > 1e-9) & V & ~jump
    n = np.divide(n, np.maximum(norm, 1e-12))
    flip = np.sum(n * Pf, axis=-1) > 0
    n[flip] *= -1.0
    return n.reshape(-1, 3).astype(np.float32), good.reshape(-1)


def filter_cloud(pts: np.ndarray, nrm: np.ndarray, ok: np.ndarray,
                 min_range: float = 0.15, max_range: float = 5.0):
    """按距离与法向有效性过滤，返回过滤后的 (pts, nrm)。"""
    r = np.linalg.norm(pts, axis=1)
    keep = ok & (r > min_range) & (r < max_range) & (pts[:, 2] > 0.02)
    return pts[keep], nrm[keep]


def voxel_downsample(pts: np.ndarray, nrm: np.ndarray | None = None, voxel: float = 0.05):
    """体素降采样（取每格质心）。返回降采样点和可选的对应法向。"""
    if len(pts) == 0:
        return pts, nrm
    keys = np.floor(pts / voxel).astype(np.int64)
    # 用 21 位打包避免位数不够（±1000 体素足够）
    k = (keys[:, 0] * 2097152 + keys[:, 1]) * 2097152 + keys[:, 2]
    order = np.argsort(k, kind="stable")
    k = k[order]
    pts_s = pts[order]
    nrm_s = nrm[order] if nrm is not None else None
    uniq, start, counts = np.unique(k, return_index=True, return_counts=True)
    out = np.zeros((len(uniq), 3), dtype=np.float32)
    onrm = np.zeros_like(out) if nrm is not None else None
    for j, (s, c) in enumerate(zip(start, counts)):
        out[j] = pts_s[s:s + c].mean(axis=0)
        if onrm is not None:
            v = nrm_s[s:s + c].mean(axis=0)
            nrm_len = np.linalg.norm(v)
            onrm[j] = v / nrm_len if nrm_len > 1e-9 else np.array([0, 0, -1], dtype=np.float32)
    return out, onrm


def depth_to_world_points(depth_m: np.ndarray, intr: Intrinsics, R: np.ndarray,
                          t: np.ndarray) -> np.ndarray:
    """整幅深度直接变换到世界系（不做下采样），给建图用。"""
    h, w = depth_m.shape
    u = (np.arange(w, dtype=np.float32) - intr.cx) / intr.fx
    v = (np.arange(h, dtype=np.float32) - intr.cy) / intr.fy
    uu, vv = np.meshgrid(u, v)
    d = np.where(np.isfinite(depth_m) & (depth_m > 0.05), depth_m, 0.0).astype(np.float32)
    pts = np.stack([uu * d, vv * d, d], axis=-1)
    pts = pts @ R.T.astype(np.float32) + t.astype(np.float32)
    pts[d == 0] = np.nan
    return pts
