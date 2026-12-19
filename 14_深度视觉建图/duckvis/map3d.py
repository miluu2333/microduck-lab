"""3D 点云地图：按帧累积 + 体素合并 + PLY 导出。

内存策略：每帧先按体素降采样再存块，避免 600 帧 × 10k 点把内存吃光；
导出/显示时再统一做一次体素合并。实时场景下 merge 是 O(点数量)，几百毫秒级，
离线无所谓；要真·增量替换成哈希表也只是改这一个类。
"""

from __future__ import annotations

import struct

import numpy as np


class VoxelMap:
    def __init__(self, voxel: float = 0.03, max_chunks_mb: float = 800.0):
        self.voxel = float(voxel)
        self.chunks: list[np.ndarray] = []      # 每块 (N,6): x y z r g b
        self.max_bytes = max_chunks_mb * 1024 * 1024
        self.n_frames = 0
        self._bytes = 0
        self._cache: np.ndarray | None = None

    # ------------------------------------------------------------------ #
    def add(self, points_world: np.ndarray, colors: np.ndarray | None = None,
            min_range_from_origin: float = 0.0) -> int:
        """points_world (N,3) 可为 nan；colors (N,3) uint8 可选。"""
        p = points_world.reshape(-1, 3)
        ok = np.all(np.isfinite(p), axis=1)
        if min_range_from_origin > 0:
            ok &= np.linalg.norm(p, axis=1) > min_range_from_origin
        if not np.any(ok):
            return 0
        p = p[ok]
        if colors is not None:
            c = colors.reshape(-1, 3)[ok]
        else:
            c = np.full((len(p), 3), 180, dtype=np.uint8)

        # 每帧先降采样
        keys = np.floor(p / self.voxel).astype(np.int64)
        _, first = np.unique(keys, axis=0, return_index=True)
        p = p[first]
        c = c[first]

        chunk = np.concatenate([p.astype(np.float32), c.astype(np.float32)], axis=1)
        self.chunks.append(chunk)
        self._bytes += chunk.nbytes
        self.n_frames += 1
        self._cache = None
        if self._bytes > self.max_bytes and len(self.chunks) > 2:
            self.compact()
        return len(chunk)

    def compact(self) -> None:
        """把已有块合并成一块（体素平均），释放内存。"""
        merged = self.merged()
        self.chunks = [merged]
        self._bytes = merged.nbytes
        self._cache = merged

    def merged(self) -> np.ndarray:
        """返回 (N,6) 体素合并后的点（缓存）。"""
        if self._cache is not None:
            return self._cache
        if not self.chunks:
            self._cache = np.zeros((0, 6), dtype=np.float32)
            return self._cache
        allpts = np.concatenate(self.chunks, axis=0)
        keys = np.floor(allpts[:, :3] / self.voxel).astype(np.int64)
        uniq, inv = np.unique(keys, axis=0, return_inverse=True)
        n = len(uniq)
        acc = np.zeros((n, 6), dtype=np.float64)
        cnt = np.zeros(n, dtype=np.float64)
        np.add.at(acc, inv, allpts)
        np.add.at(cnt, inv, 1.0)
        out = (acc / cnt[:, None]).astype(np.float32)
        self._cache = out
        return out

    def __len__(self) -> int:
        return len(self.merged())

    # ------------------------------------------------------------------ #
    def export_ply(self, path: str) -> int:
        """二进制 PLY（xyz float32 + rgb uchar），CloudCompare / MeshLab 直接开。"""
        pts = self.merged()
        n = len(pts)
        header = (
            "ply\nformat binary_little_endian 1.0\n"
            f"element vertex {n}\n"
            "property float x\nproperty float y\nproperty float z\n"
            "property uchar red\nproperty uchar green\nproperty uchar blue\n"
            "end_header\n"
        )
        rgb = np.clip(pts[:, 3:6], 0, 255).astype(np.uint8)
        xyz = pts[:, :3].astype("<f4")
        rec = np.zeros(n, dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                                 ("red", "u1"), ("green", "u1"), ("blue", "u1")])
        rec["x"], rec["y"], rec["z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
        rec["red"], rec["green"], rec["blue"] = rgb[:, 0], rgb[:, 1], rgb[:, 2]
        with open(path, "wb") as f:
            f.write(header.encode("ascii"))
            f.write(rec.tobytes())
        return n

    def stats(self) -> dict:
        pts = self.merged()
        if len(pts) == 0:
            return {"n_points": 0}
        p = pts[:, :3]
        return {
            "n_points": int(len(pts)),
            "n_frames": int(self.n_frames),
            "voxel_m": self.voxel,
            "extent_m": [float(p[:, 0].min()), float(p[:, 1].min()), float(p[:, 2].min()),
                         float(p[:, 0].max()), float(p[:, 1].max()), float(p[:, 2].max())],
        }


def write_ply(path: str, pts: np.ndarray, rgb: np.ndarray | None = None) -> int:
    """独立导出一个点云（不给 VoxelMap 用）。"""
    n = len(pts)
    rgb = (np.full((n, 3), 200, dtype=np.uint8) if rgb is None
           else np.clip(rgb, 0, 255).astype(np.uint8))
    header = (
        "ply\nformat binary_little_endian 1.0\n"
        f"element vertex {n}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n"
    )
    rec = np.zeros(n, dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                             ("red", "u1"), ("green", "u1"), ("blue", "u1")])
    rec["x"], rec["y"], rec["z"] = pts[:, 0], pts[:, 1], pts[:, 2]
    rec["red"], rec["green"], rec["blue"] = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    with open(path, "wb") as f:
        f.write(header.encode("ascii"))
        f.write(rec.tobytes())
    return n
