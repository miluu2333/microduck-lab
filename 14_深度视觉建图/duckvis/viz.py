"""可视化：原始 vs 稳像并排视频、深度伪彩、轨迹图、总览面板。"""

from __future__ import annotations

import os

import cv2
import numpy as np

from .types import Intrinsics


def depth_color(depth_mm: np.ndarray, max_mm: float = 6000.0) -> np.ndarray:
    """深度 → 伪彩（近红远蓝），无效值涂黑。"""
    d = depth_mm.astype(np.float32)
    v = np.clip(d / max_mm, 0.0, 1.0)
    img = cv2.applyColorMap((v * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    img[depth_mm == 0] = 0
    return img


def label(img: np.ndarray, text: str, y: int = 22, color=(255, 255, 255)) -> np.ndarray:
    out = img.copy()
    cv2.putText(out, text, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(out, text, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)
    return out


def side_by_side(raw: np.ndarray, stab: np.ndarray, depth_mm: np.ndarray,
                 ts: float, comp_deg: float) -> np.ndarray:
    """左：原始；中：稳像；右：深度。尺寸统一到 raw 的高度。"""
    h = raw.shape[0]
    depth_img = depth_color(depth_mm)
    dw = int(depth_img.shape[1] * h / depth_img.shape[0])
    depth_img = cv2.resize(depth_img, (dw, h))

    a = label(raw, f"raw  t={ts:6.2f}s")
    b = label(stab, f"stabilized  comp={comp_deg:4.1f}deg")
    c = label(depth_img, "ToF depth")
    return np.hstack([a, b, c])


class VideoWriter:
    def __init__(self, path: str, fps: float = 15.0, enabled: bool = True):
        self.path = path
        self.enabled = enabled
        self.writer = None
        self.fps = fps
        self.frames = 0

    def write(self, img: np.ndarray) -> None:
        if not self.enabled:
            return
        if self.writer is None:
            h, w = img.shape[:2]
            os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            self.writer = cv2.VideoWriter(self.path, fourcc, self.fps, (w, h))
            if not self.writer.isOpened():
                self.writer = None
                self.enabled = False
                return
        self.writer.write(img)
        self.frames += 1

    def close(self) -> None:
        if self.writer is not None:
            self.writer.release()
            self.writer = None


def trajectory_png(path: str, est_xy: np.ndarray, gt_xy: np.ndarray | None,
                   bounds, occupied_mask: np.ndarray | None = None,
                   res: float = 0.05, size=(720, 600)) -> None:
    """俯视图：占据栅格 + 估计轨迹 + 真值轨迹。"""
    W, H = size
    canvas = np.full((H, W, 3), 32, dtype=np.uint8)
    x0, y0, x1, y1 = bounds
    sx = W / max(x1 - x0, 1e-6)
    sy = H / max(y1 - y0, 1e-6)

    def to_px(x, y):
        return int((x - x0) * sx), int(H - (y - y0) * sy)

    if occupied_mask is not None:
        yy, xx = np.nonzero(occupied_mask)
        for r, c in zip(yy, xx):
            x = x0 + (c + 0.5) * res
            y = y0 + (r + 0.5) * res
            px, py = to_px(x, y)
            if 2 <= px < W - 2 and 2 <= py < H - 2:
                canvas[py - 2:py + 2, px - 2:px + 2] = (240, 240, 240)

    if gt_xy is not None and len(gt_xy) > 1:
        pts = np.array([to_px(x, y) for x, y in gt_xy], dtype=np.int32)
        cv2.polylines(canvas, [pts], False, (0, 170, 255), 2, cv2.LINE_AA)

    if len(est_xy) > 1:
        pts = np.array([to_px(x, y) for x, y in est_xy], dtype=np.int32)
        cv2.polylines(canvas, [pts], False, (80, 220, 80), 2, cv2.LINE_AA)

    cv2.putText(canvas, "map (white=occupied)  green=ICP  orange=ground truth",
                (10, H - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    cv2.imwrite(path, canvas)
