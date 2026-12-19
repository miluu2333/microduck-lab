"""RGB and ToF ray casting in one metric room. Controllers only see sensor pixels."""
import math
from functools import lru_cache

import duck_env  # noqa: F401
import cv2
import numpy as np

HEIGHT = .32
RADIUS, HALF, TRACK_WIDTH = .84, .51, .128
LAP_LENGTH = 2 * math.pi * RADIUS + 4 * HALF
BOUNDS = (-2.40, -2.40, 2.40, 2.40)
# x0,y0,x1,y1 in metres. Full-height partitions; east face carries the red target.
BOXES = ((1.83, .08, 2.05, .90), (-.45, .67, .38, 1.01),
         (-2.04, -.92, -1.73, .62), (.49, -1.54, .74, -.65),
         (-1.02, -1.68, -.09, -1.42))
# vertical x or y plane, plane coordinate, lateral centre, z, radius, RGB
SIGNS = ((0, 1.83, .49, .465, .125, (235, 49, 47)),
         (0, -1.73, -.29, .395, .135, (46, 106, 246)),
         (1, -1.42, -.49, .375, .14, (39, 192, 87)))
RGB_W, RGB_H = 320, 240
FX = RGB_W / (2 * math.tan(math.radians(41)))
CX, CY = (RGB_W - 1) / 2., (RGB_H - 1) / 2.


def track_error(x, y):
    return np.hypot(np.maximum(np.abs(x) - HALF, 0), y - RADIUS) - RADIUS


def clearance(x, y):
    left, bottom, right, top = BOUNDS
    d = min(x - left, right - x, y - bottom, top - y)
    for x0, y0, x1, y1 in BOXES:
        d = min(d, math.hypot(max(0, x0 - x, x - x1), max(0, y0 - y, y - y1)))
    return d


@lru_cache(maxsize=2)
def _rays(tof):
    if tof:
        w, h = 100, 100
        fx, fy = 50 / math.tan(math.radians(31)), 50 / math.tan(math.radians(24.15))
    else:
        w, h, fx, fy = RGB_W, RGB_H, FX, FX
    u = ((w - 1) / 2 - np.arange(w, dtype=np.float32))[None, :] / fx
    v = ((h - 1) / 2 - np.arange(h, dtype=np.float32))[:, None] / fy
    return u, v


def _render(x, y, yaw, tilt, tof):
    # camera right = -body left, optical depth along Z, not Euclidean range.
    u, v = _rays(tof)
    cf, sf = math.cos(tilt), math.sin(tilt)
    cy, sy = math.cos(yaw), math.sin(yaw)
    f, dz = cf - v * sf, sf + v * cf
    dx, dy = f * cy - u * sy, f * sy + u * cy
    ix = 1 / np.where(np.abs(dx) < 1e-7, 1e-7, dx)
    iy = 1 / np.where(np.abs(dy) < 1e-7, 1e-7, dy)
    a, b, c, d = BOUNDS
    wall = np.minimum(np.maximum((a - x) * ix, (c - x) * ix),
                      np.maximum((b - y) * iy, (d - y) * iy))
    for x0, y0, x1, y1 in BOXES:
        xa, xb = (x0 - x) * ix, (x1 - x) * ix
        ya, yb = (y0 - y) * iy, (y1 - y) * iy
        enter = np.maximum(np.minimum(xa, xb), np.minimum(ya, yb))
        leave = np.minimum(np.maximum(xa, xb), np.maximum(ya, yb))
        wall = np.where((enter > 0) & (leave >= enter), np.minimum(enter, wall), wall)
    ground = -HEIGHT / np.minimum(dz, -1.e-6)
    roof = (1.6 - HEIGHT) / np.maximum(dz, 1.e-6)
    depth = np.minimum(np.minimum(wall, ground), roof)
    if tof:
        return np.where((depth >= .2) & (depth <= 2.5), np.rint(depth * 1000), 0).astype(np.uint16)
    wx, wy, wz = x + depth * dx, y + depth * dy, HEIGHT + depth * dz
    floor = ground < wall
    seam = (np.abs(wx * 2 - np.rint(wx * 2)) < .007) | (np.abs(wy * 2 - np.rint(wy * 2)) < .007)
    rail = (wz > .096) & (wz < .11)
    light = np.clip(1.0 - depth * .105 + .06 * wz, .45, 1.)
    shade = np.where(floor, np.where(seam, 88, 64), np.where(rail, 46, 99)) * light
    rgb = np.empty((RGB_H, RGB_W, 3), dtype=np.uint8)
    rgb[..., 0] = shade * .73
    rgb[..., 1] = shade * .93
    rgb[..., 2] = shade
    rgb[floor & (np.abs(track_error(wx, wy)) < TRACK_WIDTH / 2)] = (245, 236, 201)
    for axis, plane, centre, z, r, colour in SIGNS:
        face, lateral = (wx, wy) if axis == 0 else (wy, wx)
        hit = (np.abs(face - plane) < .0002)
        dist2 = (lateral - centre) ** 2 + (wz - z) ** 2
        rgb[hit & (dist2 < (1.18 * r) ** 2)] = (29, 34, 39)
        rgb[hit & (dist2 < r * r)] = colour
    return rgb


def camera(x, y, yaw, pan=0., tilt=0.):
    return _render(x, y, yaw + pan, tilt, False)


def tof100(x, y, yaw, pan=0., tilt=0.):
    return _render(x, y, yaw + pan, tilt, True)


def false_colour(depth):
    lut = np.clip(255 - depth.astype(np.float32) * .098, 1, 254).astype(np.uint8)
    image = cv2.applyColorMap(lut, cv2.COLORMAP_TURBO)[:, :, ::-1].copy()
    image[(depth == 0) | (depth == 65535)] = (23, 29, 40)
    return image


def jpg(image, quality=82):
    ok, data = cv2.imencode(".jpg", cv2.cvtColor(image, cv2.COLOR_RGB2BGR),
                             [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise ValueError("JPEG 编码失败")
    return data.tobytes()

