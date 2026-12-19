"""Board-compatible RGB perception. No map or ground-truth trajectory inputs."""
from math import atan2, cos, sin, isfinite
import duck_env  # noqa: F401
import cv2
import numpy as np
from arena import HEIGHT, FX, CX, CY, RGB_W, RGB_H
from head_tracking import HeadTracker
from track_vision import detect_track, red_center


def limit(x, bound):
    if not isfinite(x):
        raise ValueError("non-finite control")
    return min(bound, max(-bound, x))


def _ground(u, v, pan, tilt):
    # Project a measured image point back onto the horizontal floor.
    l, up = (CX - u) / FX, (CY - v) / FX
    dz = sin(tilt) + cos(tilt) * up
    if dz > -.1:
        return None
    f = cos(tilt) - up * sin(tilt)
    scale = -HEIGHT / dz
    return (scale * (f * cos(pan) - l * sin(pan)),
            scale * (f * sin(pan) + l * cos(pan)))


def line(rgb, pan, tilt, form, *, dark=False):
    """Board scan + perspective-aware pure pursuit. Insist on both edges."""
    if rgb.shape != (RGB_H, RGB_W, 3) or rgb.dtype != np.uint8:
        raise ValueError("RGB888 frame of the calibrated size required")
    small = cv2.resize(rgb, (160, 120), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
    # Bright course strip against a dark surface. Reject coloured wall markers.
    if not dark:
        gray[np.ptp(small, axis=2) > 65] = 0
    for ahead in (.80, .87, .74):
        hit = detect_track(gray.tobytes(), 160, 120, lookahead=ahead, dark=dark)
        if hit is None or hit.left is None or hit.right is None:
            continue
        if not 4 <= hit.right - hit.left <= 65:
            continue
        u, v = hit.left + hit.right + .5, hit.row * 2 + .5
        target = _ground(u, v, pan, tilt)
        if target is None:
            continue
        x, y = target
        if not .12 < x < 1.35:
            continue
        k = 2 * y / (x * x + y * y)
        speed = .215 if form == "walk" else .235
        speed = min(speed, .47 / max(abs(k), .01))
        return {"vx": speed, "wz": limit(speed * k, .55), "error_px": round(u - CX, 2),
                "marker": [u, v], "edges": [hit.left * 2, hit.right * 2 + 1, v],
                "reason": "双边界已锁定", "ok": True}
    return {"vx": 0., "wz": 0., "marker": None, "edges": None, "error_px": None,
            "reason": "赛道边界不完整，已停车", "ok": False}


class Gimbal:
    def __init__(self):
        self.tracker = HeadTracker()

    def lock(self, rgb, stamp):
        sub = cv2.resize(rgb, (160, 120), interpolation=cv2.INTER_AREA)
        target = red_center(sub.tobytes(), 160, 120)
        if target is not None:
            self.tracker.update(stamp, *target, now=stamp)
        _, pitch, yaw, _ = self.tracker.pose(stamp).head
        pixel = None if target is None else [(target[0] + 1) * CX, (target[1] + 1) * CY]
        return {"pan": yaw, "tilt": -pitch, "marker": pixel,
                "reason": "跟踪红色标志" if pixel else "未见红色标志，云台回中"}


def forward_range(depth, tilt=0.):
    """Close obstacle check over a narrow central cone, excluding the floor."""
    if depth.shape != (100, 100):
        return None
    middle_y = max(6, min(93, round(49.5 + 111.5 * sin(tilt) / cos(tilt))))
    band = depth[middle_y - 6:middle_y + 6, 34:66]
    valid = band[(band >= 200) & (band <= 2500)]
    return None if valid.size < 6 else float(np.percentile(valid, 5)) * .001

