"""Camera-in-the-loop bearing for the visual stage (25 Hz, 3-frame dropout).

Mirrors ../probe.py: the ideal stabilised camera from ../vision.py renders the
flat road from the true pose, `detect_wide_road` finds the preview point and the
pixel offset becomes a horizontal bearing in radians. The truth error is still
what the reward and the evaluator use; only the actor's direction slot is fed
from the camera.

Only the `track` mode is visual: a heading step or a push level is an operator
command, not something a camera can measure. Other modes keep the truth command.

Cost: one 160x120 numpy image per tracking env every second control step. That is
the reference implementation, not a vectorised approximation, so it is slow; it
is only reached with ROLLER_VISION=1. NOT EXERCISED IN A RUN YET.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

LOST_LIMIT = 3          # consecutive lost frames that withdraw push and steering
SMOOTH = 0.6            # previous estimate weight (matches probe.py)

_vision = None


def _module():
    global _vision
    if _vision is None:
        app = Path(__file__).resolve().parent.parent.parent   # maixcam_training
        for extra in (app, app / "unity_track"):
            if str(extra) not in sys.path:
                sys.path.insert(0, str(extra))
        import vision  # noqa: E402  (needs the path fix above)

        _vision = vision
    return _vision


def estimate(term, truth: torch.Tensor):
    """Return (observed heading error, consecutive lost frames) for every env.

    Called once per control step; it only refreshes every second step so the
    camera runs at 25 Hz while the policy runs at 50 Hz.
    """
    if not hasattr(term, "vis_est"):
        term.vis_est = truth.clone()
        term.lost.fill_(0)
    vision = _module()
    track = term.plan.index("track") & term.tick.remainder(2).eq(0)
    if not bool(track.any()):
        return term.vis_est, term.lost
    xy = term._xy()
    yaw = term._yaw()
    radius = term.plan.radius
    curvature = torch.where(radius.abs() > 1e-6, 1.0 / radius,
                            torch.zeros_like(radius))
    for i in torch.nonzero(track, as_tuple=False).flatten().tolist():
        frame = vision.road_image(float(xy[i, 0]), float(xy[i, 1]), float(yaw[i]),
                                  float(curvature[i]))
        reading = vision.bearing(frame)
        if reading is None:
            term.lost[i] = int(term.lost[i]) + 1
            continue
        term.lost[i] = 0
        term.vis_est[i] = SMOOTH * float(term.vis_est[i]) + (1.0 - SMOOTH) * reading
    return term.vis_est, term.lost


def describe() -> dict:
    return dict(sample_hz=25, lost_limit=LOST_LIMIT, smoothing=SMOOTH,
                source="../vision.py road_image + bearing (ideal stabilised camera)")
