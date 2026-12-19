"""Rectilinear depth adapter for a level-floor calibration rig, not a safety certification.

Input is optical-axis depth in mm, not slant range. Camera is pitched down
about its optical x-axis; camera height is relative to the stationary floor.
"""
from dataclasses import dataclass
from math import cos, sin, isfinite
from contracts import Reading


@dataclass(frozen=True)
class Calibration:
    fx: float
    fy: float
    cx: float
    cy: float
    height_m: float
    pitch_rad: float


def assess(depth, c, seq, age_s, *, stop_m=.25, width_m=.34):
    """Evaluate one centered view; turn-and-scan supplies other directions.

    Require support evidence across a machine-width rectangle between 7 cm
    ahead and the proposed stopping limit. This deliberately fails closed
    when the camera mounting leaves a blind spot or the image is too sparse.
    """
    unknown = Reading(seq, age_s, False, False, 0., 0.)
    if (not all(isfinite(x) for x in (c.fx,c.fy,c.cx,c.cy,c.height_m,c.pitch_rad,stop_m,width_m))
        or min(c.fx,c.fy,c.height_m,width_m) <= 0 or stop_m <= .10
        or not 0 <= age_s <= .25):
        return unknown
    if not depth or not depth[0] or any(len(row) != len(depth[0]) for row in depth):
        return unknown
    pit, cp = sin(c.pitch_rad), cos(c.pitch_rad)
    cells = set()
    blocked = False
    for v, row in enumerate(depth):
        dy = (v-c.cy)/c.fy
        for u, mm in enumerate(row):
            if type(mm) not in (int,float) or not 40 <= mm <= 4000:
                continue
            z = mm*.001
            x = z*(u-c.cx)/c.fx
            forward = z*(cp-dy*pit)
            above = c.height_m-z*(pit+dy*cp)
            if forward <= 0 or abs(x) > width_m/2:
                continue
            if forward <= stop_m+.02 and .035 < above < .50:
                blocked = True
            if .07 <= forward <= stop_m and abs(above) <= .018:
                ix = min(3,int((x+width_m/2)/width_m*4))
                iy = min(2,int((forward-.07)/(stop_m-.07)*3))
                cells.add((ix,iy))
    if blocked:
        return Reading(seq, age_s, True, True, 0., 0.)
    if len(cells) != 12:
        return unknown
    return Reading(seq, age_s, True, True, width_m, stop_m)
