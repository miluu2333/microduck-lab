"""Synthetic depth image from ray intersections; no hardware calibration implied."""
import math
from depth_frame import Calibration

C = Calibration(52., 52., 47.5, 35.5, .15, .95)


def scene(*, floor=True, wall=False, dropout=False):
    """Ray/plane intersections, not precomputed clearance flags."""
    rows=[]
    for v in range(72):
        row=[]
        dy=(v-C.cy)/C.fy
        forward=math.cos(C.pitch_rad)-dy*math.sin(C.pitch_rad)
        down=math.sin(C.pitch_rad)+dy*math.cos(C.pitch_rad)
        for u in range(96):
            f=C.height_m/down if down>0 else 9
            if not floor and f*forward>.14: f=9
            if wall and forward>0:
                z=.18/forward
                if .0<C.height_m-z*down<.5:f=min(f,z)
            row.append(None if f>4 or dropout else round(f*1000))
        rows.append(row)
    return rows


