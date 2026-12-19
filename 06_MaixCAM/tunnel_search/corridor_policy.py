"""Local corridor policy. No world XY, destination ID, route lengths or graph input."""
import math

def wrap(a):return math.atan2(math.sin(a),math.cos(a))

def correction(left,right):
    if not all(math.isfinite(r) and .02<r<4 for r in (left,right)):raise ValueError('invalid side view')
    # Do not chase an open branch. Only center against a plausible pair of walls.
    if max(left,right)>.56:return 0.
    return max(-.48,min(.48,math.atan2((left-right)/2,.18)))

def new_station(current,observed):return bool(observed and current and observed!=current)
