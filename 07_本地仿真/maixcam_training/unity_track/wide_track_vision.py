"""Opt-in detector for the wide white road in the Unity training track."""
from dataclasses import dataclass


@dataclass(frozen=True)
class RoadReading:
    row: int
    left: int
    right: int
    error_px: float
    near_error_px: float
    heading_px: float


def detect_wide_road(gray, width, height, *, lookahead=0.58):
    """Track the closest white corridor starting below the requested image row."""
    if len(gray) != width * height or width < 24 or height < 24:
        raise ValueError('expected packed grayscale image')
    first = round((height - 1) * 0.38)
    last = round((height - 1) * 0.92)
    requested = round((height - 1) * lookahead)
    sample = sorted(gray[first*width:last*width:7])
    dark, light = sample[len(sample) // 10], sample[len(sample) * 97 // 100]
    if light - dark < 24:
        return None
    cutoff = (light + dark) // 2
    middle = (width - 1) / 2
    center = middle
    trace = []
    for row in range(last, first - 1, -1):
        line = gray[row*width:(row+1)*width]
        runs = []
        start = None
        for x, lightness in enumerate(line):
            if lightness >= cutoff and start is None:
                start = x
            if start is not None and (lightness < cutoff or x == width-1):
                end = x - (lightness < cutoff)
                if end - start >= 7:
                    runs.append((start, end))
                start = None
        if not runs:
            if len(trace) >= 3:
                break
            continue
        lo, hi = min(runs, key=lambda run: (max(run[0]-center, center-run[1], 0),
                                            abs((run[0]+run[1])/2-center)))
        current = (lo + hi) / 2
        if lo == 0 or hi == width-1:
            continue
        if trace and abs(current-center) > width * .15:
            break
        center = current
        trace.append((row, lo, hi, center))
    if len(trace) < 4:
        return None
    row, lo, hi, center = min(trace, key=lambda item: abs(item[0]-requested))
    near = sum(item[3] for item in trace[:4]) / 4
    return RoadReading(row, lo, hi, center-middle, near-middle, center-near)
