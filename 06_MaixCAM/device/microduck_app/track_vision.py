"""Track geometry adapted from project新/code/camera.c for a gray crop."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Track:
    row: int
    left: int
    right: int
    error_px: float
    white_column: int


# project新/code/camera.c: track_width_lut, full widths at 188x120.
WIDTH_LUT = (12, 12, 13, 13, 14, 14, 15, 15, 16, 17, 17, 18, 19, 19, 20, 21, 22, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 36, 37, 38, 40, 41, 43, 44, 46, 47, 49, 51, 53, 55, 57, 59, 61, 63, 65, 67, 70, 72, 75, 77, 80, 83, 86, 89, 92, 95, 99, 102, 106, 110, 114, 118, 122, 127, 131, 136, 141, 147, 152, 158, 164, 170, 177, 184, 188, 188, 188, 188, 188, 188, 188, 188, 188, 188, 188, 188, 188, 188, 188, 188, 188, 188, 188, 188, 188, 188, 188, 188, 188, 188, 188, 188, 188, 188, 188, 188, 188, 188, 188, 188, 188, 188, 188, 188, 188, 188, 188)

def sample_rgb3(rgb, w, h):
    if len(rgb) != w*h*3:
        raise ValueError("expected RGB888")
    sw = (w+2)//3
    sh = (h+2)//3
    out = bytearray(sw*sh*3)
    for sy, y in enumerate(range(0,h,3)):
        for c in range(3):
            out[sy*sw*3+c:(sy+1)*sw*3:3] = rgb[y*w*3+c:(y+1)*w*3:9]
    gray = bytes((77*r+150*g+29*b)>>8 for r,g,b in zip(out[0::3],out[1::3],out[2::3]))
    return bytes(out), gray, sw, sh


def detect_track(gray, width, height, *, lookahead=0.58, dark=False, edges=None, source=None):
    """Scan every row. None denotes a missing measured edge (never the frame border)."""
    if len(gray) != width*height or not 0 <= lookahead <= 1:
        raise ValueError("invalid frame or lookahead")
    w,h,step = source or (width,height,1)
    if dark:
        gray = gray.translate(bytes(range(255,-1,-1)))
    cx=(w-1)/(2*step)
    last=cx
    rows={}
    for y in range(height-1,-1,-1):
        half=WIDTH_LUT[min(119,round(y*step*119/(h-1)))]*w/(188*step*2)
        row=gray[y*width:(y+1)*width]
        start=None
        choices=[]
        for x in range(width+1):
            if x<width and row[x]>=120:
                if start is None: start=x
            elif start is not None:
                l=start if start>0 else None
                r=x-1 if x<width else None
                size=x-start
                start=None
                if size<2 or (l is None and r is None): continue
                mid=(l+r)/2 if l is not None and r is not None else (l+half if l is not None else r-half)
                choices.append((abs(mid-last),mid,l,r))
        if choices:
            _,mid,l,r=min(choices,key=lambda c:c[0]); last=mid
            if edges is not None: edges.append((y,l,r,mid))
            rows[y]=Track(y,l,r,mid-cx,round(cx))
    target=round((h-1)*lookahead/step)
    nearby=[rows[y] for y in range(target-1,target+2) if y in rows]
    return sorted(nearby,key=lambda t:t.error_px)[len(nearby)//2] if len(nearby)>=2 else None


def red_center(rgb, width, height):
    """RGB888 port of the red landmark prototype in bench/maixcam_target_offset.cpp."""
    if width < 4 or height < 4 or len(rgb) != width * height * 3:
        return None
    sum_x = sum_y = count = 0
    min_x, min_y, max_x, max_y = width, height, 0, 0
    for y in range(0, height, 2):
        for x in range(0, width, 2):
            i = 3 * (y * width + x)
            r, g, b = rgb[i], rgb[i + 1], rgb[i + 2]
            if r >= 96 and r - g >= 55 and r - b >= 55 and g <= 100 and b <= 100:
                sum_x += x
                sum_y += y
                count += 1
                min_x, max_x = min(x, min_x), max(x, max_x)
                min_y, max_y = min(y, min_y), max(y, max_y)
    area = ((width + 1) // 2) * ((height + 1) // 2)
    box = ((max_x - min_x) // 2 + 1) * ((max_y - min_y) // 2 + 1)
    if count < 8 or count * 1000 < area or count * 4 > area or count * 3 < box:
        return None
    return (
        2 * (sum_x / count) / (width - 1) - 1,
        2 * (sum_y / count) / (height - 1) - 1,
    )


def red_offset(rgb, width, height):
    center = red_center(rgb, width, height)
    return None if center is None else center[0]


def native_red_detector(path):
    """Load the two-dimensional C++ color detector, when available."""
    import ctypes

    lib = ctypes.CDLL(str(path))
    detect = lib.microduck_red_center
    detect.argtypes = [
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_float),
    ]
    detect.restype = ctypes.c_int

    def get_center(rgb, width, height):
        center = (ctypes.c_float * 2)()
        result = detect(rgb, len(rgb), width, height, width * 3, center)
        return tuple(center) if result == 1 else None

    return get_center
