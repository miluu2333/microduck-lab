"""Local ToF mapping and navigation for the two MicroDuck forms.

World +x forward at yaw 0, +y left, +z up. Angles in radians.
Depth is optical-axis Z (mm). Pose must be supplied by the caller.
No physical driver, network, simulator truth or training dependency.
"""
from __future__ import annotations

from collections import deque
import math
import time

import numpy as np


FORMS = {"walk": (0.16, 0.23), "roll": (0.20, 0.28)}
MAX_TURN = 0.55


def wrap(theta):
    return math.atan2(math.sin(theta), math.cos(theta))


def _bfs(free, start):
    """Four-neighbour, unit-cost BFS. Negative distance means unreachable."""
    h, w = free.shape
    r, c = start
    if not (0 <= r < h and 0 <= c < w and free[r, c]):
        return np.full((h, w), -1, dtype=np.int32)
    stride = w + 2
    pending = bytearray(np.pad(free, 1).tobytes())
    dist = [-1] * len(pending)
    source = (r+1) * stride + c+1
    todo = deque([source])
    pending[source] = 0
    dist[source] = 0
    while todo:
        k = todo.popleft()
        step = dist[k] + 1
        for z in (k+1, k-1, k+stride, k-stride):
            if pending[z]:
                pending[z] = 0
                dist[z] = step
                todo.append(z)
    return np.asarray(dist, dtype=np.int32).reshape(h+2, w+2)[1:-1, 1:-1]


def _backtrack(dist, start, end):
    """Break shortest-path ties towards the direct segment."""
    if dist[end] < 0:
        return []
    path = [end]
    while path[-1] != start:
        r, c = path[-1]
        prev = int(dist[r, c])-1
        options = ((r-1,c), (r+1,c), (r,c-1), (r,c+1))
        path.append(min((p for p in options
                         if 0 <= p[0] < dist.shape[0] and 0 <= p[1] < dist.shape[1]
                         and dist[p] == prev),
                        key=lambda p: (p[0]-start[0])**2 + (p[1]-start[1])**2))
    return path[::-1]


def bfs_path(free, start, end):
    """Return one shortest path (row, col), including both ends, or []."""
    free = np.asarray(free, dtype=bool)
    if not (0 <= end[0] < free.shape[0] and 0 <= end[1] < free.shape[1]):
        return []
    return _backtrack(_bfs(free, start), start, end)


def _inflate(mask, radius):
    """Euclidean disk dilation in grid units, including fractional radii."""
    k = math.floor(radius)
    padded = np.pad(mask, k)
    h, w = mask.shape
    out = np.zeros_like(mask)
    for dy in range(-k, k+1):
        dx = math.floor(math.sqrt(max(0, radius**2 - dy**2)))
        span = padded[k+dy:k+dy+h, k-dx:k+w+dx]
        for shift in range(2*dx+1):
            out |= span[:, shift:shift+w]
    return out


def _sum_near(mask, n):
    """Number of candidate cells within a square neighbourhood."""
    a = np.pad(mask, ((n+1,n),(n+1,n))).cumsum(0, dtype=np.int32).cumsum(1)
    k = n*2+1
    return a[k:,k:] + a[:-k,:-k] - a[k:,:-k] - a[:-k,k:]


class Mapper:
    def __init__(self, *, bounds=(-3., -3., 3., 3.), resolution=0.05,
                 hfov_deg=62., vfov_deg=48.3, camera_height=0.32,
                 max_range=2.5, stale_seconds=1.5, intrinsics=None,
                 tracking_margin=0.):
        self.x0, self.y0, xmax, ymax = map(float, bounds)
        self.res = float(resolution)
        if not (self.res > 0 and xmax > self.x0 and ymax > self.y0
                and 0 < hfov_deg < 180 and 0 < vfov_deg < 180
                and 0 < camera_height and 0.2 < max_range <= 6 and 0 <= tracking_margin <= 1.):
            raise ValueError("Invalid geometry or depth range")
        self.w = round((xmax-self.x0)/self.res)
        self.h = round((ymax-self.y0)/self.res)
        self.camera_height = float(camera_height)
        self.max_range = float(max_range)
        self.stale_seconds = stale_seconds
        self.tracking_margin = float(tracking_margin)
        if intrinsics is None:
            intrinsics = (50/math.tan(math.radians(hfov_deg)/2),
                          50/math.tan(math.radians(vfov_deg)/2), 49.5, 49.5)
        fx, fy, cx, cy = intrinsics
        self._left = (cx-np.arange(100, dtype=np.float32)[None,:])/fx
        self._up = (cy-np.arange(100, dtype=np.float32)[:,None])/fy
        self.odds = np.zeros((self.h, self.w), dtype=np.int8)
        self._grid = np.zeros_like(self.odds, dtype=np.uint8)
        self._row, self._col = np.indices(self.odds.shape)
        self._visited = np.zeros_like(self.odds, dtype=bool)
        self._pose = (0., 0., 0.)
        self._ready = False
        self._stamp = 0.
        self._scan = 0.
        self._scan_yaw = None
        self._scanning = True
        self._surveyed = False
        self._form = 'walk'
        self._path = []
        self._goal = self._request = self._front = None
        self._frontiers = []
        self._reason = "等待深度帧"
        self.frames = 0

    def cell(self, x, y):
        return math.floor((y-self.y0)/self.res), math.floor((x-self.x0)/self.res)

    def world(self, r, c):
        return self.x0+(float(c)+0.5)*self.res, self.y0+(float(r)+0.5)*self.res

    def _inside(self, rc):
        return 0 <= rc[0] < self.h and 0 <= rc[1] < self.w

    def update(self, depth_mm, x, y, yaw, pan=0.0, tilt=0.0):
        """Fuse one valid observation. No returns (0/65535) never clear space."""
        self._ready = False
        a = np.asarray(depth_mm)
        if a.shape != (100, 100):
            raise ValueError("Expected 100x100 optical depth, in mm")
        if not all(math.isfinite(t) for t in (x,y,yaw,pan,tilt)):
            return False
        self._pose = tuple(map(float, (x,y,yaw)))
        if not self._inside(self.cell(x,y)):
            return False
        d = a.astype(np.float32)*0.001
        ct, st = math.cos(tilt), math.sin(tilt)
        fwd = d * (ct - self._up*st)
        left = d * self._left
        z = self.camera_height + d * (st + self._up*ct)
        # Short returns are only used for braking. Never grant free space
        # for out-of-range readings or missing returns.
        valid = np.isfinite(d) & (a >= 25) & (a <= round(1000*self.max_range)) & (fwd > 0)
        valid &= (z >= -0.10) & (z <= 0.48)
        # One vertically supported obstacle per column prevents rays over a
        # low obstacle from clearing the floor behind it. No pixel vote bias.
        near = valid & (z > 0.06) & (d <= self.max_range)
        agree = near[1:] & near[:-1] & (np.abs(d[1:]-d[:-1]) < 0.08)
        hit = np.zeros_like(near)
        hit[1:] |= agree
        hit[:-1] |= agree
        valid &= (a >= 200) | hit
        cols = np.flatnonzero(valid.any(axis=0))
        if len(cols) < 5:
            return False
        occ = hit.any(axis=0)[cols]
        dist = np.hypot(fwd, left)
        near_row = np.argmin(np.where(hit, dist, np.inf), axis=0)
        far_row = np.argmax(np.where(valid, dist, -np.inf), axis=0)
        rows = np.where(occ, near_row[cols], far_row[cols])
        f, l = fwd[rows,cols], left[rows,cols]
        radius = dist[rows,cols]
        occ &= radius <= self.max_range
        scale = np.minimum(1., self.max_range / np.maximum(radius, 1.e-6))
        cy, sy = math.cos(yaw+pan), math.sin(yaw+pan)
        dx, dy = scale*(f*cy-l*sy), scale*(f*sy+l*cy)
        count = math.ceil(float(np.hypot(dx,dy).max())/(self.res*0.55))+1
        alpha = np.linspace(0., 1., count, dtype=np.float64)[None,:]
        rr = np.floor((y-self.y0+dy[:,None]*alpha)/self.res).astype(np.int32)
        cc = np.floor((x-self.x0+dx[:,None]*alpha)/self.res).astype(np.int32)
        inside = (rr>=0) & (rr<self.h) & (cc>=0) & (cc<self.w)
        visible = np.zeros_like(self.odds, dtype=bool)
        measured = inside & (a[rows,cols,None] >= 200)
        visible[rr[measured], cc[measured]] = True
        endpoints = occ & inside[:, -1]
        blocked = np.zeros_like(visible)
        blocked[rr[endpoints,-1],cc[endpoints,-1]] = True
        free = visible & ~blocked
        # A wall exactly on a cell boundary jitters between neighbours after
        # mm quantization. Do not erase the other half of that wall while
        # nearby endpoints still support it. Empty rays elsewhere can clear it.
        free &= (self.odds <= 0) | ~_inflate(blocked, math.sqrt(2))
        # A grazing ray can cross a corner cell while the object itself is
        # just outside the image. Only clear established obstacles when the
        # whole cell is inside the horizontal field, not on its moving edge.
        old_r, old_c = np.nonzero(free & (self.odds > 0))
        if len(old_r):
            ex = self.x0+(old_c+.5)*self.res-x
            ey = self.y0+(old_r+.5)*self.res-y
            forward, lateral = ex*cy+ey*sy, ey*cy-ex*sy
            visible_half = min(self._left[0,0], -self._left[0,-1])
            free[old_r,old_c] &= abs(lateral)+self.res < forward*visible_half
        self.odds[free] = np.maximum(-7, self.odds[free]-2)
        self.odds[blocked] = np.clip(self.odds[blocked]+4, 4, 11)
        self._stamp = time.monotonic()
        self.frames += 1
        self._ready = True
        if self._scanning:
            if self._scan_yaw is not None:
                self._scan += wrap(yaw - self._scan_yaw)
                self._scan = max(0., min(math.tau, self._scan))
            self._scan_yaw = yaw
        self._refresh()
        return True

    def _refresh(self):
        hit = self.odds > 0
        # One grid diagonal for quantization, 2 cm for tracking error.
        # Reserve extra turning/drift room where it exists. Taper only
        # this optional allowance in a narrow passage, never the base rim.
        extra = 0.
        if self.tracking_margin:
            approach = .325 if self._form == "roll" else .275
            extra = min(self.tracking_margin,max(0.,self._precise_clearance(*self._pose[:2])-approach))
        radius = (FORMS[self._form][0]+0.02+extra)/self.res+math.sqrt(2)
        danger = _inflate(hit, radius)
        edge = int(math.ceil(radius-0.5))
        danger[:edge] = danger[-edge:] = True
        danger[:,:edge] = danger[:,-edge:] = True
        self._grid[:] = self.odds < 0
        self._grid[danger] = 3
        self._grid[hit] = 2
        # Once the initial survey is complete, keep the body (not just
        # its centre) out of blind corners. Never write the expanded
        # footprint into the measurement map. It is an approach boundary.
        self._unseen = self._grid == 0
        if self._surveyed:
            forbidden = _inflate(self.odds == 0, FORMS[self._form][0]/self.res+math.sqrt(2))
            self._grid[forbidden & (self._grid == 1)] = 3
            self._approach = forbidden & ~danger
        else:
            self._approach = self._unseen

    @property
    def survey_angle(self):
        """Integrated base yaw in the current survey, in radians."""
        return self._scan if self._scanning else None

    def _begin_scan(self, yaw):
        self._scan, self._scan_yaw, self._scanning = 0., yaw, True
        self._path, self._front, self._goal = [], None, None

    def _cmd(self, reason, vx=0., wz=0.):
        self._reason = reason
        return {"vx":float(vx), "vy":0., "wz":float(wz), "reason":reason}

    def _choose(self, dist, request):
        known = dist >= 0
        unknown = self._approach
        edge = np.zeros_like(known)
        edge[:-1] |= unknown[1:]
        edge[1:] |= unknown[:-1]
        edge[:,:-1] |= unknown[:,1:]
        edge[:,1:] |= unknown[:,:-1]
        gain = _sum_near(self._unseen, max(2, round(0.5/self.res)))
        candidates = edge & known & ~self._visited & (gain >= 8)
        rr, cc = np.nonzero(candidates)
        self._frontiers = [self.world(r,c) for r,c in zip(rr[::max(1,len(rr)//80+1)],
                                                          cc[::max(1,len(cc)//80+1)])]
        if request is not None and known[request]:
            self._front = None
            return request
        if not len(rr):
            return None
        # Stick with a reachable scan site until it is explored.
        if self._front is not None and candidates[self._front]:
            return self._front
        score = dist[rr,cc]*self.res - 0.006 * gain[rr,cc]
        if request is not None:
            score += 1.7*self.res*np.hypot(rr-request[0],cc-request[1])
        pick = int(np.argmin(score))
        self._front = int(rr[pick]), int(cc[pick])
        return self._front

    def _clear_segment(self, x, y, tx, ty):
        """Visit every crossed cell. Check both neighbours at an exact corner."""
        r,c = self.cell(x,y)
        end = self.cell(tx,ty)
        dx,dy = tx-x,ty-y
        sx = 1 if dx>0 else -1
        sy = 1 if dy>0 else -1
        u = ((self.x0+(c+(sx>0))*self.res-x)/dx) if dx else math.inf
        v = ((self.y0+(r+(sy>0))*self.res-y)/dy) if dy else math.inf
        du = self.res/abs(dx) if dx else math.inf
        dv = self.res/abs(dy) if dy else math.inf
        while (r,c) != end:
            if r == end[0]:
                u_first = True
            elif c == end[1]:
                u_first = False
            else:
                if abs(u-v)<1e-8 and (self._grid[r,c+sx]!=1 or self._grid[r+sy,c]!=1):
                    return False
                u_first = u < v
            if u_first:
                c += sx
                u += du
            else:
                r += sy
                v += dv
            if not self._inside((r,c)) or self._grid[r,c] != 1:
                return False
        return True

    def _visible_waypoint(self, x, y):
        for rc in reversed(self._path[1:]):
            tx, ty = self.world(*rc)
            if math.hypot(tx-x, ty-y) > .45:
                continue
            if self._clear_segment(x,y,tx,ty):
                return tx, ty
        return None

    def _precise_clearance(self, x, y):
        """Actual subcell pose to nearest occupied cell rectangle or map edge."""
        rr, cc = np.nonzero(self.odds > 0)
        dx = np.maximum(0., np.abs(self.x0+(cc+.5)*self.res-x)-self.res/2)
        dy = np.maximum(0., np.abs(self.y0+(rr+.5)*self.res-y)-self.res/2)
        edge = min(x-self.x0, self.x0+self.w*self.res-x, y-self.y0, self.y0+self.h*self.res-y)
        return float(np.min(np.hypot(dx,dy),initial=edge))

    def plan(self, x, y, yaw, form='walk', goal=None):
        """Body-frame velocity intent. Initial autonomous sweep uses measured yaw."""
        self._path, self._goal, self._frontiers = [], None, []
        if not all(math.isfinite(t) for t in (x,y,yaw)):
            return self._cmd("位姿无效")
        self._pose = tuple(map(float,(x,y,yaw)))
        if form not in FORMS:
            return self._cmd("形态无效")
        if form != self._form:
            self._form, self._front = form, None
            self._refresh()
        if not self._ready:
            return self._cmd("深度无效")
        if self.stale_seconds is not None and time.monotonic()-self._stamp > self.stale_seconds:
            return self._cmd("深度超时")
        start = self.cell(x,y)
        if not self._inside(start):
            return self._cmd("位置超出地图")
        if goal is not None and (len(goal)!=2 or not all(math.isfinite(v) for v in goal)):
            return self._cmd("目标无效")
        target = tuple(map(float,goal)) if goal is not None else None
        if target != self._request:
            self._front = None
            self._visited[:] = False
            if target is None:
                self._begin_scan(yaw)
            self._request = target
        request = self.cell(*target) if target is not None else None
        if request is not None:
            if not self._inside(request):
                return self._cmd("目标超出地图")
            if self._grid[request] in (2,3) and not self._approach[request]:
                return self._cmd("目标位于障碍或保护区")
        traversable = self._grid == 1
        # A new observation can put just the quantization padding over the
        # current position. Allow departure only from the exact measured
        # point when the footprint + 2 cm still fits. Preserve all other
        # blocked cells. Never change the displayed grid or evidence.
        in_padding = not traversable[start]
        if in_padding:
            if self.odds[start] >= 0 or self._precise_clearance(x,y) <= FORMS[form][0]+.02:
                return self._cmd("当前净空不足")
            traversable[start] = True
        dist = None
        if request is not None and self._grid[request] == 1:
            dist = _bfs(traversable, start)
            if dist[request] >= 0:
                self._scanning = False
        if self._scanning:
            if self._scan < math.tau - 0.02:
                return self._cmd("原地扫描", wz=MAX_TURN)
            self._scanning = False
            if not self._surveyed:
                self._surveyed = True
                self._refresh()
                return self.plan(x,y,yaw,form,goal)
            self._visited |= np.hypot(self._row-start[0],self._col-start[1])*self.res < .32
        if dist is None:
            dist = _bfs(traversable, start)
        dest = self._choose(dist, request)
        if dest is None:
            if in_padding and np.count_nonzero(dist >= 0) == 1:
                return self._cmd("当前净空不足")
            return self._cmd("目标暂不可达" if request is not None else "可达前沿已探索")
        self._path = _backtrack(dist,start,dest)
        self._goal = target if request == dest else self.world(*dest)
        tx,ty = self._goal
        distance = math.hypot(tx-x, ty-y)
        if request == dest and distance < .08:
            return self._cmd("已到达")
        if self._front is not None and distance < .15:
            self._begin_scan(yaw)
            return self._cmd("前沿扫描", wz=MAX_TURN)
        waypoint = self._visible_waypoint(x,y)
        if waypoint is None:
            return self._cmd("路径被阻挡")
        error = wrap(math.atan2(waypoint[1]-y, waypoint[0]-x)-yaw)
        wz = min(MAX_TURN, max(-MAX_TURN, 2.2*error))
        if abs(error) > .28:
            return self._cmd("转向路径", wz=wz)
        vx = FORMS[form][1]
        if form == 'roll':
            # Limit speed in turns and when the next visible segment is
            # short. Pure pursuit curvature = 2 sin(error) / look.
            look = math.hypot(waypoint[0]-x,waypoint[1]-y)
            vx = min(vx, distance*1.1, look*.70, MAX_TURN*look/(2*abs(math.sin(error))+.001))
        # Check the next command horizon along the actual heading.
        lookahead = min(.4*vx, math.hypot(waypoint[0]-x, waypoint[1]-y))
        if not self._clear_segment(x,y,x+lookahead*math.cos(yaw),y+lookahead*math.sin(yaw)):
            return self._cmd("前方净空不足", wz=wz)
        if in_padding:
            # Sample spacing <= 1 cm, add half a sample to the clearance.
            for s in np.linspace(0.,lookahead,math.ceil(lookahead/.01)+1):
                if self._precise_clearance(x+s*math.cos(yaw),y+s*math.sin(yaw)) <= FORMS[form][0]+.025:
                    return self._cmd("前方净空不足", wz=wz)
        return self._cmd("跟踪目标" if request == dest else "接近前沿", vx=vx, wz=wz)

    def snapshot(self):
        def xy(point):
            return None if point is None else [round(float(v),4) for v in point]
        return {"width":self.w, "height":self.h, "resolution":self.res,
                "origin":[self.x0,self.y0], "pose":xy(self._pose),
                "grid":[row.decode("ascii") for row in (self._grid+48).view(f"S{self.w}").ravel()],
                "goal":xy(self._goal), "requested_goal":xy(self._request),
                "path":[xy(self.world(*rc)) for rc in self._path],
                "frontiers":[xy(p) for p in self._frontiers],
                "coverage":float(np.count_nonzero(self.odds)/self.odds.size),
                "reason":self._reason,"frames":self.frames,
                "scan_progress":round(self._scan/math.tau,4)}

