"""Bounded simulation point cloud. Input is optical depth, never the arena mesh."""
import threading
import math

import duck_env  # noqa: F401
import numpy as np
import arena

VERTEX = np.dtype([("xyz","<f4",3), ("rgb","u1",3)])
VOXEL = .035


class Cloud:
    def __init__(self):
        self.lock = threading.Lock()
        self.stride = 3
        v,u = np.mgrid[:100:self.stride,:100:self.stride].astype(np.float32)
        self.l = (49.5-u) * math.tan(math.radians(31))/50
        self.u = (49.5-v) * math.tan(math.radians(24.15))/50
        self.rgb_x = np.rint(arena.CX-arena.FX*self.l).astype(int)
        self.rgb_y = np.rint(arena.CY-arena.FX*self.u).astype(int)
        self.clear()

    def clear(self):
        with self.lock:
            self.cells = {}
            self.frames = 0

    def add(self, depth, rgb, x, y, yaw, pan=0., tilt=0.):
        d = depth[::self.stride, ::self.stride].astype(np.float32) * .001
        valid = (d >= .2) & (d <= 2.5) & np.isfinite(d)
        if not np.any(valid):
            return
        cy, sy = math.cos(yaw+pan), math.sin(yaw+pan)
        ct, st = math.cos(tilt), math.sin(tilt)
        v = d[valid]
        f = (ct - self.u[valid] * st) * v
        left = self.l[valid] * v
        z = arena.HEIGHT + (st + self.u[valid] * ct)*v
        wx, wy = x + cy*f - sy*left, y + sy*f + cy*left
        vertices = np.empty(len(v),dtype=VERTEX)
        xyz = vertices["xyz"]
        xyz[:,0],xyz[:,1],xyz[:,2] = wx,wy,z
        vertices["rgb"] = rgb[self.rgb_y[valid],self.rgb_x[valid]]
        ijk = np.floor(xyz/VOXEL + .5).astype(np.int32)
        keys = ijk[:,0] * 65536 + ijk[:,1] * 256 + ijk[:,2]
        # Bounds of the shared simulation keep the 8-bit component ranges disjoint.
        ok = np.all((ijk >= -120) & (ijk <= 120), axis=1)
        raw = vertices[ok].view("V15").ravel().tolist()
        items = dict(zip(keys[ok].tolist(), raw))
        with self.lock:
            self.cells.update(items)
            self.frames += 1

    def ply(self, preview=False):
        with self.lock:
            records = list(self.cells.values())
        if preview and len(records)>16000:
            records = records[::math.ceil(len(records)/16000)]
        header = ("ply\nformat binary_little_endian 1.0\n"
                  "comment MicroDuck simulated ToF; x forward, y left, z up, metres\n"
                  f"element vertex {len(records)}\nproperty float x\nproperty float y\nproperty float z\n"
                  "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
        return header.encode("ascii")+b"".join(records)

