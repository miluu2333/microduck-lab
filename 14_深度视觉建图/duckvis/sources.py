"""数据源：合成 / 回放 / 实时（TCP）。三种源产出同样的 Frame，下游无感。"""

from __future__ import annotations

import socket
import threading
import time
from dataclasses import dataclass

import cv2
import numpy as np

from . import proto
from .sim import GaitParams, LookEvent, LoopWalker, Scene, build_corridor_scene, downsample_depth, render
from .types import Frame, Intrinsics, Pose


@dataclass
class SourceConfig:
    rgb_size: tuple[int, int] = (256, 192)
    depth_size: tuple[int, int] = (100, 100)
    fov_deg: float = 62.0
    fps: float = 15.0


class SyntheticSource:
    """合成数据源：带真值位姿，可关噪声/抖动做 A/B。"""

    def __init__(self, scene: Scene | None = None, walker: LoopWalker | None = None,
                 cfg: SourceConfig | None = None, seed: int = 0):
        self.cfg = cfg or SourceConfig()
        self.scene = scene or build_corridor_scene()
        self.walker = walker or LoopWalker(
            [(1.0, 1.0), (5.0, 1.0), (5.0, 4.0), (1.0, 4.0), (1.0, 1.0)],
            GaitParams(),
            look_events=[LookEvent(18.0, 21.0, yaw_deg=18.0), LookEvent(34.0, 37.0, pitch_deg=-12.0)],
        )
        w, h = self.cfg.rgb_size
        dw, dh = self.cfg.depth_size
        self.intr_rgb = Intrinsics.from_fov(w, h, self.cfg.fov_deg)
        # 深度用的**同一台相机**：焦距按分辨率等比缩放。
        # 不能直接 from_fov(100,100,62°)，那会把 4:3 的垂直视场当成了 62°，
        # 上边缘的天花板点会算高 10%（第一版 3D 图 z 冒到 3 m 的元凶）。
        self.intr_depth = self.intr_rgb.scaled(dw, dh)
        self.rng = np.random.default_rng(seed)

    def iter_frames(self, n: int | None = None, t0: float = 0.0):
        i = 0
        dt = 1.0 / self.cfg.fps
        while n is None or i < n:
            t = t0 + i * dt
            pose = self.walker.pose_at(t)
            rgb, depth_hi, _ = render(self.scene, pose, self.intr_rgb, rng=self.rng)
            depth = downsample_depth(depth_hi, self.intr_depth.w, self.intr_depth.h)
            gyro, accel = self.walker.gyro_accel(t, dt=dt)
            # 底盘会报的机体系速度：真值差分再转到机体系（含起伏/摆动）
            p0 = self.walker.pose_at(t - dt)
            v_world = (pose.t - p0.t) / dt
            body_vel = pose.R.T @ v_world
            yield Frame(ts=t, rgb=rgb, depth_mm=depth,
                        intr_rgb=self.intr_rgb, intr_depth=self.intr_depth,
                        gyro=gyro, accel=accel, seq=i, gt_pose=pose,
                        body_vel=body_vel.astype(np.float32))
            i += 1


class LiveSource:
    """从板端（或 tools/fake_board.py）收 TCP 帧。

    ``depth_fov`` 是 ToF 的 (水平, 垂直) 视场角。ToF 和 RGB 是两颗不同的镜头，
    不能拿 RGB 的内参去缩——这也是必须做一次标定的原因（见 docs/协议.md）。
    """

    def __init__(self, host: str, port: int = 8770, timeout: float = 8.0,
                 rgb_fov: float = 62.0, depth_fov: tuple[float, float] = (62.0, 62.0),
                 latest_only: bool = True):
        self.host, self.port = host, port
        self.sock = socket.create_connection((host, port), timeout=timeout)
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.intr_cache: dict[tuple[int, int], Intrinsics] = {}
        self.t_start = time.monotonic()
        self.depth_size: tuple[int, int] | None = None
        self.intr_depth: Intrinsics | None = None
        self.intr_rgb: Intrinsics | None = None
        self.rgb_fov = rgb_fov
        self.depth_fov = depth_fov
        self.latest_only = latest_only      # 处理不过来时只保留最新帧
        self.skipped = 0
        self._last_len = 0
        self.reconnects = 0
        self._need_resync = False
        # 先收一帧把内参定下来，否则下游拿不到尺寸
        self._pending = self._recv_frame()
        self.intr_rgb = Intrinsics.from_fov(self._pending.rgb.shape[1],
                                            self._pending.rgb.shape[0], rgb_fov)
        h, w = self._pending.depth_mm.shape
        self.intr_depth = Intrinsics.from_fov_xy(w, h, *depth_fov)

    def _payload(self) -> bytes:
        """取一条完整消息；断线自动重连，重连后的第一帧标记为不连续。"""
        if self.latest_only:
            payload, skipped = proto.recv_latest(self.sock, last_len=self._last_len)
            self.skipped += skipped
        else:
            payload = proto.recv_msg(self.sock)
        self._last_len = len(payload)
        return payload

    def _recv_frame(self) -> Frame:
        payload = self._payload()
        arrival = time.monotonic()
        msg = proto.decode_frame(payload)
        rgb = cv2.imdecode(np.frombuffer(msg["jpeg"], np.uint8), cv2.IMREAD_COLOR)
        depth = msg["depth_mm"]
        if depth is None:
            raise ValueError("frame without depth")
        disc = self._need_resync
        self._need_resync = False
        return Frame(ts=msg["ts_ms"] / 1000.0, rgb=rgb, depth_mm=depth,
                     intr_rgb=Intrinsics.from_fov(rgb.shape[1], rgb.shape[0], self.rgb_fov),
                     intr_depth=Intrinsics.from_fov_xy(depth.shape[1], depth.shape[0],
                                                       *self.depth_fov),
                     gyro=msg["gyro"], accel=msg["accel"], seq=msg["seq"],
                     arrival=arrival, discontinuity=disc, body_vel=msg.get("body_vel"))

    def _intr(self, w: int, h: int, fov: float) -> Intrinsics:
        key = (w, h)
        if key not in self.intr_cache:
            if w == h and self.depth_fov is not None and fov == self.rgb_fov:
                self.intr_cache[key] = Intrinsics.from_fov_xy(w, h, *self.depth_fov)
            else:
                self.intr_cache[key] = Intrinsics.from_fov(w, h, fov)
        return self.intr_cache[key]

    def close(self) -> None:
        try:
            self.sock.close()
        except OSError:
            pass

    def reconnect(self, retries: int = 60, delay: float = 0.5) -> bool:
        """断线重连。成功则把下一帧标成 discontinuity（时间戳不连续）。"""
        self.close()
        for i in range(retries):
            try:
                self.sock = socket.create_connection((self.host, self.port), timeout=5.0)
                self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                self._last_len = 0
                self._need_resync = True     # 下一帧打 discontinuity 标
                self.reconnects += 1
                print(f"[live] 重连成功（第 {self.reconnects} 次，等了 {i * delay:.1f}s）")
                return True
            except OSError:
                time.sleep(delay)
        return False

    def iter_frames(self, n: int | None = None, fov_deg: float | None = None):
        i = 0
        if self._pending is not None:
            yield self._pending
            self._pending = None
            i = 1
        while n is None or i < n:
            try:
                payload = self._payload()
            except (ConnectionError, OSError) as exc:
                print(f"[live] 断线（{type(exc).__name__}），开始重连...")
                if not self.reconnect():
                    raise ConnectionError("重连失败，放弃") from exc
                continue
            msg = proto.decode_frame(payload)
            rgb = cv2.imdecode(np.frombuffer(msg["jpeg"], np.uint8), cv2.IMREAD_COLOR)
            if rgb is None:
                continue
            depth = msg["depth_mm"]
            if depth is None:
                continue
            h, w = depth.shape
            if (self.intr_depth.h, self.intr_depth.w) != (h, w):
                self.intr_depth = Intrinsics.from_fov_xy(w, h, *self.depth_fov)
            ts = msg["ts_ms"] / 1000.0     # 必须用板端时钟：接收时刻会被缓冲/卡顿污染
            arrival = time.monotonic()
            disc = self._need_resync
            self._need_resync = False
            yield Frame(ts=ts, rgb=rgb, depth_mm=depth,
                        intr_rgb=self.intr_rgb, intr_depth=self.intr_depth,
                        gyro=msg["gyro"], accel=msg["accel"], seq=msg["seq"],
                        arrival=arrival, discontinuity=disc, body_vel=msg.get("body_vel"))
            i += 1


class DegradedSource:
    """在任意源外面套一层退化，用来量"实机会遇到但仿真默认没有"的情况。

    * ``dropout``：按比例把深度像素置 0（黑衣服、反光、量程外都会这样）；
    * ``extra_noise_mm``：额外的高斯噪声（强光/弱回波）；
    * ``max_range_m``：量程截断（远处直接无效）；
    * ``motion_blur_px``：RGB 水平运动模糊（转头快/曝光长）。

    故意只动**传感器数据**，不动真值位姿——这样才能分出"是估计变差了"还是"场景变了"。
    """

    def __init__(self, base, dropout: float = 0.0, extra_noise_mm: float = 0.0,
                 max_range_m: float | None = None, motion_blur_px: int = 0,
                 vel_noise: float = 0.0, vel_delay: int = 0, seed: int = 0):
        self.base = base
        self.dropout = dropout
        self.extra_noise_mm = extra_noise_mm
        self.max_range_m = max_range_m
        self.blur_px = int(motion_blur_px)
        self.vel_noise = vel_noise          # 底盘速度的噪声（m/s）
        self.vel_delay = int(vel_delay)     # 底盘速度的延迟（帧）
        self.rng = np.random.default_rng(seed)
        self._vbuf: list[np.ndarray] = []
        self.intr_rgb = getattr(base, "intr_rgb", None)
        self.intr_depth = getattr(base, "intr_depth", None)

    def _kernel(self) -> np.ndarray:
        k = np.zeros((1, self.blur_px), dtype=np.float32)
        k[0, :] = 1.0 / self.blur_px
        return k

    def iter_frames(self, n: int | None = None, **kw):
        kern = self._kernel() if self.blur_px > 1 else None
        for f in self.base.iter_frames(n, **kw):
            d = f.depth_mm
            if self.dropout > 0:
                d = d.copy()
                d[self.rng.random(d.shape) < self.dropout] = 0
            if self.max_range_m is not None:
                d = d.copy()
                d[d > int(self.max_range_m * 1000)] = 0
            if self.extra_noise_mm > 0:
                d = d.copy()
                nz = self.rng.normal(0.0, self.extra_noise_mm, d.shape)
                d = np.clip(d.astype(np.float32) + nz * (d > 0), 0, 65534).astype(np.uint16)
            f.depth_mm = d
            if kern is not None:
                f.rgb = cv2.filter2D(f.rgb, -1, kern)
            # 底盘速度：加噪声 + 延迟。真机上它是"上一帧算完才报"的，
            # 而且腿式里程计打滑时会偏 20–50%。
            if f.body_vel is not None and (self.vel_noise > 0 or self.vel_delay > 0):
                v = np.asarray(f.body_vel, dtype=np.float64).copy()
                if self.vel_noise > 0:
                    v = v + self.rng.normal(0.0, self.vel_noise, 3)
                self._vbuf.append(v)
                if self.vel_delay > 0:
                    keep = self.vel_delay + 1
                    if len(self._vbuf) > keep:
                        self._vbuf.pop(0)
                    v = self._vbuf[0] if len(self._vbuf) >= keep else self._vbuf[0]
                f.body_vel = v.astype(np.float32)
            yield f


class ReplaySource:
    """回放录制好的 .npz（内参一并存盘，换分辨率也能对上）。"""

    def __init__(self, path: str, fov_deg: float = 62.0):
        data = np.load(path)
        self.rgb = data["rgb"]
        self.depth = data["depth"]
        self.ts = data["ts"]
        self.gyro = data["gyro"]
        self.accel = data["accel"]
        hr, wr = self.rgb.shape[1:3]
        hd, wd = self.depth.shape[1:3]
        if "intr_rgb" in data and "intr_depth" in data:
            it = data["intr_rgb"]
            self.intr_rgb = Intrinsics(float(it[0]), float(it[1]), float(it[2]),
                                       float(it[3]), int(it[4]), int(it[5]))
            it = data["intr_depth"]
            self.intr_depth = Intrinsics(float(it[0]), float(it[1]), float(it[2]),
                                         float(it[3]), int(it[4]), int(it[5]))
        else:
            self.intr_rgb = Intrinsics.from_fov(wr, hr, fov_deg)
            self.intr_depth = self.intr_rgb.scaled(wd, hd)
        self.gt = data["gt_pose"] if "gt_pose" in data else None

    def __len__(self) -> int:
        return len(self.ts)

    def iter_frames(self, n: int | None = None, **_):
        upto = len(self) if n is None else min(n, len(self))
        for i in range(upto):
            gt = None
            if self.gt is not None:
                M = self.gt[i]
                gt = Pose.from_matrix(M)
            yield Frame(ts=float(self.ts[i]), rgb=self.rgb[i], depth_mm=self.depth[i],
                        intr_rgb=self.intr_rgb, intr_depth=self.intr_depth,
                        gyro=self.gyro[i], accel=self.accel[i], seq=i, gt_pose=gt)


class Recorder:
    """把帧流落盘成 .npz，用于回放和复现。"""

    def __init__(self, max_frames: int = 4000):
        self.rgb = []
        self.depth = []
        self.ts = []
        self.gyro = []
        self.accel = []
        self.gt = []
        self.max_frames = max_frames
        self.intr_rgb = None
        self.intr_depth = None

    def add(self, f: Frame) -> None:
        if len(self.ts) >= self.max_frames:
            return
        self.rgb.append(f.rgb)
        self.depth.append(f.depth_mm)
        self.ts.append(f.ts)
        self.gyro.append(np.asarray(f.gyro, dtype=np.float32))
        self.accel.append(np.asarray(f.accel, dtype=np.float32))
        self.gt.append(f.gt_pose.to_matrix() if f.gt_pose is not None else np.eye(4))
        if self.intr_rgb is None:
            i = f.intr_rgb
            self.intr_rgb = np.array([i.fx, i.fy, i.cx, i.cy, i.w, i.h], dtype=np.float64)
            i = f.intr_depth
            self.intr_depth = np.array([i.fx, i.fy, i.cx, i.cy, i.w, i.h], dtype=np.float64)

    def save(self, path: str) -> None:
        np.savez_compressed(
            path,
            rgb=np.stack(self.rgb),
            depth=np.stack(self.depth),
            ts=np.asarray(self.ts, dtype=np.float64),
            gyro=np.stack(self.gyro),
            accel=np.stack(self.accel),
            gt_pose=np.stack(self.gt),
            intr_rgb=self.intr_rgb,
            intr_depth=self.intr_depth,
        )


class ThreadedSource:
    """后台线程预取，避免渲染/网络阻塞处理（实时运行需要）。"""

    def __init__(self, source, n: int | None = None, queue: int = 32):
        import queue

        self.q: queue.Queue = queue.Queue(maxsize=queue)
        self.stop = threading.Event()

        def run():
            try:
                for f in source.iter_frames(n):
                    while not self.stop.is_set():
                        try:
                            self.q.put(f, timeout=0.2)
                            break
                        except queue.Full:
                            continue
            except Exception as exc:  # noqa: BLE001
                self.q.put(exc)

        self.thread = threading.Thread(target=run, daemon=True)
        self.thread.start()

    def __iter__(self):
        while True:
            item = self.q.get()
            if isinstance(item, Exception):
                raise item
            if item is None:
                return
            yield item

    def close(self) -> None:
        self.stop.set()
