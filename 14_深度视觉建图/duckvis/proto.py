"""板端 ↔ PC 的二进制帧协议（纯标准库，MaixPy 也能直接 import）。

设计取舍
--------
* **一帧一消息**：RGB(JPEG) + 深度(uint16) + IMU 同帧到达，时间戳一致，
  不会出现"图像和深度差半帧"的问题——那是建图误差的头号来源。
* **定长头 + 长度前缀**：TCP 上按 4 字节长度切分，丢包/断连可重同步。
* 深度用 **uint16 毫米**，100×100 = 20 KB，远小于 JPEG，没必要压缩。
* 头里带头长与总长，解析器对字段增删有容错空间。

布局（小端）
------------
  0   4B  magic  'DVIS' → 0x53495644
  4   1B  version = 2
  5   1B  flags    bit0=有RGB bit1=有深度 bit2=有姿态四元数 bit3=有机体速度
  6   4B  seq      uint32
  10  4B  ts_ms    uint32  板端单调时钟
  14  2B  rgb_w    2B  rgb_h
  18  2B  dep_w    2B  dep_h
  22  4B  jpeg_len
  26  4B  dep_len
  30  24B imu      6×float32: gyro xyz(rad/s), accel xyz(m/s²)
  54  16B quat     4×float32 wxyz（可选，flags.bit2）
  70  12B vel      3×float32 机体系 (vx 右, vy 下, vz 前) m/s（可选，flags.bit3）
  82  4B  total_len （含头）
  86  …   jpeg, depth(uint16 LE, 行优先)
"""

from __future__ import annotations

import socket
import struct

import numpy as np

MAGIC = 0x53495644          # 'DVIS'
VERSION = 2                 # v2：头里加了底盘速度（vx, vy, vz），头长 86 B
FLAG_RGB = 0x01
FLAG_DEPTH = 0x02
FLAG_QUAT = 0x04
FLAG_VEL = 0x08

_HEAD = struct.Struct("<IBBIIHHHHII6f")
# magic, ver, flags, seq, ts_ms, rgb_w, rgb_h, dep_w, dep_h, jpeg_len, dep_len, 6*f
QUAT_OFF = _HEAD.size
VEL_OFF = _HEAD.size + 16
TOTAL_OFF = _HEAD.size + 16 + 12
HEADER_SIZE = TOTAL_OFF + 4


def encode_frame(seq: int, ts_ms: int, jpeg: bytes, rgb_size: tuple[int, int],
                 depth_mm: np.ndarray | None, gyro, accel, quat=None,
                 body_vel=None) -> bytes:
    """打包一帧。depth_mm 是 (h,w) uint16 数组；rgb_size=(w,h)。

    ``body_vel`` 是机体系速度 (vx 右, vy 下, vz 前)，没有就填 0——
    对鸭子来说 vz 就是底盘自己知道的前进速度，比在 PC 端猜一个常量准得多。
    """
    flags = 0
    if jpeg:
        flags |= FLAG_RGB
    if depth_mm is not None:
        flags |= FLAG_DEPTH
    if quat is not None:
        flags |= FLAG_QUAT
    if body_vel is not None:
        flags |= FLAG_VEL

    rgb_w, rgb_h = (int(rgb_size[0]), int(rgb_size[1])) if jpeg else (0, 0)
    dep_h, dep_w = (depth_mm.shape if depth_mm is not None else (0, 0))
    dep_bytes = (depth_mm.astype("<u2").tobytes() if depth_mm is not None else b"")
    g = np.asarray(gyro, dtype=np.float32).reshape(3)
    a = np.asarray(accel, dtype=np.float32).reshape(3)
    q = (np.asarray(quat, dtype=np.float32).reshape(4) if quat is not None
         else np.zeros(4, dtype=np.float32))
    v = (np.asarray(body_vel, dtype=np.float32).reshape(3) if body_vel is not None
         else np.zeros(3, dtype=np.float32))

    head = _HEAD.pack(MAGIC, VERSION, flags, seq & 0xFFFFFFFF, ts_ms & 0xFFFFFFFF,
                      rgb_w, rgb_h, dep_w, dep_h, len(jpeg), len(dep_bytes),
                      float(g[0]), float(g[1]), float(g[2]),
                      float(a[0]), float(a[1]), float(a[2]))
    body = (head + q.astype("<f4").tobytes() + v.astype("<f4").tobytes()
            + struct.pack("<I", 0) + jpeg + dep_bytes)
    total = len(body)
    return body[:TOTAL_OFF] + struct.pack("<I", total) + body[TOTAL_OFF + 4:]


def decode_frame(buf: bytes) -> dict:
    """解析一帧；失败抛 ValueError。"""
    if len(buf) < HEADER_SIZE:
        raise ValueError("short frame")
    (magic, ver, flags, seq, ts_ms, rgb_w, rgb_h, dep_w, dep_h,
     jpeg_len, dep_len, gx, gy, gz, ax, ay, az) = _HEAD.unpack_from(buf, 0)
    if magic != MAGIC:
        raise ValueError(f"bad magic {magic:#x}")
    if ver != VERSION:
        raise ValueError(f"bad version {ver}")
    quat = np.frombuffer(buf, dtype="<f4", count=4, offset=QUAT_OFF).copy()
    vel = np.frombuffer(buf, dtype="<f4", count=3, offset=VEL_OFF).copy()
    total = struct.unpack_from("<I", buf, TOTAL_OFF)[0]
    off = HEADER_SIZE
    if off + jpeg_len + dep_len != total:
        raise ValueError(f"length mismatch: {off}+{jpeg_len}+{dep_len} != {total}")
    if len(buf) < total:
        raise ValueError("truncated")

    jpeg = bytes(buf[off:off + jpeg_len])
    off += jpeg_len
    depth = None
    if dep_len:
        depth = np.frombuffer(buf, dtype="<u2", count=dep_w * dep_h, offset=off).reshape(dep_h, dep_w).copy()
    return {
        "seq": seq, "ts_ms": ts_ms, "flags": flags,
        "rgb_w": rgb_w, "rgb_h": rgb_h, "jpeg": jpeg,
        "dep_w": dep_w, "dep_h": dep_h,
        "depth_mm": depth,
        "gyro": np.array([gx, gy, gz], dtype=np.float32),
        "accel": np.array([ax, ay, az], dtype=np.float32),
        "quat": quat if flags & FLAG_QUAT else None,
        "body_vel": vel if flags & FLAG_VEL else None,
    }


# --------------------------------------------------------------------------- #
# TCP 传输：4 字节长度前缀
# --------------------------------------------------------------------------- #
def send_msg(sock, payload: bytes) -> None:
    sock.sendall(struct.pack("<I", len(payload)) + payload)


def recv_exact(sock, n: int) -> bytes:
    chunks = []
    got = 0
    while got < n:
        b = sock.recv(n - got)
        if not b:
            raise ConnectionError("peer closed")
        chunks.append(b)
        got += len(b)
    return b"".join(chunks)


def recv_msg(sock) -> bytes:
    (n,) = struct.unpack("<I", recv_exact(sock, 4))
    if n > 32 * 1024 * 1024:
        raise ValueError(f"oversized message {n}")
    return recv_exact(sock, n)


def recv_latest(sock, last_len: int = 0, max_skip: int = 8) -> tuple[bytes, int]:
    """读一帧，并在缓冲里**确实积压了整帧**时丢掉旧的、只返回最新那帧。

    为什么要有：PC 端处理不过来时（处理 60 ms > 板端 33 ms），TCP 缓冲区会越积越多，
    再一帧帧按序处理等于永远在处理 1 秒前的画面。

    为什么要看积压量：只要 socket 可读就跳，会在"刚好下一帧已经到了"时也跳，
    结果每两帧才处理一帧（实测 15 fps 的流被处理成 7.5 fps、帧间隔变 133 ms，
    稳像残差反而从 3.3 px 涨到 5.1 px）。所以只在**缓冲里已有多于一帧**时才跳。
    """
    payload = recv_msg(sock)
    skipped = 0
    while skipped < max_skip:
        try:
            avail = len(sock.recv(65536, socket.MSG_PEEK))
        except OSError:
            break
        if last_len <= 0 or avail < int(last_len * 1.5):
            break
        try:
            payload = recv_msg(sock)
            skipped += 1
        except (ConnectionError, ValueError):
            break
    return payload, skipped
