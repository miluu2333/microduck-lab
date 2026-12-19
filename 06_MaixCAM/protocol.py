"""MicroDuck over MaixCAM — 云端链路二进制协议（设备端 / 云端共用）。

纯 Python、无第三方依赖，PC 和 MaixCAM 都能直接 import。

设计目标
--------
* 一帧上行同时带图像和本体状态，避免两路消息乱序。
* 定长头 + float32 数组，struct 一次打包，不做 JSON（RISC-V 上 JSON 太慢）。
* 动作下发用"动作块"（action chunk）：VLA 推理慢，一次给 K 帧目标，
  设备端 50 Hz 顺序执行并在帧间线性插值，云端掉一帧不会立刻停。

上行 DEVICE_FRAME
-----------------
  magic   1B   'D' 0x44
  ver     1B   1
  flags   1B   bit0=带图像
  seq     4B   uint32 LE，设备自增
  ts_ms   4B   uint32 LE，设备单调时钟
  n_j     1B   关节数（14）
  jpeg_len 2B  uint16 LE
  q       n_j * float32   关节位置 rad
  dq      n_j * float32   关节速度 rad/s
  gyro    3   * float32   角速度 rad/s
  quat    4   * float32   wxyz
  jpeg    jpeg_len bytes

下行 SERVER_FRAME
-----------------
  magic   1B   'R' 0x52
  ver     1B   1
  flags   1B   bit0=急停（设备端清空动作块并保持）
  seq     4B   uint32 LE，回显上行 seq，用于测 RTT
  n_chunk 1B   本块帧数
  n_j     1B   关节数
  dt_ms   2B   uint16 LE，块内帧间隔（20 = 50 Hz）
  targets n_chunk * n_j * float32，绝对关节角 rad
"""

from __future__ import annotations

import struct

MAGIC_DEVICE = 0x44  # 'D'
MAGIC_SERVER = 0x52  # 'R'
VERSION = 1

DEVICE_HEADER = struct.Struct("<BBBI IBH")   # 15 bytes
SERVER_HEADER = struct.Struct("<BBBIBBH")    # 11 bytes

FLAG_IMAGE = 0x01
FLAG_ESTOP = 0x01

N_JOINTS = 14


def encode_device_frame(seq: int, ts_ms: int, q, dq, gyro, quat, jpeg: bytes = b"") -> bytes:
    """打包一帧上行数据。q/dq 长度必须等于 N_JOINTS。"""
    n_j = len(q)
    if len(dq) != n_j or n_j != N_JOINTS:
        raise ValueError(f"expected {N_JOINTS} joints, got q={len(q)} dq={len(dq)}")
    flags = FLAG_IMAGE if jpeg else 0
    head = DEVICE_HEADER.pack(MAGIC_DEVICE, VERSION, flags, seq & 0xFFFFFFFF,
                              ts_ms & 0xFFFFFFFF, n_j, len(jpeg))
    body = struct.pack(f"<{n_j}f", *q)
    body += struct.pack(f"<{n_j}f", *dq)
    body += struct.pack("<3f", *gyro)
    body += struct.pack("<4f", *quat)
    return head + body + jpeg


def decode_device_frame(buf: bytes):
    """解析上行帧，返回 dict；失败抛 ValueError。"""
    if len(buf) < DEVICE_HEADER.size:
        raise ValueError("short frame")
    magic, ver, flags, seq, ts_ms, n_j, jpeg_len = DEVICE_HEADER.unpack_from(buf, 0)
    if magic != MAGIC_DEVICE or ver != VERSION:
        raise ValueError(f"bad header magic={magic:#x} ver={ver}")
    expect = DEVICE_HEADER.size + n_j * 8 + 12 + 16 + jpeg_len
    if len(buf) < expect:
        raise ValueError(f"truncated: {len(buf)} < {expect}")
    off = DEVICE_HEADER.size
    q = struct.unpack_from(f"<{n_j}f", buf, off)
    off += n_j * 4
    dq = struct.unpack_from(f"<{n_j}f", buf, off)
    off += n_j * 4
    gyro = struct.unpack_from("<3f", buf, off)
    off += 12
    quat = struct.unpack_from("<4f", buf, off)
    off += 16
    jpeg = bytes(buf[off:off + jpeg_len])
    return {
        "seq": seq, "ts_ms": ts_ms, "flags": flags, "n_j": n_j,
        "q": q, "dq": dq, "gyro": gyro, "quat": quat, "jpeg": jpeg,
    }


def encode_server_frame(seq: int, chunk, dt_ms: int = 20, estop: bool = False) -> bytes:
    """chunk: 可迭代的 K 帧，每帧是 n_j 个 float。"""
    chunk = [list(f) for f in chunk]
    if not chunk:
        raise ValueError("empty chunk")
    n_chunk = len(chunk)
    n_j = len(chunk[0])
    if any(len(f) != n_j for f in chunk):
        raise ValueError("ragged chunk")
    head = SERVER_HEADER.pack(MAGIC_SERVER, VERSION, FLAG_ESTOP if estop else 0,
                              seq & 0xFFFFFFFF, n_chunk, n_j, dt_ms)
    flat = [v for f in chunk for v in f]
    return head + struct.pack(f"<{len(flat)}f", *flat)


def decode_server_frame(buf: bytes):
    if len(buf) < SERVER_HEADER.size:
        raise ValueError("short frame")
    magic, ver, flags, seq, n_chunk, n_j, dt_ms = SERVER_HEADER.unpack_from(buf, 0)
    if magic != MAGIC_SERVER or ver != VERSION:
        raise ValueError(f"bad header magic={magic:#x} ver={ver}")
    expect = SERVER_HEADER.size + n_chunk * n_j * 4
    if len(buf) < expect:
        raise ValueError(f"truncated: {len(buf)} < {expect}")
    flat = struct.unpack_from(f"<{n_chunk * n_j}f", buf, SERVER_HEADER.size)
    chunk = [list(flat[i * n_j:(i + 1) * n_j]) for i in range(n_chunk)]
    return {"seq": seq, "estop": bool(flags & FLAG_ESTOP),
            "n_chunk": n_chunk, "n_j": n_j, "dt_ms": dt_ms, "chunk": chunk}


# 官方 MuJoCo 场景里的站立姿势（scene.xml keyframe STAND，14 个舵机）
STAND_POSE = [
    0.0, -0.08726646259971647, -0.457924, -0.004940, 0.452984,
    0.3490658503988659, 0.3490658503988659, 0.0, 0.0,
    0.0, 0.08726646259971647, 0.457924, 0.004940, -0.452984,
]

# 关节名，顺序与 MJCF 的 actuator 顺序一致
JOINT_NAMES = [
    "left_hip_yaw", "left_hip_roll", "left_hip_pitch", "left_knee", "left_ankle",
    "neck_pitch", "head_pitch", "head_yaw", "head_roll",
    "right_hip_yaw", "right_hip_roll", "right_hip_pitch", "right_knee", "right_ankle",
]
