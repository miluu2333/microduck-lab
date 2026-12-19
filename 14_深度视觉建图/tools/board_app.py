"""MaixCAM Pro 板端采集推流 app（MaixPy）。

职责只有三件，**不在板上跑任何模型**：
1. 拍 RGB（GC4653，320×240 就够 VLA 用）；
2. 读 ToF100 的 100×100 深度；
3. 连同 IMU 一起按 ``duckvis/proto.py`` 的定长头打包，TCP 推给电脑。

PC 端用 ``tools/run_live.py`` 收。协议两个实现必须逐字节一致，所以本文件
可以用 ``--selftest`` 在电脑上直接验证（不需要相机）。

板上跑
------
    scp tools/board_app.py root@<ip>:/root/
    ssh root@<ip> "python /root/board_app.py --host <pc_ip> --port 8770"

已知限制（硬件未到位，以下按官方 API 写，需上电核对）
* ToF100 例程用的 A8/A9 + B18–B21 在 MaixCAM Pro 上**没有引出**，
  实际接线要按 06_MaixCAM/03_MaixCAM引脚速查.md 自定，SPI 总线号可能不是 4；
* 板载 qmi8658 随头部一起动，它只能给"头部"角速度，不是躯干；
* 相机与 ToF 是两颗镜头，**必须各自标定**（见 docs/协议.md）。
"""

from __future__ import annotations

import argparse
import socket
import struct
import sys
import time

# 协议常量——必须与 duckvis/proto.py 保持一致（--selftest 会检查）
MAGIC = 0x53495644
VERSION = 2                 # v2：头里加了底盘速度
FLAG_RGB = 0x01
FLAG_DEPTH = 0x02
FLAG_QUAT = 0x04
FLAG_VEL = 0x08
_HEAD = struct.Struct("<IBBIIHHHHII6f")
QUAT_OFF = _HEAD.size
VEL_OFF = _HEAD.size + 16
TOTAL_OFF = _HEAD.size + 16 + 12
HEADER_SIZE = TOTAL_OFF + 4


def encode(seq: int, ts_ms: int, jpeg: bytes, rgb_w: int, rgb_h: int,
           depth_mm_bytes: bytes, dep_w: int, dep_h: int,
           gyro: tuple[float, float, float], accel: tuple[float, float, float],
           quat=None, body_vel=None) -> bytes:
    """纯标准库打包一帧（板端不装 numpy 也能跑）。"""
    flags = 0
    if jpeg:
        flags |= FLAG_RGB
    if depth_mm_bytes:
        flags |= FLAG_DEPTH
    if quat is not None:
        flags |= FLAG_QUAT
    if body_vel is not None:
        flags |= FLAG_VEL
    head = _HEAD.pack(MAGIC, VERSION, flags, seq & 0xFFFFFFFF, ts_ms & 0xFFFFFFFF,
                      rgb_w, rgb_h, dep_w, dep_h, len(jpeg), len(depth_mm_bytes),
                      float(gyro[0]), float(gyro[1]), float(gyro[2]),
                      float(accel[0]), float(accel[1]), float(accel[2]))
    q = struct.pack("<4f", *(quat if quat is not None else (0.0, 0.0, 0.0, 0.0)))
    v = struct.pack("<3f", *(body_vel if body_vel is not None else (0.0, 0.0, 0.0)))
    body = head + q + v + struct.pack("<I", 0) + jpeg + depth_mm_bytes
    total = len(body)
    return body[:TOTAL_OFF] + struct.pack("<I", total) + body[TOTAL_OFF + 4:]


def send_msg(sock, payload: bytes) -> None:
    sock.sendall(struct.pack("<I", len(payload)) + payload)


# --------------------------------------------------------------------------- #
# 板端主循环
# --------------------------------------------------------------------------- #
def run_on_board(args) -> int:
    from maix import camera, display, ext_dev, time as mtime   # noqa: N813

    cam = camera.Camera(args.width, args.height)
    tof = None
    try:
        tof = ext_dev.tof100.Tof100(
            args.spi_bus,
            ext_dev.tof100.Resolution.RES_100x100,
            ext_dev.cmap.Cmap.JET if hasattr(ext_dev, "cmap") else 0,
            40, 1000, args.cs,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"[warn] ToF 打不开：{exc}（只推 RGB + 零深度）")

    sock = None
    try:
        sock = socket.create_connection((args.host, args.port), timeout=5.0)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        print(f"[ok] connected {args.host}:{args.port}")
    except OSError as exc:
        print(f"[warn] 连不上 {args.host}:{args.port}: {exc}（先本地显示，等重连）")

    disp = None
    if not args.headless:
        try:
            disp = display.Display()
        except Exception:  # noqa: BLE001
            disp = None

    seq = 0
    t0 = time.monotonic()
    while True:
        img = cam.read()
        jpg = img.to_jpeg(quality=args.quality)
        jpeg_bytes = jpg.to_bytes() if hasattr(jpg, "to_bytes") else bytes(jpg)

        dep_h = dep_w = 0
        depth_bytes = b""
        if tof is not None:
            m = tof.matrix()
            if m and len(m) and len(m[0]):
                dep_h, dep_w = len(m), len(m[0])
                flat = [int(v) for row in m for v in row]
                depth_bytes = struct.pack(f"<{len(flat)}H", *flat)

        gyro = (0.0, 0.0, 0.0)
        accel = (0.0, 0.0, 9.81)
        try:
            from maix import imu as mimu   # MaixPy v4
            g, a = mimu.get()
            gyro = tuple(float(x) for x in g)
            accel = tuple(float(x) for x in a)
        except Exception:  # noqa: BLE001
            pass

        payload = encode(seq, int((time.monotonic() - t0) * 1000), jpeg_bytes,
                         args.width, args.height, depth_bytes, dep_w, dep_h, gyro, accel)
        if sock is not None:
            try:
                send_msg(sock, payload)
            except OSError as exc:
                print(f"[warn] send failed: {exc}; 断开，稍后重连")
                try:
                    sock.close()
                except OSError:
                    pass
                sock = None
        elif seq % 15 == 0:
            # 每秒试一次重连——但**绝不阻塞取图**：连不上就继续本地拍、本地显示
            try:
                sock = socket.create_connection((args.host, args.port), timeout=2.0)
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                print(f"[ok] reconnected at frame {seq}")
            except OSError:
                sock = None
        if disp is not None:
            disp.show(img)
        seq += 1
        if seq % 30 == 0:
            fps = seq / max(time.monotonic() - t0, 1e-6)
            print(f"sent {seq} frames, {fps:.1f} fps, {len(payload)} B")
        if args.max_frames and seq >= args.max_frames:
            break
    if sock is not None:
        sock.close()
    return 0


# --------------------------------------------------------------------------- #
# 自检：在电脑上验证协议字节与 duckvis.proto 完全一致
# --------------------------------------------------------------------------- #
def selftest() -> int:
    import os

    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    import numpy as np

    from duckvis import proto

    rng = np.random.default_rng(0)
    jpeg = bytes(rng.integers(0, 256, 500, dtype=np.uint8))
    depth = (rng.integers(1, 6000, (100, 100))).astype("<u2")
    gyro = (0.01, -0.02, 0.03)
    accel = (0.1, -0.2, 9.7)
    quat = (1.0, 0.0, 0.0, 0.0)
    vel = (0.0, 0.0, 0.15)

    a = encode(7, 12345, jpeg, 320, 240, depth.tobytes(), 100, 100, gyro, accel, quat, vel)
    b = proto.encode_frame(7, 12345, jpeg, (320, 240), depth, gyro, accel, quat, vel)
    if a != b:
        for i, (x, y) in enumerate(zip(a, b)):
            if x != y:
                print(f"MISMATCH at byte {i}: {x} != {y}")
                break
        print(f"len {len(a)} vs {len(b)}")
        return 1
    d = proto.decode_frame(bytes(a))
    assert d["seq"] == 7 and d["ts_ms"] == 12345
    assert np.array_equal(d["depth_mm"], depth)
    assert d["jpeg"] == jpeg
    print(f"OK: 板端/PC 端协议字节一致，{len(a)} B/frame "
          f"(jpeg {len(jpeg)} + depth {depth.nbytes})")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="192.0.2.10")
    ap.add_argument("--port", type=int, default=8770)
    ap.add_argument("--width", type=int, default=320)
    ap.add_argument("--height", type=int, default=240)
    ap.add_argument("--quality", type=int, default=75)
    ap.add_argument("--spi-bus", type=int, default=4)
    ap.add_argument("--cs", type=int, default=-1)
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        return selftest()
    return run_on_board(args)


if __name__ == "__main__":
    raise SystemExit(main())
