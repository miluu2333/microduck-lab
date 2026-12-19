#!/usr/bin/env python3
"""假设备：在 PC 上冒充 MaixCAM，压测云端链路。

不需要任何硬件就能验证：握手、上行带宽、动作块时延、丢帧、重连。
MaixCAM 到货前，这是唯一能证明"云端回路成立"的东西。

  # 终端 1
  python vla_server.py --backend hold --port 8765
  # 终端 2
  python test_client.py --url ws://127.0.0.1:8765 --seconds 15 --hz 15 --pad 9000
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import math
import os
import statistics
import sys
import time

import websockets

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from protocol import (  # noqa: E402
    N_JOINTS, STAND_POSE, decode_server_frame, encode_device_frame,
)

# 1x1 白色 JPEG，够当占位图用；--image 可以换成真实照片
TINY_JPEG = base64.b64decode(
    "/9j/4AAQSkZJRgABAQEAYABgAAD/2wBDAAgGBgcGBQgHBwcJCQgKDBQNDAsLDBkSEw8UHRof"
    "Hh0aHBwgJC4nICIsIxwcKDcpLDAxNDQ0Hyc5PTgyPC4zNDL/wAALCAABAAEBAREA/8QAFAAB"
    "AAAAAAAAAAAAAAAAAAAACf/EABQQAQAAAAAAAAAAAAAAAAAAAAD/2gAIAQEAAD8AKp//2Q=="
)


async def run(args):
    jpeg = TINY_JPEG
    if args.image:
        with open(args.image, "rb") as f:
            jpeg = f.read()
    if args.pad > len(jpeg):
        jpeg = jpeg + b"\x00" * (args.pad - len(jpeg))

    async with websockets.connect(args.url, max_size=4 * 1024 * 1024,
                                  ping_interval=None) as ws:
        await ws.send(json.dumps({"type": "hello", "robot": "microduck-sim",
                                  "obs": 61, "hz": args.hz, "token": args.token}))
        ready = json.loads(await ws.recv())
        print(f"[ready] backend={ready.get('backend')} {ready.get('detail')} "
              f"chunk={ready.get('chunk')} dt={ready.get('dt_ms')}ms", flush=True)

        chunk_len = ready.get("chunk", 8)
        idx = 0
        t_end = time.time() + args.seconds
        rtts, arrival, prev_act = [], [], None
        sent = recv = 0
        bytes_out = 0
        next_t = time.perf_counter()

        while time.time() < t_end:
            t0 = time.perf_counter()
            t = time.time()
            q = [s + 0.05 * math.sin(2 * math.pi * 0.5 * t + i) for i, s in enumerate(STAND_POSE)]
            dq = [0.0] * N_JOINTS
            gyro = (0.0, 0.0, 0.05 * math.sin(t))
            quat = (1.0, 0.0, 0.0, 0.0)
            payload = encode_device_frame(idx, int(t * 1000) % (1 << 32), q, dq, gyro, quat, jpeg)
            await ws.send(payload)
            bytes_out += len(payload)
            sent += 1

            raw = await asyncio.wait_for(ws.recv(), timeout=3.0)
            frame = decode_server_frame(raw)
            rtts.append((time.perf_counter() - t0) * 1e3)
            recv += 1
            if prev_act is not None:
                arrival.append(time.time() - prev_act)
            prev_act = time.time()

            if frame["n_j"] != N_JOINTS:
                print(f"[warn] server sent n_j={frame['n_j']}")
            if frame["estop"]:
                print("[warn] server ESTOP")

            idx += 1
            if idx % 25 == 0:
                r = statistics.median(rtts[-25:])
                print(f"  seq={idx:5d} rtt_med={r:6.2f}ms  rtt_max={max(rtts[-25:]):6.2f}ms  "
                      f"uplink={bytes_out * 8 / max(1e-6, time.time() - (t_end - args.seconds)) / 1e6:5.2f}Mbps",
                      flush=True)
            await asyncio.sleep(max(0.0, next_t - time.perf_counter()))
            next_t += 1.0 / args.hz

        print("\n==== 汇总 ====")
        print(f"帧数 {recv}/{sent}  丢帧 {sent - recv}")
        print(f"RTT  中位 {statistics.median(rtts):.2f} ms  "
              f"p95 {sorted(rtts)[int(len(rtts) * 0.95) - 1]:.2f} ms  "
              f"最大 {max(rtts):.2f} ms")
        if arrival:
            print(f"动作块到达间隔 中位 {statistics.median(arrival) * 1e3:.1f} ms "
                  f"(目标 {1000 / args.hz:.1f} ms)")
        print(f"上行 {bytes_out / 1024:.1f} KiB，平均 {bytes_out * 8 / args.seconds / 1e6:.2f} Mbps")


def main():
    p = argparse.ArgumentParser(description="fake MaixCAM client")
    p.add_argument("--url", default="ws://127.0.0.1:8765")
    p.add_argument("--seconds", type=float, default=15)
    p.add_argument("--hz", type=float, default=15)
    p.add_argument("--pad", type=int, default=0, help="把图像填充到这么多字节，模拟真实 JPEG 体积")
    p.add_argument("--image", default=None, help="用真实 JPEG 文件代替占位图")
    p.add_argument("--token", default=None)
    args = p.parse_args()
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
