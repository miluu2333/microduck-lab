"""假的"板端"：在 PC 上用合成数据冒充 MaixCAM，**走真实协议**推流。

用途：硬件没上电时验证传输层、解码、时序、断线重连；协议改动能当天回归，
不用等相机。真实板端跑 tools/board_app.py，两者对 PC 端完全等价。

用法
----
    .venv\\Scripts\\python tools\\fake_board.py --port 8770 --fps 15 --frames 300
    # 另一个终端
    .venv\\Scripts\\python tools\\run_live.py --host 127.0.0.1 --port 8770 --frames 300
"""

from __future__ import annotations

import argparse
import os
import socket
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from duckvis import proto                                    # noqa: E402
from duckvis.sim import GaitParams, LoopWalker, build_corridor_scene  # noqa: E402
from duckvis.sources import SourceConfig, SyntheticSource    # noqa: E402
from duckvis.types import R_to_quat                          # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8770)
    ap.add_argument("--frames", type=int, default=0, help="0=一直推")
    ap.add_argument("--fps", type=float, default=15.0)
    ap.add_argument("--width", type=int, default=320)
    ap.add_argument("--height", type=int, default=240)
    ap.add_argument("--depth", type=int, default=100)
    ap.add_argument("--quality", type=int, default=72)
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--loop", action="store_true", help="接完一个客户端继续等下一位")
    args = ap.parse_args()

    walker = LoopWalker([(1.0, 1.0), (5.0, 1.0), (5.0, 4.0), (1.0, 4.0), (1.0, 1.0)],
                        GaitParams(), seed=args.seed)
    src = SyntheticSource(
        scene=build_corridor_scene(), walker=walker,
        cfg=SourceConfig(rgb_size=(args.width, args.height),
                         depth_size=(args.depth, args.depth), fps=args.fps),
        seed=args.seed,
    )
    rng = np.random.default_rng(args.seed)

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((args.host, args.port))
    srv.listen(1)
    print(f"fake_board listening on {args.host}:{args.port}  "
          f"({args.width}x{args.height} + {args.depth}x{args.depth} @ {args.fps} fps)")
    clock = 0.0          # 跨连接的时间轴：重连后接着走

    while True:
        conn, addr = srv.accept()
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        print(f"client {addr[0]}:{addr[1]} connected")
        n = 0
        t_start = time.perf_counter()
        try:
            # 断线重连后**接着往下走**（模拟机器人一直在走），不是从 t=0 重来。
            # 不这么做的话，重连测试里场景会瞬移，指标就没意义了。
            for f in src.iter_frames(args.frames if args.frames else None, t0=clock):
                ok, enc = cv2.imencode(".jpg", f.rgb,
                                       [int(cv2.IMWRITE_JPEG_QUALITY), args.quality])
                if not ok:
                    continue
                payload = proto.encode_frame(
                    seq=f.seq, ts_ms=int(f.ts * 1000),
                    jpeg=enc.tobytes(), rgb_size=(f.rgb.shape[1], f.rgb.shape[0]),
                    depth_mm=f.depth_mm, gyro=f.gyro, accel=f.accel,
                    quat=R_to_quat(f.gt_pose.R), body_vel=f.body_vel,
                )
                proto.send_msg(conn, payload)
                n += 1
                # 按目标帧率节流
                deadline = t_start + n / args.fps
                now = time.perf_counter()
                if deadline > now:
                    time.sleep(deadline - now)
                if n % 100 == 0:
                    print(f"  sent {n} frames ({n / (time.perf_counter() - t_start):.1f} fps, "
                          f"{len(payload)} B/frame)")
        except (ConnectionError, OSError) as exc:
            print(f"client gone: {exc}")
        finally:
            conn.close()
            # 下一个客户端接着这段时间轴继续（掉线期间机器人也在走）
            clock += n / args.fps
        if not args.loop:
            break
    srv.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
