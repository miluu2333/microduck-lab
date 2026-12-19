"""录制：把任意数据源（合成/实时）落成 .npz，供回放与复现。

回放的意义：同一段数据反复调参，不用重跑仿真，也不用相机在线。
录的内容包括内参、时间戳、IMU 和真值（有的话），回放时下游完全无感。

用法
----
    .venv\\Scripts\\python tools\\record.py --frames 600 --out out/rec_syn.npz
    .venv\\Scripts\\python tools\\record.py --live 192.0.2.10 --frames 600 --out out/rec_real.npz
"""

from __future__ import annotations

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from duckvis.sim import GaitParams, LoopWalker, build_corridor_scene   # noqa: E402
from duckvis.sources import Recorder, SourceConfig, SyntheticSource     # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--live", default="", help="给了就录实时流（相机 IP），否则录合成")
    ap.add_argument("--port", type=int, default=8770)
    ap.add_argument("--frames", type=int, default=600)
    ap.add_argument("--fps", type=float, default=15.0)
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--out", default="out/rec.npz")
    args = ap.parse_args()

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    if args.live:
        from duckvis.sources import LiveSource
        src = LiveSource(args.live, args.port)
        it = src.iter_frames(args.frames)
        print(f"录实时流 {args.live}:{args.port} ...")
    else:
        walker = LoopWalker([(1.0, 1.0), (5.0, 1.0), (5.0, 4.0), (1.0, 4.0), (1.0, 1.0)],
                            GaitParams(speed=0.15), seed=args.seed)
        src = SyntheticSource(scene=build_corridor_scene(), walker=walker,
                              cfg=SourceConfig(fps=args.fps), seed=args.seed)
        it = src.iter_frames(args.frames)
        print(f"录合成场景 {args.frames} 帧 ...")

    rec = Recorder(max_frames=args.frames)
    t0 = time.perf_counter()
    n = 0
    for f in it:
        rec.add(f)
        n += 1
        if n % 100 == 0:
            print(f"  {n}/{args.frames}")
    rec.save(args.out)
    size_mb = os.path.getsize(args.out) / 1e6
    dt = time.perf_counter() - t0
    print(f"OK: {n} 帧 → {args.out}  ({size_mb:.1f} MB, 录制 {dt:.1f}s)")
    print(f"回放： .venv\\Scripts\\python tools\\run_replay.py --file {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
