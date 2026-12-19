"""接板端（或 fake_board）的实时管线。

和 run_synthetic 的区别：没有真值，指标只报时延/抖动/建图规模；
坐标从"开机第一帧"算起（相当于开机归零）。

用法
----
    .venv\\Scripts\\python tools\\run_live.py --host 192.0.2.10 --frames 600
    .venv\\Scripts\\python tools\\run_live.py --host 127.0.0.1 --bounds 0 0 6 5
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from duckvis import viz                                       # noqa: E402
from duckvis.pipeline import Pipeline, PipelineConfig         # noqa: E402
from duckvis.sources import LiveSource                        # noqa: E402
from duckvis.types import Pose                                # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", required=True)
    ap.add_argument("--port", type=int, default=8770)
    ap.add_argument("--frames", type=int, default=600)
    ap.add_argument("--out", type=str, default="out/live")
    ap.add_argument("--rgb-fov", type=float, default=62.0)
    ap.add_argument("--depth-fov", type=float, nargs=2, default=(62.0, 62.0),
                    metavar=("H", "V"))
    ap.add_argument("--bounds", type=float, nargs=4, default=(-2.0, -2.0, 4.0, 4.0),
                    metavar=("X0", "Y0", "X1", "Y1"))
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--no-stab", action="store_true")
    ap.add_argument("--max-lag-ms", type=float, default=150.0,
                    help="收到后等了超过这么久还没处理，就丢掉这帧（实时保新鲜度）")
    ap.add_argument("--record", default="", help="把收到的帧落成 .npz（之后可回放）")
    ap.add_argument("--init-height", type=float, default=0.32,
                    help="相机离地高度（决定建图坐标系的 z 原点）")
    ap.add_argument("--init-yaw", type=float, default=0.0, help="开机朝向（度）")
    ap.add_argument("--config", default="", help="配置文件（configs/duckvision.json）")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    if args.config:
        from duckvis import config as C
        cfgd = C.load(args.config)
        args.rgb_fov = cfgd["camera"]["fov_h_deg"]
        args.depth_fov = (cfgd["tof"]["fov_h_deg"], cfgd["tof"]["fov_v_deg"])
        args.init_height = cfgd["mount"]["height_m"]
        args.init_yaw = cfgd["mount"]["yaw_offset_deg"]
        if tuple(args.bounds) == (-2.0, -2.0, 4.0, 4.0):      # 没显式给就用配置
            args.bounds = tuple(cfgd["map"]["bounds"])
        print(f"配置 {args.config}: ToF {args.depth_fov[0]:.1f}×{args.depth_fov[1]:.1f}°, "
              f"高度 {args.init_height:.2f} m")

    src = LiveSource(args.host, args.port, rgb_fov=args.rgb_fov,
                     depth_fov=tuple(args.depth_fov))
    print(f"connected {args.host}:{args.port}")
    # 实时没有真值：把第一帧的相机放在 (0,0,h)、朝 +x、z 轴向上，
    # 这样后面的栅格边界、俯视图和 PLY 才是"人看得懂"的坐标系。
    init_pose = Pose.look_at((0.0, 0.0, args.init_height),
                             np.deg2rad(args.init_yaw), 0.0)
    cfg = PipelineConfig(bounds=tuple(args.bounds), stabilize=not args.no_stab,
                         init_pose=init_pose)
    pipe = Pipeline(cfg, src.intr_rgb, src.intr_depth)
    video = viz.VideoWriter(os.path.join(args.out, "live.mp4"), enabled=not args.no_video)

    t0 = time.perf_counter()
    n = 0
    dropped = 0
    queue_ms: list[float] = []
    lat_ms: list[float] = []
    rec = None
    if args.record:
        from duckvis.sources import Recorder
        rec = Recorder(max_frames=args.frames if args.frames else 20000)
    for f in src.iter_frames(args.frames):
        t_begin = time.monotonic()
        # 帧在队列里等太久就丢：宁可少一帧，也别拿 300 ms 前的画面当"现在"
        if f.arrival is not None:
            waited = (t_begin - f.arrival) * 1e3
            queue_ms.append(waited)
            if waited > args.max_lag_ms:
                dropped += 1
                continue
        r = pipe.step(f)
        n += 1
        if rec is not None:
            rec.add(f)
        if f.arrival is not None:
            lat_ms.append((time.monotonic() - f.arrival) * 1e3)
        if n % 2 == 0:
            video.write(viz.side_by_side(f.rgb, r.rstab, f.depth_mm, f.ts, r.comp_deg))
        if n % 50 == 0:
            el = time.perf_counter() - t0
            print(f"  {n} 帧  {n / el:.1f} fps  {r.timings['total']:.0f} ms/帧  "
                  f"丢弃 {dropped}  icp={'ok' if r.icp.ok else 'LOST'}  "
                  f"体素={len(pipe.map3d)}", flush=True)
    video.close()
    src.close()
    if rec is not None:
        rec.save(args.record)
        print(f"录制 {len(rec.ts)} 帧 → {args.record} ({(os.path.getsize(args.record)/1e6):.1f} MB)")

    m = pipe.finish(args.out)
    m["fps_effective"] = n / max(time.perf_counter() - t0, 1e-9)
    m["live"] = {
        "frames_processed": n,
        "frames_dropped": dropped,
        "frames_skipped_in_socket": int(src.skipped),
        "reconnects": int(getattr(src, "reconnects", 0)),
        "drop_ratio": dropped / max(n + dropped, 1),
        "queue_wait_ms": {"p50": float(np.percentile(queue_ms, 50)) if queue_ms else 0.0,
                          "p95": float(np.percentile(queue_ms, 95)) if queue_ms else 0.0},
        "pc_latency_ms": {"p50": float(np.percentile(lat_ms, 50)) if lat_ms else 0.0,
                          "p95": float(np.percentile(lat_ms, 95)) if lat_ms else 0.0,
                          "max": float(np.max(lat_ms)) if lat_ms else 0.0},
        "note": "时延只含 PC 端（收到解码后 → 出结果），不含网络与板端编码；"
                "要测全程需要板上发时间戳并做时钟对齐",
    }
    with open(os.path.join(args.out, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(m, f, ensure_ascii=False, indent=2)
    print(json.dumps({k: m[k] for k in ("jitter", "flow", "map3d") if k in m},
                     ensure_ascii=False, indent=1))
    print(f"输出目录: {os.path.abspath(args.out)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

