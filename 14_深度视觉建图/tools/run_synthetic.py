"""跑一遍合成场景的完整管线，产出视频 / 2D 图 / 3D 点云 / 指标。

用法
----
    .venv\\Scripts\\python tools\\run_synthetic.py --frames 600 --out out/run1
    .venv\\Scripts\\python tools\\run_synthetic.py --frames 300 --no-jitter   # 关抖动，看增稳收益
    .venv\\Scripts\\python tools\\run_synthetic.py --frames 300 --no-stab     # 关增稳，看基线

产物（--out 目录）
------------------
    compare.mp4     原始 / 稳像 / 深度 三格并排
    map2d.png       2D 占据栅格 + 真值墙（橙）+ 轨迹（绿）
    map2d.pgm       ROS 风格灰度图（白=free 黑=障碍 灰=未知）
    cloud.ply       3D 点云（MeshLab / CloudCompare 直接开）
    traj.png        俯视轨迹对比
    metrics.json    全部数字
    report.md       人读的一页报告
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from duckvis import viz                                        # noqa: E402
from duckvis.pipeline import Pipeline, PipelineConfig          # noqa: E402
from duckvis.sim import GaitParams, LoopWalker, build_corridor_scene  # noqa: E402
from duckvis.sources import SourceConfig, SyntheticSource      # noqa: E402


def build(args):
    scene = build_corridor_scene()
    gait = GaitParams(
        speed=args.speed,
        gait_hz=args.gait_hz,
        yaw_amp_deg=0.0 if args.no_jitter else 2.4,
        pitch_amp_deg=0.0 if args.no_jitter else 3.0,
        roll_amp_deg=0.0 if args.no_jitter else 2.6,
        bob_m=0.0 if args.no_jitter else 0.009,
        sway_m=0.0 if args.no_jitter else 0.010,
        noise_deg=0.0 if args.no_jitter else 0.6,
    )
    walker = LoopWalker(
        [(1.0, 1.0), (5.0, 1.0), (5.0, 4.0), (1.0, 4.0), (1.0, 1.0)],
        gait,
        look_events=[],
        seed=args.seed,
    )
    src = SyntheticSource(
        scene=scene, walker=walker,
        cfg=SourceConfig(rgb_size=(args.width, args.height),
                         depth_size=(args.depth, args.depth),
                         fps=args.fps),
        seed=args.seed,
    )
    return src


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=600)
    ap.add_argument("--fps", type=float, default=15.0)
    ap.add_argument("--width", type=int, default=256)
    ap.add_argument("--height", type=int, default=192)
    ap.add_argument("--depth", type=int, default=100)
    ap.add_argument("--speed", type=float, default=0.15)
    ap.add_argument("--gait-hz", type=float, default=1.8)
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--out", type=str, default="out/run")
    ap.add_argument("--no-stab", action="store_true", help="关闭增稳")
    ap.add_argument("--no-jitter", action="store_true", help="关闭步态抖动（对照）")
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--alpha-rot", type=float, default=0.10)
    ap.add_argument("--zoom", type=float, default=1.06)
    ap.add_argument("--loop", action="store_true", help="开启实验性回环检测")
    ap.add_argument("--no-height-fix", action="store_true", help="关闭地面平面高度修正")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    src = build(args)
    frames = list(src.iter_frames(args.frames))
    cfg = PipelineConfig(
        stabilize=not args.no_stab,
        alpha_rot=args.alpha_rot,
        zoom=args.zoom,
        bounds=src.scene.bounds,
        init_pose=frames[0].gt_pose,
        cmd_speed=args.speed,
        loop_closure=args.loop,
        height_fix=not args.no_height_fix,
    )
    pipe = Pipeline(cfg, src.intr_rgb, src.intr_depth,
                    truth_segments=src.scene.wall_segments())
    video = viz.VideoWriter(os.path.join(args.out, "compare.mp4"), fps=args.fps,
                            enabled=not args.no_video)

    t0 = time.perf_counter()
    for i, f in enumerate(frames):
        r = pipe.step(f)
        if i % 3 == 0:
            video.write(viz.side_by_side(f.rgb, r.rstab, f.depth_mm, f.ts, r.comp_deg))
        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{len(frames)}  {r.timings['total']:.0f} ms/frame  "
                  f"icp_ok={r.icp.ok}  occ_hits={r.n_occ_hits}", flush=True)
    elapsed = time.perf_counter() - t0
    video.close()

    m = pipe.finish(args.out)
    m["wall_clock_s"] = elapsed
    m["fps_effective"] = len(frames) / max(elapsed, 1e-9)
    m["config"] = {
        "frames": len(frames), "fps": args.fps, "jitter": not args.no_jitter,
        "stabilize": not args.no_stab, "alpha_rot": args.alpha_rot, "zoom": args.zoom,
        "rgb": [args.width, args.height], "depth": args.depth, "seed": args.seed,
        "speed": args.speed,
    }
    with open(os.path.join(args.out, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(m, f, ensure_ascii=False, indent=2)

    est = np.array([[p.t[0], p.t[1]] for p in pipe.est_poses])
    gt = np.array([[p.t[0], p.t[1]] for p in pipe.gt_poses]) if pipe.gt_poses else None
    viz.trajectory_png(os.path.join(args.out, "traj.png"), est, gt,
                       src.scene.bounds, pipe.map2d.occupied(), pipe.map2d.res)

    with open(os.path.join(args.out, "report.md"), "w", encoding="utf-8") as f:
        f.write(f"""# 合成场景运行报告

- 帧数 {len(frames)}，{args.fps:.0f} fps，抖动{'开' if not args.no_jitter else '关'}，
  增稳{'开' if not args.no_stab else '关'}
- 单帧耗时 **{np.mean([v['mean'] for k, v in m['timings_ms'].items() if k == 'total']):.1f} ms**
  （{m['fps_effective']:.1f} fps 等效；仿真渲染占大头）

## 增稳

| 指标 | 原始 | 稳像后 | 改善 |
|---|---|---|---|
| 角抖动 (deg/s) | {m['jitter']['raw_deg_s']:.1f} | {m['jitter']['stab_deg_s']:.1f} | {m['jitter']['raw_deg_s'] / max(m['jitter']['stab_deg_s'], 1e-6):.1f}× |
| 帧间像素位移 (px) | {m['flow']['raw']['mean_px']:.2f} | {m['flow']['stab']['mean_px']:.2f} | {m['flow']['raw']['mean_px'] / max(m['flow']['stab']['mean_px'], 1e-6):.1f}× |

## 建图

- 轨迹 RMSE **{m['ate']['rmse_m'] * 100:.1f} cm** / 路径 {m['ate']['path_gt_m']:.2f} m
  （{m['ate']['rmse_m'] / max(m['ate']['path_gt_m'], 1e-9) * 100:.1f}%）
- 姿态误差 {m['rot_err']['mean_deg']:.2f}°（相对）
- 2D 栅格：检出率 {m['map2d']['recall'] * 100:.1f}%，误检率
  {(1 - m['map2d']['precision']) * 100:.1f}%，平均偏差 {m['map2d']['mean_dev_m'] * 100:.1f} cm
- 3D 点云：{m['map3d']['n_points']} 体素

## 分阶段耗时 (ms, P50 / P95)

""" + "\n".join(f"- {k}: {v['p50']:.2f} / {v['p95']:.2f}" for k, v in m["timings_ms"].items()))

    print(json.dumps({k: m[k] for k in ("ate", "rot_err", "jitter", "flow", "map2d", "map3d")
                      if k in m}, ensure_ascii=False, indent=1))
    print(f"\n输出目录: {os.path.abspath(args.out)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
