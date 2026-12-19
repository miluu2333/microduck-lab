"""参数扫描：同一套代码跑多组种子/抖动/增稳系数，出一张表。

为什么需要：单次跑的数字会被"这一次刚好不错"骗到。换几个随机种子、
开关抖动、调增稳系数，看的是**趋势和离散度**，那才是能写进报告的。

用法
----
    .venv\\Scripts\\python tools\\sweep.py --quick              # 4 组，约 3 分钟
    .venv\\Scripts\\python tools\\sweep.py --frames 400 --seeds 5
    .venv\\Scripts\\python tools\\sweep.py --alpha              # 只扫 alpha_rot
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from duckvis.pipeline import Pipeline, PipelineConfig       # noqa: E402
from duckvis.sim import GaitParams, LoopWalker, build_corridor_scene  # noqa: E402
from duckvis.sources import SourceConfig, SyntheticSource   # noqa: E402

PATH = [(1.0, 1.0), (5.0, 1.0), (5.0, 4.0), (1.0, 4.0), (1.0, 1.0)]


def one_run(seed: int, frames: int, jitter: bool, alpha: float, speed: float = 0.15) -> dict:
    scene = build_corridor_scene()
    g = GaitParams(speed=speed)
    if not jitter:
        g.yaw_amp_deg = g.pitch_amp_deg = g.roll_amp_deg = 0.0
        g.bob_m = g.sway_m = 0.0
        g.noise_deg = 0.0
    walker = LoopWalker(PATH, g, seed=seed)
    src = SyntheticSource(scene=scene, walker=walker,
                          cfg=SourceConfig(fps=15.0), seed=seed)
    frames_list = list(src.iter_frames(frames))
    pipe = Pipeline(PipelineConfig(bounds=scene.bounds, init_pose=frames_list[0].gt_pose,
                                   cmd_speed=speed, alpha_rot=alpha),
                    src.intr_rgb, src.intr_depth, truth_segments=scene.wall_segments())
    t0 = time.perf_counter()
    for f in frames_list:
        pipe.step(f)
    elapsed = time.perf_counter() - t0
    m = pipe.metrics()
    return {
        "seed": seed, "jitter": jitter, "alpha_rot": alpha,
        "frames": len(frames_list),
        "ms_per_frame": 1000.0 * elapsed / max(len(frames_list), 1),
        "ate_rmse_cm": m["ate"]["rmse_m"] * 100,
        "ate_xy_cm": m["ate"]["rmse_xy_m"] * 100,
        "ate_z_cm": m["ate"]["rmse_z_m"] * 100,
        "ate_final_cm": m["ate"]["final_m"] * 100,
        "rot_err_deg": m["rot_err"]["mean_deg"],
        "jitter_raw": m["jitter"]["raw_deg_s"],
        "jitter_stab": m["jitter"]["stab_deg_s"],
        "flow_raw_px": m["flow"]["raw"]["mean_px"],
        "flow_stab_px": m["flow"]["stab"]["mean_px"],
        "map_recall": m["map2d"]["recall"],
        "map_precision": m["map2d"]["precision"],
        "map_dev_cm": m["map2d"]["mean_dev_m"] * 100,
        "lost_frames": m["lost_frames"],
    }


def fmt(row: dict) -> str:
    return (f"| {row['seed']:2d} | {'开' if row['jitter'] else '关'} | {row['alpha_rot']:.2f} "
            f"| {row['ate_rmse_cm']:5.1f} ({row['ate_xy_cm']:.1f}/{row['ate_z_cm']:.1f}) "
            f"| {row['rot_err_deg']:4.2f} | {row['jitter_raw']:5.1f} → {row['jitter_stab']:5.1f} "
            f"| {row['flow_raw_px']:5.2f} → {row['flow_stab_px']:4.2f} "
            f"| {row['map_recall']:.2f} / {row['map_precision']:.2f} / {row['map_dev_cm']:.1f} "
            f"| {row['ms_per_frame']:5.1f} |")


HEADER = ("| 种子 | 抖动 | alpha | ATE RMSE cm (xy/z) | 姿态° "
          "| 角抖动 °/s | 像素位移 px | 2D 检出/误检/偏差 | ms/帧 |\n"
          "|---:|:--:|---:|---:|---:|---:|---:|---:|---:|")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=300)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--alpha", action="store_true", help="改扫 alpha_rot")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default="out/sweep")
    args = ap.parse_args()

    if args.quick:
        combos = [(s, j, 0.10) for s in (3,) for j in (True, False)]
        combos += [(3, True, a) for a in (0.05, 0.20)]
    elif args.alpha:
        combos = [(s, True, a) for s in (3,) for a in (0.03, 0.05, 0.10, 0.20, 0.40)]
    else:
        combos = [(s, j, 0.10) for s in range(1, args.seeds + 1) for j in (True, False)]

    os.makedirs(args.out, exist_ok=True)
    rows = []
    print(HEADER)
    for seed, jitter, alpha in combos:
        row = one_run(seed, args.frames, jitter, alpha)
        rows.append(row)
        print(fmt(row), flush=True)

    with open(os.path.join(args.out, "sweep.json"), "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)
    with open(os.path.join(args.out, "sweep.md"), "w", encoding="utf-8") as f:
        f.write(f"# 参数扫描（{args.frames} 帧/组）\n\n{HEADER}\n")
        f.write("\n".join(fmt(r) for r in rows))

    # 抖动组的均值±离散，方便直接引用
    jit = [r for r in rows if r["jitter"] and abs(r["alpha_rot"] - 0.10) < 1e-9]
    if len(jit) >= 2:
        a = np.array([r["ate_rmse_cm"] for r in jit])
        b = np.array([r["flow_stab_px"] for r in jit])
        print(f"\n抖动组 n={len(jit)}: ATE {a.mean():.1f} ± {a.std():.1f} cm, "
              f"稳像残差 {b.mean():.2f} ± {b.std():.2f} px")
    print(f"输出: {os.path.abspath(os.path.join(args.out, 'sweep.md'))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
