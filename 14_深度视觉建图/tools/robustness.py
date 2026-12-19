"""降级鲁棒性：把实机必然遇到、但仿真默认没有的情况逐个加上，量衰减曲线。

四类退化（都只动传感器数据，不动真值位姿）：
  * 深度丢点   黑衣服、反光、镜面、量程外 → ToF 直接返回 0
  * 深度噪声   弱回波、强环境光
  * 量程截断   远处（>2.5 m）无效
  * 运动模糊   转头快 / 曝光长，RGB 糊掉

用法
----
    .venv\\Scripts\\python tools\\robustness.py                 # 全部，约 6 分钟
    .venv\\Scripts\\python tools\\robustness.py --quick         # 只跑关键几组
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from duckvis.pipeline import Pipeline, PipelineConfig          # noqa: E402
from duckvis.sim import GaitParams, LoopWalker, build_corridor_scene  # noqa: E402
from duckvis.sources import DegradedSource, SourceConfig, SyntheticSource  # noqa: E402

PATH = [(1.0, 1.0), (5.0, 1.0), (5.0, 4.0), (1.0, 4.0), (1.0, 1.0)]


def one(seed: int, frames: int, **deg) -> dict:
    scene = build_corridor_scene()
    walker = LoopWalker(PATH, GaitParams(speed=0.15), seed=seed)
    base = SyntheticSource(scene=scene, walker=walker,
                           cfg=SourceConfig(fps=15.0), seed=seed)
    src = DegradedSource(base, seed=seed, **deg)
    frames_list = list(src.iter_frames(frames))
    pipe = Pipeline(PipelineConfig(bounds=scene.bounds, init_pose=frames_list[0].gt_pose,
                                   cmd_speed=0.15),
                    base.intr_rgb, base.intr_depth, truth_segments=scene.wall_segments())
    t0 = time.perf_counter()
    n_lost = 0
    for f in frames_list:
        pipe.step(f)
    m = pipe.metrics()
    valid = np.mean([(f.depth_mm > 0).mean() for f in frames_list[:40]])
    return {
        **{k: v for k, v in deg.items()},
        "frames": len(frames_list),
        "ms_per_frame": 1000.0 * (time.perf_counter() - t0) / len(frames_list),
        "depth_valid_ratio": float(valid),
        "ate_cm": m["ate"]["rmse_m"] * 100,
        "ate_z_cm": m["ate"]["rmse_z_m"] * 100,
        "lost_frames": m["lost_frames"],
        "jitter_stab": m["jitter"]["stab_deg_s"],
        "flow_stab_px": m["flow"]["stab"]["mean_px"],
        "map_recall": m["map2d"]["recall"],
        "map_precision": m["map2d"]["precision"],
        "map_dev_cm": m["map2d"]["mean_dev_m"] * 100,
    }


def fmt(r: dict) -> str:
    deg = []
    if r.get("dropout"):
        deg.append(f"丢点{int(r['dropout']*100)}%")
    if r.get("extra_noise_mm"):
        deg.append(f"+噪声{int(r['extra_noise_mm'])}mm")
    if r.get("max_range_m"):
        deg.append(f"量程{int(r['max_range_m']*100)}cm")
    if r.get("motion_blur_px"):
        deg.append(f"模糊{r['motion_blur_px']}px")
    tag = "、".join(deg) or "无退化"
    return (f"| {tag:22s} | {r['depth_valid_ratio']*100:4.0f}% | {r['ate_cm']:5.1f} "
            f"| {r['lost_frames']:2d} | {r['flow_stab_px']:4.2f} "
            f"| {r['map_recall']:.2f} / {1-r['map_precision']:.2f} / {r['map_dev_cm']:.1f} "
            f"| {r['ms_per_frame']:4.0f} |")


HEADER = ("| 退化 | 深度有效 | ATE cm | 丢帧 | 像素残差 px | 2D 检出/误检/偏差 | ms/帧 |\n"
          "|---|---:|---:|---:|---:|---:|---:|")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=420)
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default="out/robustness")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    cases = [{}]
    if args.quick:
        cases += [{"dropout": 0.3}, {"max_range_m": 2.5}, {"motion_blur_px": 7}]
    else:
        cases += [{"dropout": d} for d in (0.15, 0.30, 0.50, 0.70)]
        cases += [{"extra_noise_mm": n} for n in (15, 30, 60)]
        cases += [{"max_range_m": r} for r in (3.5, 2.5, 1.5)]
        cases += [{"motion_blur_px": b} for b in (3, 7, 13)]
        cases += [{"dropout": 0.3, "extra_noise_mm": 30, "max_range_m": 2.5, "motion_blur_px": 7}]

    rows = []
    print(HEADER)
    for deg in cases:
        r = one(args.seed, args.frames, **deg)
        rows.append(r)
        print(fmt(r), flush=True)

    opt = f"消融条件：合成场景 {args.frames} 帧 / seed {args.seed} / 0.15 m/s；退化只加在传感器数据上，真值位姿不变。"
    with open(os.path.join(args.out, "robustness.json"), "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)
    with open(os.path.join(args.out, "robustness.md"), "w", encoding="utf-8") as f:
        f.write(f"# 降级鲁棒性\n\n{opt}\n\n{HEADER}\n")
        f.write("\n".join(fmt(r) for r in rows))

    base = rows[0]
    print(f"\n基线：ATE {base['ate_cm']:.1f} cm、检出 {base['map_recall']:.2f}。"
          f"最差一组：ATE {max(r['ate_cm'] for r in rows):.1f} cm。")
    print(f"输出: {os.path.abspath(os.path.join(args.out, 'robustness.md'))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
