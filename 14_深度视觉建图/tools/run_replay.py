"""回放：跑录制好的 .npz，参数与实时完全一致。

用途：同一段数据反复调参（比如稳像 alpha_rot、ICP 先验权重），不用重跑仿真；
拿到真实数据后也是先回放调好再上机跑实时。

用法
----
    .venv\\Scripts\\python tools\\run_replay.py --file out/rec_syn.npz --out out/replay1
    .venv\\Scripts\\python tools\\run_replay.py --file out/rec_syn.npz --alpha-rot 0.05
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from duckvis import viz                                    # noqa: E402
from duckvis.pipeline import Pipeline, PipelineConfig       # noqa: E402
from duckvis.sources import ReplaySource                    # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", required=True)
    ap.add_argument("--frames", type=int, default=0, help="0=全部")
    ap.add_argument("--out", default="out/replay")
    ap.add_argument("--alpha-rot", type=float, default=0.10)
    ap.add_argument("--zoom", type=float, default=1.06)
    ap.add_argument("--cmd-speed", type=float, default=None)
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--no-stab", action="store_true")
    ap.add_argument("--bounds", type=float, nargs=4, default=None,
                    metavar=("X0", "Y0", "X1", "Y1"))
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    src = ReplaySource(args.file)
    n_total = len(src)
    n = args.frames or n_total
    print(f"回放 {args.file}: {n_total} 帧可用，跑 {min(n, n_total)}")

    # 有真值就拿来当初始位姿（和 run_synthetic 一致），没有就从原点起算
    first = next(src.iter_frames(1))
    init = first.gt_pose if first.gt_pose is not None else None
    bounds = args.bounds or ((-2.0, -2.0, 4.0, 4.0) if init is None else (0.0, 0.0, 6.0, 5.0))

    cfg = PipelineConfig(bounds=tuple(bounds), stabilize=not args.no_stab,
                         alpha_rot=args.alpha_rot, zoom=args.zoom,
                         init_pose=init, cmd_speed=args.cmd_speed)
    pipe = Pipeline(cfg, src.intr_rgb, src.intr_depth)
    video = viz.VideoWriter(os.path.join(args.out, "replay.mp4"), enabled=not args.no_video)

    t0 = time.perf_counter()
    done = 0
    for f in src.iter_frames(n):
        r = pipe.step(f, cmd_speed=args.cmd_speed)
        done += 1
        if done % 3 == 0:
            video.write(viz.side_by_side(f.rgb, r.rstab, f.depth_mm, f.ts, r.comp_deg))
    video.close()
    m = pipe.finish(args.out)
    m["replay"] = {"file": os.path.abspath(args.file), "frames": done,
                   "fps_effective": done / max(time.perf_counter() - t0, 1e-9)}
    with open(os.path.join(args.out, "metrics.json"), "w", encoding="utf-8") as fh:
        json.dump(m, fh, ensure_ascii=False, indent=2)

    print(json.dumps({k: m[k] for k in ("ate", "jitter", "flow", "map2d") if k in m},
                     ensure_ascii=False, indent=1))
    print(f"输出目录: {os.path.abspath(args.out)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
