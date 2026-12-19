"""底盘速度的噪声/延迟敏感性：检验"用量程兜底"那套先验在真机上还成不成立。

上一轮靠协议 v2 的机体速度把量程截断从 89 cm 压到 32 cm，但那是**真值差分**。
真机上底盘报的速度会：
  * 抖  —— 腿式里程计打滑、接触估计误差，常见 20–50%；
  * 晚  —— 控制环算完才发，1–3 帧延迟；
  * 偏  —— 系统性比例误差（步幅估计偏大/偏小）。

这里逐项扫，看"强先验"是帮忙还是帮倒忙。

用法
----
    .venv\\Scripts\\python tools\\velocity_sensitivity.py
"""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from duckvis.pipeline import Pipeline, PipelineConfig              # noqa: E402
from duckvis.sim import GaitParams, LoopWalker, build_corridor_scene  # noqa: E402
from duckvis.sources import DegradedSource, SourceConfig, SyntheticSource  # noqa: E402

PATH = [(1.0, 1.0), (5.0, 1.0), (5.0, 4.0), (1.0, 4.0), (1.0, 1.0)]


def run(seed: int, frames: int, sparse_prior: float, **deg) -> dict:
    scene = build_corridor_scene()
    walker = LoopWalker(PATH, GaitParams(speed=0.15), seed=seed)
    base = SyntheticSource(scene=scene, walker=walker, cfg=SourceConfig(fps=15.0), seed=seed)
    src = DegradedSource(base, seed=seed, **deg)
    frames_list = list(src.iter_frames(frames))
    pipe = Pipeline(PipelineConfig(bounds=scene.bounds, init_pose=frames_list[0].gt_pose,
                                   cmd_speed=0.15, sparse_forward_prior=sparse_prior),
                    base.intr_rgb, base.intr_depth, truth_segments=scene.wall_segments())
    for f in frames_list:
        pipe.step(f)
    m = pipe.metrics()
    return {"ate_cm": m["ate"]["rmse_m"] * 100, "lost": m["lost_frames"],
            "recall": m["map2d"]["recall"],
            "precision": m["map2d"]["precision"]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=300)
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--out", default="out/vel_sens")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    cases = []
    for noise in (0.0, 0.02, 0.05, 0.10):
        for delay in (0, 2):
            cases.append({"vel_noise": noise, "vel_delay": delay})
    cases += [{"vel_noise": 0.05, "vel_delay": 2, "max_range_m": 2.5}]

    rows = []
    print("| 速度噪声 m/s | 延迟 帧 | 量程 | ATE cm | 丢帧 | 2D 检出 |")
    print("|---:|---:|---:|---:|---:|---:|")
    for deg in cases:
        r = run(args.seed, args.frames, 1.0, **deg)
        rows.append({**deg, **r})
        mr = f"{deg['max_range_m']} m" if "max_range_m" in deg else "—"
        print(f"| {deg.get('vel_noise', 0):.2f} | {deg.get('vel_delay', 0)} | {mr} "
              f"| {r['ate_cm']:5.1f} | {r['lost']:2d} | {r['recall']:.2f} |", flush=True)

    with open(os.path.join(args.out, "vel_sens.json"), "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)

    ok = [r for r in rows if r.get("ate_cm", 99) < 30]
    print(f"\n{len(ok)}/{len(rows)} 组 ATE < 30 cm。"
          f"最差 {max(r['ate_cm'] for r in rows):.1f} cm。")
    print(f"输出: {os.path.abspath(os.path.join(args.out, 'vel_sens.json'))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
