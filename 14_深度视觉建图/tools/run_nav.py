"""同一批画面，跑"规则 / VLM(mock) / VLN"三档，输出意图对照表。

为什么要有这个脚本
------------------
三档的价值只能在**同一批输入**上比。各跑各的场景，比出来的数字没有意义。
这里固定帧序列，逐帧记录每档的速度意图、耗时、是否触发兜底，最后算：
* 决策一致率（三档给出同向指令的比例）
* 平均/P95 决策耗时（决定能不能进 200 ms 的"够快"预算）
* 兜底率（超时/解析失败 → 输出 0，安全但僵）

用法
----
    .venv\\Scripts\\python tools\\run_nav.py --frames 240 --out out/nav
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from duckvis.nav import MockVLM, RulePolicy, VLNPolicy, find_color_blob   # noqa: E402
from duckvis.sim import GaitParams, LoopWalker, build_corridor_scene     # noqa: E402
from duckvis.sources import SourceConfig, SyntheticSource                 # noqa: E402


def summarize(rows: list[dict], key: str) -> dict:
    lat = np.array([r[f"{key}_ms"] for r in rows], dtype=float)
    vx = np.array([r[f"{key}_vx"] for r in rows], dtype=float)
    yaw = np.array([r[f"{key}_yaw"] for r in rows], dtype=float)
    moving = vx > 0.0
    return {
        "latency_mean_ms": float(lat.mean()),
        "latency_p95_ms": float(np.percentile(lat, 95)),
        "moving_ratio": float(moving.mean()),
        "yaw_mean": float(yaw.mean()),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=240)
    ap.add_argument("--fps", type=float, default=15.0)
    ap.add_argument("--out", default="out/nav")
    ap.add_argument("--target", default="red")
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--vlm-url", default="", help="真 VLM 端点（OpenAI 兼容 /v1）")
    ap.add_argument("--serve-vlm", action="store_true",
                    help="起本地 mock VLM 服务，走**真实 HTTP 链路**跑对照")
    ap.add_argument("--vlm-mode", default="ok", choices=["ok", "garbage", "slow"],
                    help="配合 --serve-vlm，测兜底行为")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    srv = None
    vlm_url = args.vlm_url
    if args.serve_vlm and not vlm_url:
        import threading
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import mock_vlm_server as mv
        srv = mv.serve(port=0, mode=args.vlm_mode, delay=3.0)
        vlm_url = f"http://127.0.0.1:{srv.server_address[1]}/v1"
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        print(f"本地 mock VLM: {vlm_url} (mode={args.vlm_mode})")

    walker = LoopWalker([(1.0, 1.0), (5.0, 1.0), (5.0, 4.0), (1.0, 4.0), (1.0, 1.0)],
                        GaitParams(speed=0.15), seed=args.seed)
    src = SyntheticSource(scene=build_corridor_scene(), walker=walker,
                          cfg=SourceConfig(fps=args.fps), seed=args.seed)
    frames = list(src.iter_frames(args.frames))

    rule = RulePolicy(target=args.target)
    if vlm_url:
        from duckvis.nav import VLMHttpPolicy
        vlm = VLMHttpPolicy(base_url=vlm_url, model="mock", timeout=4.0)
        vlm_name = f"vlm(http:{args.vlm_mode})"
    else:
        vlm = MockVLM(target=args.target)
        vlm_name = "vlm(mock)"
    vln = VLNPolicy(goal=f"走到{args.target}标志并停下", vlm=vlm, rule=rule)

    rows = []
    for i, f in enumerate(frames):
        out = {"i": i, "ts": f.ts}
        for name, pol in (("rule", rule), ("vlm", vlm), ("vln", vln)):
            t0 = time.perf_counter()
            it = pol.act(f.rgb, f.depth_mm)
            out[f"{name}_vx"] = it.vx
            out[f"{name}_yaw"] = it.yaw
            out[f"{name}_ms"] = it.latency_ms or (time.perf_counter() - t0) * 1e3
            out[f"{name}_reason"] = it.reason
        rows.append(out)

    # 一致率：三档的 yaw 符号相同且 speed>0 与否相同
    agree = []
    for r in rows:
        same_sign = (np.sign(r["rule_yaw"]) == np.sign(r["vlm_yaw"]) == np.sign(r["vln_yaw"]))
        same_move = ((r["rule_vx"] > 0) == (r["vlm_vx"] > 0) == (r["vln_vx"] > 0))
        agree.append(bool(same_sign and same_move))

    summary = {
        "frames": len(rows),
        "target": args.target,
        "vlm_backend": vlm_name,
        "agreement_ratio": float(np.mean(agree)),
        "rule": summarize(rows, "rule"),
        "vlm": summarize(rows, "vlm"),
        "vln": summarize(rows, "vln"),
    }
    with open(os.path.join(args.out, "nav_compare.json"), "w", encoding="utf-8") as fh:
        json.dump({"summary": summary, "rows": rows}, fh, ensure_ascii=False, indent=2)

    # 存几帧有目标的画面做证据
    saved = 0
    for i, f in enumerate(frames):
        b = find_color_blob(f.rgb, args.target)
        if b is not None and saved < 6:
            vis = f.rgb.copy()
            x, y, w, h, a = b
            cv2.rectangle(vis, (int(x - w / 2), int(y - h / 2)),
                          (int(x + w / 2), int(y + h / 2)), (0, 255, 255), 1)
            cv2.imwrite(os.path.join(args.out, f"blob_{saved:02d}.png"), vis)
            saved += 1

    print(json.dumps(summary, ensure_ascii=False, indent=1))
    print(f"输出目录: {os.path.abspath(args.out)}")
    if srv is not None:
        srv.shutdown()
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
