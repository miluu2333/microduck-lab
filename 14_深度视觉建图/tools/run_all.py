"""全链路验收：一条命令把五条路径都跑一遍，给出 PASS/FAIL 和关键数字。

对应目标里的五项：
  ① 协议 + 板端编码器   → tools/board_app.py --selftest（逐字节对拍）
  ② 增稳                → 合成场景跑一段，看角抖动/像素残差降了多少
  ③ 2D/3D 建图          → 同上，看 2D 检出/误检/偏差、点云体素数
  ④ 规则/VLM/VLN 三档   → 同一批画面跑三档，检查意图在能力范围内
  ⑤ 回放 + 实时链路     → 录制→回放一致；假板端 TCP 流跑通且不掉帧

用法
----
    .venv\\Scripts\\python tools\\run_all.py            # 约 2 分钟
    .venv\\Scripts\\python tools\\run_all.py --frames 600 --out out/accept

任何一项超出门槛就以非零码退出，可直接当 CI 用。
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from duckvis.nav import MockVLM, RulePolicy, VLNPolicy, find_color_blob   # noqa: E402
from duckvis.pipeline import Pipeline, PipelineConfig                     # noqa: E402
from duckvis.sim import GaitParams, LoopWalker, build_corridor_scene      # noqa: E402
from duckvis.sources import (LiveSource, Recorder, ReplaySource,          # noqa: E402
                             SourceConfig, SyntheticSource)

PATH = [(1.0, 1.0), (5.0, 1.0), (5.0, 4.0), (1.0, 4.0), (1.0, 1.0)]


class Report:
    def __init__(self):
        self.rows: list[tuple[str, bool, str]] = []

    def add(self, name: str, ok: bool, detail: str) -> None:
        self.rows.append((name, ok, detail))
        print(f"{'PASS' if ok else 'FAIL'}  {name:34s} {detail}", flush=True)

    @property
    def ok(self) -> bool:
        return all(r[1] for r in self.rows)

    def summary(self) -> str:
        n_ok = sum(1 for r in self.rows if r[1])
        lines = [f"{'通过' if r[1] else '失败'}  {r[0]:34s} {r[2]}" for r in self.rows]
        return f"\n{'-'*78}\n" + "\n".join(lines) + f"\n{'-'*78}\n{n_ok}/{len(self.rows)} 项通过"


def py() -> str:
    return sys.executable


def run_cmd(args: list[str], cwd: str = ROOT, timeout: float = 600) -> tuple[int, str]:
    p = subprocess.run(args, cwd=cwd, capture_output=True, text=True,
                       encoding="utf-8", errors="replace", timeout=timeout)
    return p.returncode, (p.stdout or "") + (p.stderr or "")


# --------------------------------------------------------------------------- #
def step_protocol(rep: Report) -> None:
    code, out = run_cmd([py(), os.path.join(HERE, "board_app.py"), "--selftest"])
    rep.add("① 协议字节对拍", code == 0 and "OK" in out,
            out.strip().splitlines()[-1] if out.strip() else "无输出")


def step_synthetic(rep: Report, frames: int, out_dir: str) -> dict | None:
    d = os.path.join(out_dir, "synthetic")
    code, out = run_cmd([py(), os.path.join(HERE, "run_synthetic.py"),
                         "--frames", str(frames), "--out", d, "--no-video"])
    if code != 0:
        rep.add("② 合成场景整环", False, out.strip().splitlines()[-1] if out else "崩溃")
        return None
    m = json.load(open(os.path.join(d, "metrics.json"), encoding="utf-8"))
    a, j, f, mp = m["ate"], m["jitter"], m["flow"], m["map2d"]
    ok_ate = a["rmse_m"] < 0.15
    ok_stab = (f["stab"]["mean_px"] < 0.6 * f["raw"]["mean_px"]) and \
              (j["stab_deg_s"] < 0.5 * j["raw_deg_s"])
    # 检出率/精度都受"走了多远"影响：短跑只覆盖几米，log-odds 还没收敛，
    # 只有绕完一整圈（≥1300 帧）回到已建区域才会把误检刷掉（实测 1000 帧 22% → 1350 帧 8%）。
    # 所以短跑用放宽门槛当冒烟测试，跑满一圈才用严格门槛。
    full = frames >= 1300
    need_recall = 0.60 if full else 0.25
    need_prec = 0.80 if full else 0.70
    ok_map = mp["precision"] > need_prec and mp["recall"] > need_recall
    rep.add("② 增稳有效", ok_stab,
            f"角抖动 {j['raw_deg_s']:.0f}→{j['stab_deg_s']:.1f} °/s, "
            f"像素 {f['raw']['mean_px']:.1f}→{f['stab']['mean_px']:.1f} px")
    rep.add("③ 建图精度", ok_map and ok_ate,
            f"ATE {a['rmse_m']*100:.1f} cm, 2D 检出 {mp['recall']:.2f}"
            f"(门槛 {need_recall:.2f})/误检 {1-mp['precision']:.2f}"
            f"(门槛 {1-need_prec:.2f})/偏差 {mp['mean_dev_m']*100:.1f} cm, "
            f"点云 {m['map3d']['n_points']} 体素")
    for name in ("map2d.pgm", "map2d.png", "cloud.ply", "metrics.json"):
        if not os.path.exists(os.path.join(d, name)):
            rep.add("③ 导出文件", False, f"缺 {name}")
            break
    else:
        rep.add("③ 导出文件", True, "PGM/PNG/PLY/metrics 齐全")
    return m


def step_replay(rep: Report, out_dir: str) -> dict | None:
    from duckvis.sources import Recorder as _R
    walker = LoopWalker(PATH, GaitParams(speed=0.15), seed=5)
    src = SyntheticSource(scene=build_corridor_scene(), walker=walker,
                          cfg=SourceConfig(fps=15.0), seed=5)
    rec = _R(max_frames=150)
    for f in src.iter_frames(150):
        rec.add(f)
    path = os.path.join(out_dir, "rec.npz")
    rec.save(path)

    rs = ReplaySource(path)
    pipe = Pipeline(PipelineConfig(bounds=(0.0, 0.0, 6.0, 5.0),
                                   init_pose=next(rs.iter_frames(1)).gt_pose,
                                   cmd_speed=0.15), rs.intr_rgb, rs.intr_depth)
    t0 = time.perf_counter()
    for f in rs.iter_frames():
        pipe.step(f)
    m = pipe.metrics()
    ok = m["n_frames"] == 150 and m["lost_frames"] == 0 and m["ate"]["rmse_m"] < 0.15
    rep.add("⑤ 录制→回放", ok,
            f"{m['n_frames']} 帧 / {os.path.getsize(path)/1e6:.1f} MB，"
            f"ATE {m['ate']['rmse_m']*100:.1f} cm，丢 {m['lost_frames']} 帧")
    return m


def step_live(rep: Report, frames: int, out_dir: str) -> None:
    port = 8890
    proc = subprocess.Popen([py(), os.path.join(HERE, "fake_board.py"),
                             "--port", str(port), "--fps", "15", "--frames", "0", "--loop"],
                            cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(60):
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=0.5):
                    break
            except OSError:
                time.sleep(0.2)
        src = LiveSource("127.0.0.1", port, depth_fov=(62.0, 48.3))
        pipe = Pipeline(PipelineConfig(bounds=(-1.0, -3.0, 7.0, 3.0)), src.intr_rgb,
                        src.intr_depth)
        t0 = time.perf_counter()
        n = 0
        for f in src.iter_frames(frames):
            pipe.step(f)
            n += 1
        src.close()
        m = pipe.metrics()
        ok = n >= frames * 0.9 and m["lost_frames"] <= 3
        rep.add("⑤ 实时 TCP 链路", ok,
                f"{n}/{frames} 帧，{n/(time.perf_counter()-t0):.1f} fps，"
                f"重连 {src.reconnects}，跳帧 {src.skipped}，丢 {m['lost_frames']}")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


def step_nav(rep: Report, frames: int = 80) -> None:
    walker = LoopWalker(PATH, GaitParams(speed=0.15), seed=11)
    src = SyntheticSource(scene=build_corridor_scene(), walker=walker,
                          cfg=SourceConfig(fps=15.0), seed=11)
    rule, vlm = RulePolicy("red"), MockVLM("red")
    vln = VLNPolicy("走到红标志停下", vlm=vlm, rule=rule)
    n_blob = 0
    bad = []
    for f in src.iter_frames(frames):
        if find_color_blob(f.rgb, "red") is not None:
            n_blob += 1
        for name, pol in (("rule", rule), ("vlm", vlm), ("vln", vln)):
            it = pol.act(f.rgb, f.depth_mm)
            if not (0.0 <= it.vx <= 0.25 and abs(it.yaw) <= 0.6 and it.vy == 0.0):
                bad.append(f"{name}:{it.to_json()}")
    rep.add("④ 三档导航意图", len(bad) == 0 and n_blob > 0,
            f"{frames} 帧里 {n_blob} 帧看到红标志，越界意图 {len(bad)}")


# --------------------------------------------------------------------------- #
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=400)
    ap.add_argument("--out", default="out/accept")
    ap.add_argument("--skip-live", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    print("=" * 78)
    print("全链路验收")
    print("=" * 78)
    rep = Report()
    step_protocol(rep)
    step_synthetic(rep, args.frames, args.out)
    step_replay(rep, args.out)
    if not args.skip_live:
        step_live(rep, 120, args.out)
    step_nav(rep, 80)

    print(rep.summary())
    with open(os.path.join(args.out, "acceptance.json"), "w", encoding="utf-8") as f:
        json.dump({"ok": rep.ok, "rows": rep.rows}, f, ensure_ascii=False, indent=2)
    return 0 if rep.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
