#!/usr/bin/env python3
"""质量敏感性实验：换主控（MaixCAM Pro）会改变头部质量，策略还认不认？

做法：在 jaw/头部挂一段"只有质量、不参与碰撞"的几何体，导出成新的 scene.xml，
然后用官方 run_policy.py 跑同一份 velstand 策略，比较躯干高度和姿态稳定性。

    python mass_sensitivity.py --grams 30          # 生成 +30 g 变体，打印路径
    python mass_sensitivity.py --grams 30 --run    # 生成并直接跑 8 秒，打印结论

为什么用"无碰撞几何体"加质量：这是 MuJoCo 里给已有 body 加质量的干净做法，
不改变碰撞形状（contype/conaffinity=0，group=3 不显示）。
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.join(HERE, "..", "01_官方仓库", "microduck_rl")
SRC_DIR = os.path.join(REPO, "src", "mjlab_microduck", "robot", "microduck")
SRC = os.path.join(SRC_DIR, "scene.xml")
POLICY = os.path.join(HERE, "..", "04_预训练策略", "velstand.onnx")
OUT_DIR = os.path.join(HERE, "_variants")
# to_xml() 只返回 XML 文本，不会拷 mesh，所以变体必须和 assets 放同一目录
MODEL_DIR = os.path.join(OUT_DIR, "model")


def ensure_model_copy():
    """把原模型（xml + 54 个 STL，23 MB）拷一份到 _variants/model，只拷一次。"""
    marker = os.path.join(MODEL_DIR, "scene.xml")
    if not os.path.exists(marker):
        os.makedirs(OUT_DIR, exist_ok=True)
        if os.path.exists(MODEL_DIR):
            shutil.rmtree(MODEL_DIR)
        shutil.copytree(SRC_DIR, MODEL_DIR,
                        ignore=shutil.ignore_patterns("__pycache__", "*.py"))
    return os.path.join(MODEL_DIR, "scene.xml")


def build_variant(grams: float, body: str = "jaw_soft", move_to: str | None = None) -> str:
    import mujoco

    base = ensure_model_copy()
    spec = mujoco.MjSpec.from_file(base)
    target = [b for b in spec.bodies if b.name == body]
    if not target:
        raise SystemExit(f"没找到 body {body}")
    b = target[0]

    # 这些 body 用显式 <inertial>（onshape-to-robot 导出的），加 geom 的质量会被忽略，
    # 必须直接改 mass 和 fullinertia。按比例缩放 = "同样形状、材料更重/更轻"，
    # 对"换一块更重的主控"或"把板子挪到躯干"这种改动是合理的一阶近似。
    m0 = b.mass
    dm = grams / 1000.0
    if move_to:
        # 从 body 搬到 move_to：头部减重、躯干增重
        if dm >= m0:
            raise SystemExit(f"搬走的 {grams} g 超过 {body} 本身的 {m0 * 1000:.1f} g")
        k = (m0 - dm) / m0
        b.mass = m0 * k
        b.fullinertia = [v * k for v in b.fullinertia]
        dst = [x for x in spec.bodies if x.name == move_to]
        if not dst:
            raise SystemExit(f"没找到目标 body {move_to}")
        d = dst[0]
        m1 = d.mass
        k2 = (m1 + dm) / m1
        d.mass = m1 * k2
        d.fullinertia = [v * k2 for v in d.fullinertia]
        print(f"  搬运：{body} {m0 * 1000:.1f} → {b.mass * 1000:.1f} g，"
              f"{move_to} {m1 * 1000:.1f} → {d.mass * 1000:.1f} g")
        tag = f"move{int(grams)}g_{body}_to_{move_to}"
    else:
        k = 1.0 + dm / m0
        b.mass = m0 * k
        b.fullinertia = [v * k for v in b.fullinertia]
        print(f"  {body}: {m0 * 1000:.1f} g → {b.mass * 1000:.1f} g (×{k:.3f})")
        tag = f"{body}_plus{int(grams)}g"

    out = os.path.join(MODEL_DIR, f"scene_{tag}.xml")
    with open(out, "w", encoding="utf-8") as f:
        f.write(spec.to_xml())
    return out


def run_seconds(xml: str, seconds: float, extra=()) -> dict:
    """调用官方推理脚本，跑 seconds 秒，抓 CoM 高度。"""
    py = sys.executable
    script = os.path.join(HERE, "run_policy.py")
    cmd = [py, "-u", script, "--walking", POLICY, "--new-cmd-obs",
           "--scene", xml, "--debug", *extra]
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    try:
        p = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True,
                           timeout=seconds + 12, env=env, errors="ignore")
        out = p.stdout + p.stderr
    except subprocess.TimeoutExpired as e:
        out = (e.stdout or "") + (e.stderr or "")
        if isinstance(out, bytes):
            out = out.decode(errors="ignore")

    hs = []
    for line in out.splitlines():
        if "CoM height:" in line:
            try:
                hs.append(float(line.split("CoM height:")[1].strip()))
            except ValueError:
                pass
    if not hs:
        return {"ok": False, "raw": out[-400:]}
    tail = hs[len(hs) // 2:]
    return {
        "ok": True,
        "n": len(hs),
        "start": hs[0],
        "end": hs[-1],
        "min": min(tail),
        "max": max(tail),
        "spread": max(tail) - min(tail),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grams", type=float, default=30.0,
                    help="给 jaw_soft 加多少克（MaixCAM Pro 带壳约 45–60 g，替换原相机模块后净增按 20–40 g 估）")
    ap.add_argument("--body", default="jaw_soft")
    ap.add_argument("--run", action="store_true", help="生成后直接跑")
    ap.add_argument("--seconds", type=float, default=8.0)
    ap.add_argument("--vx", type=float, default=0.0,
                    help="前进速度指令 m/s。0 = 原地站（弱测试），>0 = 真正考步态")
    ap.add_argument("--move-to", dest="move_to", default=None,
                    help="把 --grams 从 --body 搬到这个 body（模拟'主板从头挪到躯干'）")
    args = ap.parse_args()

    xml = build_variant(args.grams, args.body, args.move_to)
    print(f"变体已生成：{xml}")
    if not args.run:
        print(f"手动跑：python run_policy.py --walking {POLICY} --new-cmd-obs --scene {xml}")
        return

    extra = ["--lin-vel-x", str(args.vx)] if args.vx else []
    mode = f"前进 {args.vx} m/s" if args.vx else "原地站立"
    print(f"跑基线（原模型，{mode}）{args.seconds:.0f} s …")
    base = run_seconds(SRC, args.seconds, extra)
    desc = (f"搬走 {args.grams:.0f} g（{args.body} → {args.move_to}）" if args.move_to
            else f"+{args.grams:.0f} g 头部")
    print(f"跑变体（{desc}，{mode}）{args.seconds:.0f} s …")
    var = run_seconds(xml, args.seconds, extra)

    for tag, r in (("基线", base), ("变体", var)):
        if not r["ok"]:
            print(f"  {tag}: 没抓到数据\n{r['raw']}")
            continue
        print(f"  {tag}: 采样 {r['n']}  最终 {r['end']:.4f} m  "
              f"后段区间 {r['min']:.4f}–{r['max']:.4f}  波动 {r['spread']:.4f} m")

    if base["ok"] and var["ok"]:
        d = var["end"] - base["end"]
        print()
        print(f"结论：最终高度差 {d * 1000:+.1f} mm，波动差 {(var['spread'] - base['spread']) * 1000:+.1f} mm")
        if var["end"] < 0.06 or var["spread"] > 0.05:
            print("→ 策略明显退化：换主控后需要微调（fine-tune），或重新做质量分布")
        elif abs(d) < 0.01 and var["spread"] < 0.02:
            print("→ 策略基本不受影响：可以先直接跑，不用重训")
        else:
            print("→ 有退化但没崩：先实机试，用 BAM 参数和域随机化微调")


if __name__ == "__main__":
    main()
