#!/usr/bin/env python3
"""本地仿真自检：模型能不能加载、11 个策略契约对不对、物理稳不稳。

  .venv\\Scripts\\python.exe smoke_test.py

全部通过返回 0，任何一项失败返回 1。换机器/重装环境后先跑这个。
"""

from __future__ import annotations

import glob
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.join(HERE, "..", "01_官方仓库", "microduck_rl")
SCENE = os.path.join(REPO, "src", "mjlab_microduck", "robot", "microduck", "scene.xml")
POLICIES = os.path.join(HERE, "..", "04_预训练策略")

fail = []


def check(name, cond, detail=""):
    ok = bool(cond)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  {detail}" if detail else ""))
    if not ok:
        fail.append(name)
    return ok


def main():
    import mujoco

    print("=" * 62)
    print("1. MuJoCo 场景")
    print("=" * 62)
    print(f"  mujoco {mujoco.__version__}")
    m = mujoco.MjModel.from_xml_path(SCENE)
    d = mujoco.MjData(m)
    names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i) for i in range(m.nu)]
    keys = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_KEY, i) for i in range(m.nkey)]
    print(f"  nq={m.nq} nv={m.nv} nu={m.nu} dt={m.opt.timestep}")
    print(f"  keyframes: {keys}")
    check("14 个执行器", m.nu == 14, f"nu={m.nu}")
    check("dt = 2 ms", abs(m.opt.timestep - 0.002) < 1e-9)
    check("有 STAND keyframe", "STAND" in keys)

    mujoco.mj_resetDataKeyframe(m, d, keys.index("STAND"))
    for _ in range(2500):  # 5 s
        mujoco.mj_step(m, d)
    z = float(d.qpos[2])
    print(f"  站立 5 s 后躯干高度: {z:.4f} m  (初始 0.12)")
    check("没有穿地/飞走", 0.02 < z < 0.35, f"z={z:.4f}")
    check("脚着地", d.ncon > 0, f"ncon={d.ncon}")

    print()
    print("=" * 62)
    print("2. ONNX 策略契约（61 入 / 14 出）")
    print("=" * 62)

    import onnxruntime as ort

    files = sorted(glob.glob(os.path.join(POLICIES, "*.onnx")))
    if not check("找到策略文件", len(files) > 0, f"{len(files)} 个"):
        return 1

    worst = 0.0
    for f in files:
        s = ort.InferenceSession(f, providers=["CPUExecutionProvider"])
        i = s.get_inputs()[0]
        o = s.get_outputs()[0]
        x = np.zeros((1, 61), dtype=np.float32)
        for _ in range(5):
            s.run(None, {i.name: x})
        t = time.perf_counter()
        for _ in range(100):
            y = s.run(None, {i.name: x})[0]
        ms = (time.perf_counter() - t) * 10
        worst = max(worst, ms)
        ok = (tuple(i.shape) == (1, 61) and tuple(y.shape) == (1, 14)
              and np.isfinite(y).all())
        check(os.path.basename(f), ok, f"{ms:5.2f} ms")
    print(f"  最慢单次推理: {worst:.2f} ms（50 Hz 预算 20 ms，PC 上余量很大）")

    print()
    print("=" * 62)
    print(f"结果: {'全部通过' if not fail else '失败 ' + ', '.join(fail)}")
    print("=" * 62)
    return 0 if not fail else 1


if __name__ == "__main__":
    sys.exit(main())
