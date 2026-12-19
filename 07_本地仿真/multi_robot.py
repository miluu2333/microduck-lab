#!/usr/bin/env python3
"""同一场景放多只 MicroDuck —— 用来看"多机同场景"到底怎么算、代价多少。

两种"并行"要分清：

  1. **同一物理世界放 N 只**（这个脚本）：一次 mj_step 推进全部，彼此能碰撞、能传球。
     适合多机协作/对抗研究。代价是**算力线性相加**，不能加速训练。
  2. **N 个独立场景副本**：每个 env 一个 MuJoCo world，靠多进程（CPU）或
     MuJoCo Warp / MJX（GPU）批量推进。这才是**训练**的并行方式。

用法：
    python multi_robot.py --robots 1
    python multi_robot.py --robots 8 --seconds 3
    python multi_robot.py --scan          # 1/2/4/8/16 全扫，出缩放表
"""

from __future__ import annotations

import argparse
import os
import time

import numpy as np
import mujoco

HERE = os.path.dirname(os.path.abspath(__file__))
ROBOT = os.path.join(HERE, "..", "01_官方仓库", "microduck_rl", "src",
                     "mjlab_microduck", "robot", "microduck", "robot_groundcontact.xml")

JOINTS = ["left_hip_yaw", "left_hip_roll", "left_hip_pitch", "left_knee", "left_ankle",
          "neck_pitch", "head_pitch", "head_yaw", "head_roll",
          "right_hip_yaw", "right_hip_roll", "right_hip_pitch", "right_knee", "right_ankle"]
DEFAULT = [0.0, -0.0873, -0.4579, -0.0049, 0.4530,
           0.3491, 0.3491, 0.0, 0.0,
           0.0, 0.0873, 0.4579, 0.0049, -0.4530]


def build(n: int, spacing: float = 0.45, dt: float = 0.005):
    """把 N 只鸭子放进同一个世界。每只加 `r{i}_` 前缀，避免命名冲突。"""
    spec = mujoco.MjSpec()
    spec.option.timestep = dt

    floor = spec.worldbody.add_geom()
    floor.name = "floor"
    floor.type = mujoco.mjtGeom.mjGEOM_PLANE
    floor.size = [0, 0, 0.05]
    floor.rgba = [0.35, 0.4, 0.45, 1]

    anchor = spec.worldbody.add_frame()          # 复制必须挂在某个 frame 下
    for i in range(n):
        child = mujoco.MjSpec.from_file(ROBOT)
        spec.attach(child, prefix=f"r{i}_", frame=anchor)

    # 摆成一排（也可以摆成圆圈，做"多机踢球"场景）
    for i in range(n):
        body = next(b for b in spec.bodies if b.name == f"r{i}_trunk_base")
        body.pos = [(i - (n - 1) / 2) * spacing, 0.0, 0.125]

    model = spec.compile()
    # 这批执行器是给 BAM 用的（力矩范围很小），直接当位置环会软塌。
    # 这里把 P 增益和出力上限调硬，只为让多机场景"站得住"，不追求动力学保真。
    model.actuator_gainprm[:, 0] = 60.0
    model.actuator_biasprm[:, 1] = -60.0        # position 执行器的弹簧项
    model.actuator_biasprm[:, 2] = -2.0         # 阻尼项
    model.actuator_forcerange[:, 0] = -1.2
    model.actuator_forcerange[:, 1] = 1.2
    model.actuator_forcelimited[:] = 1
    data = mujoco.MjData(model)

    # 初始化：每只都站到默认姿态，执行器目标也设成默认姿态
    for i in range(n):
        for j, name in enumerate(JOINTS):
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"r{i}_{name}")
            data.qpos[model.jnt_qposadr[jid]] = DEFAULT[j]
            aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"r{i}_{name}")
            if aid >= 0:
                data.ctrl[aid] = DEFAULT[j]
        fid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"r{i}_trunk_base_freejoint")
        data.qpos[model.jnt_qposadr[fid]:model.jnt_qposadr[fid] + 7] = \
            [(i - (n - 1) / 2) * spacing, 0.0, 0.125, 1, 0, 0, 0]
    mujoco.mj_forward(model, data)
    return model, data


def run(n: int, seconds: float, spacing: float, dt: float):
    model, data = build(n, spacing, dt)
    n_steps = int(seconds / dt)

    def bases():
        out = []
        for i in range(n):
            fid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"r{i}_trunk_base_freejoint")
            a = model.jnt_qposadr[fid]
            out.append(data.qpos[a:a + 3].copy())
        return np.array(out)

    base0 = bases()

    t0 = time.perf_counter()
    for _ in range(n_steps):
        mujoco.mj_step(model, data)
    wall = time.perf_counter() - t0

    base = bases()
    drift = np.linalg.norm(base[:, :2] - base0[:, :2], axis=1)
    return {
        "n": n, "dof": model.nq, "ngeom": model.ngeom,
        "wall_s": wall, "sim_s": n_steps * dt,
        "rtf": (n_steps * dt) / wall,
        "ms_per_sim_s": wall / (n_steps * dt) * 1000,
        "z_min": float(base[:, 2].min()), "z_max": float(base[:, 2].max()),
        "max_drift": float(drift.max()),
    }


def row(r):
    return (f"{r['n']:3d}  {r['dof']:5d}  {r['ngeom']:5d}  {r['wall_s']:7.3f}  "
            f"{r['rtf']:7.2f}×  {r['ms_per_sim_s']:9.1f}  "
            f"{r['z_min']:.3f}–{r['z_max']:.3f}  {r['max_drift']:.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--robots", type=int, default=4)
    ap.add_argument("--seconds", type=float, default=3.0)
    ap.add_argument("--spacing", type=float, default=0.45)
    ap.add_argument("--dt", type=float, default=0.005)
    ap.add_argument("--scan", action="store_true", help="扫 1/2/4/8/16 出缩放表")
    args = ap.parse_args()

    print(f"每只鸭子 14 执行器；dt={args.dt}s（200 Hz 物理，对应 50 Hz 控制）\n")
    print("  N    nq  ngeom   wall(s)  实时倍率  每仿真秒耗时(ms)   躯干高度(m)   最大漂移(m)")
    print("  " + "-" * 88)

    ns = [1, 2, 4, 8, 16] if args.scan else [args.robots]
    base = None
    for n in ns:
        r = run(n, args.seconds, args.spacing, args.dt)
        if base is None:
            base = r
        print(" " + row(r))
        if n != ns[0]:
            print(f"       ↳ 相对 1 只：耗时 ×{r['wall_s'] / base['wall_s']:.2f}，"
                  f"实时倍率 /{(base['rtf'] / r['rtf']):.2f}")

    print("\n读法：")
    print("  · 实时倍率 > 1 表示比真实时间快，越小越跟不上")
    print("  · 同场景多机是**线性**变慢，不会加速训练——它解决的是'互相影响'，不是'算得快'")
    print("  · 要加速训练得用 GPU 批量（MuJoCo Warp / MJX：每个 env 是场景副本）")


if __name__ == "__main__":
    main()
