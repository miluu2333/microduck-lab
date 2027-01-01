"""Single-core R23C/HD1910M simulation. Replay the same cases, never update a network.

A second dynamics model to detect transfer failures. Flat or inclined rigid planes
only. No ground-truth velocity or terrain data in the actor.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
from pathlib import Path

import mujoco as mj
import numpy as np

from actor import RecurrentDuck
from common import MODEL, ROOT, Pace, save, sha
from world import HD, HOME, ROT, Sim

from .base import AXES, V11_SHA, Frozen, check_stop
from .protocol import DT, HEAD, TASKS, GaitCalibrator, head_drive, plan
from .scoring import score, summarize

V11 = ROOT / "checkpoints/r23c_v11.onnx"


def place(sim, p, i, rng, slope_deg):
    # Tilt a real plane in an independent azimuth. Use world-up for balance.
    theta = np.deg2rad(slope_deg) / 2
    a = rng.uniform(0, 2 * np.pi)
    # A floor compiled with identity pose otherwise retains the world-frame shortcut.
    sim.m.geom_sameframe[0] = int(mj.mjtSameFrame.mjSAMEFRAME_NONE)
    sim.m.geom_quat[0] = [np.cos(theta), np.cos(a) * np.sin(theta), np.sin(a) * np.sin(theta), 0.0]
    # Sim.vary rebuilt static bounds with the previous trial's ground pose.
    # Rebuild again after rotating the plane, before overlap checks or contact
    # queries. mj_forward alone refreshes xmat but not the static BVH.
    mj.mj_setConst(sim.m, sim.d)
    pose = p.start_q[i] if p.task == "rise" else ROT["upright"]
    joints = HOME
    if p.task == "rise" and p.random_joints[i]:
        half = 0.72 * 0.5 * (sim.hi - sim.lo)
        for _ in range(100):
            joints = (sim.hi + sim.lo) / 2 + half * rng.uniform(-1.0, 1.0, 14)
            if not sim.overlap(joints):
                break
        else:
            raise RuntimeError("no collision-free starting joints")
    sim.reset(joints, pose)
    d, m = sim.d, sim.m
    normal = d.geom_xmat[0].reshape(3, 3)[:, 2].copy()
    np.testing.assert_allclose(normal[2], np.cos(2 * theta), atol=1e-7)
    # A vertical offset of exactly 5 mm relative to the highest ground under the body.
    low = float("inf")
    for g in sim.ids:
        v = d.geom_xmat[g].reshape(3, 3).T @ normal
        if m.geom_type[g] == mj.mjtGeom.mjGEOM_MESH:
            mid = m.geom_dataid[g]
            j = m.mesh_vertadr[mid]
            extent = (m.mesh_vert[j : j + m.mesh_vertnum[mid]] @ v).min()
        else:
            extent = m.geom_aabb[g, :3] @ v - np.abs(v) @ m.geom_aabb[g, 3:]
        low = min(low, d.geom_xpos[g] @ normal + extent)
    d.qpos[2] += 0.005 - low / normal[2]
    mj.mj_forward(m, d)
    if any(c.dist < -0.0002 for c in d.contact):
        raise RuntimeError("R23C initial overlap")
    return normal


def snapshot(sim):
    d, m = sim.d, sim.m
    arrays = [
        d.qpos,
        d.qvel,
        d.ctrl,
        d.xfrc_applied,
        m.body_mass,
        m.body_ipos,
        m.geom_friction,
        m.geom_quat[0],
    ]
    return sha256(b"".join(np.ascontiguousarray(v).tobytes() for v in arrays)).hexdigest()


def contacts(sim, feet):
    f = np.empty(6)
    load = [0.0, 0.0, 0.0]
    for i, c in enumerate(sim.d.contact):
        a, b = map(int, c.geom)
        if 0 not in (a, b):
            continue
        other = a or b
        mj.mj_contactForce(sim.m, sim.d, i, f)
        if other in feet:
            load[feet.index(other)] += abs(c.frame.reshape(3, 3)[:, 2] @ f[:3])
        else:
            load[2] = max(load[2], np.linalg.norm(f[:3]))
    return load


def trial(
    sim,
    p,
    i,
    net,
    moving,
    normal,
    pace,
    raw_history=False,
    head_mode="direct",
    calibrated=False,
    alternate_map=False,
    hip_lead=False,
    heading=False,
    record=None,
    diagnostic=None,
    surface=None,
    clipping=None,
    recorder=None,
    head_reflex=None,
):
    d, m = sim.d, sim.m
    feet = [sim.geo.index(f"{side}_foot_collision") for side in ("left", "right")]
    home = HOME
    is_recurrent = isinstance(net, RecurrentDuck)
    if is_recurrent:
        assert p.task == "rise"
        net.reset()
    else:
        np.testing.assert_allclose(net.home, home, atol=1e-5)
    previous = np.zeros(14, dtype=np.float32)
    lastfoot = d.geom_xpos[feet, :2].copy()
    start = sim.tilt()
    trace = []
    initial = snapshot(sim)
    command = head_drive(p.head[:, i : i + 1], head_mode)[:, 0] if moving else np.zeros((p.steps, 4))
    mapping = GaitCalibrator(1, r23c=alternate_map, heading=heading) if calibrated else None
    for k in range(p.steps):
        if k % 10 == 0:
            check_stop()
            pace.check()
        head = p.head[k, i] if moving else np.zeros(4)
        if is_recurrent:
            raw = net(sim)
        else:
            x = sim.obs(previous, home)
            x[48:51] = p.twist[k, i]
            x[51:55] = head
            actor = x[None] if mapping is None else mapping.apply(x[None])
            goal_delta = net.predict(actor)
            if hip_lead:
                # Diagnostic only. No access to the terrain, slope, true speed or force.
                hip = [2, 11]
                lead = 0.12 * (goal_delta[:, hip] - actor[:, 6:20][:, hip])
                goal_delta[:, hip] += np.clip(lead * np.clip(actor[:, 48:49] / 0.30, 0, 1), -0.04, 0.04)
            raw = goal_delta[0].astype(float) + home
            if p.task != "rise":
                raw[list(HEAD)] = home[list(HEAD)] + command[k]
        if head_reflex is not None:
            raw = raw.copy()
            raw[list(HEAD)] = head_reflex(raw[list(HEAD)], sim.gravity(), d.qvel[3:6].copy())
        goal = np.clip(raw, sim.lo, sim.hi)
        if clipping is not None:
            clipping.append(raw - goal)
        if record is not None:
            if p.task != "rise" or p.split != "train" or not is_recurrent:
                raise ValueError("only the designated training reference may be collected")
            record.append((sim.obs(previous, home), goal - home, net.phase))
        # A diagnostic variant preserves the teacher's internal action history.
        # Both variants send exactly the same bounded interface to the actuators.
        previous = ((raw if raw_history else goal) - home).astype(np.float32)
        f = p.force[k, i]  # initial heading is zero for standing trials
        d.xfrc_applied[:] = 0
        d.xfrc_applied[sim.base] = [*f, -0.025 * f[1], 0.025 * f[0], 0.0]
        if surface is not None:
            surface.apply(sim)
        sim.step(goal)
        # MuJoCo's qpos after mj_step is one integration ahead of xmat and contacts.
        mj.mj_forward(m, d)
        if surface is not None:
            surface.observe(sim)
        rot = d.xmat[sim.base].reshape(3, 3)
        v = rot.T @ d.qvel[:3]
        left, right, touch = contacts(sim, feet)
        foot = d.geom_xpos[feet]
        speed = np.linalg.norm(foot[:, :2] - lastfoot, axis=1) / DT
        slip = float(np.max(speed * (np.array([left, right]) > 0.25)))
        lastfoot = foot[:, :2].copy()
        q = d.qpos[7:]
        if recorder is not None:
            recorder(sim, k, foot, raw, goal, head)
        trace.append(
            [
                sim.tilt(),
                d.qpos[:3] @ normal / normal[2],
                np.linalg.norm(v),
                np.linalg.norm(d.qvel[3:6]),
                *d.qpos[:2],
                v[0],
                v[1],
                d.qvel[5],
                np.arctan2(rot[1, 0], rot[0, 0]),
                left,
                right,
                touch,
                *(q - home)[list(HEAD)],
                *(d.subtree_com[1] - d.qpos[:3]),
                f[0],
                f[1],
                abs(foot[0, 2] - foot[1, 2]),
                slip,
                max(0.0, float((q - sim.hi).max()), float((sim.lo - q).max())),
                np.abs(goal - raw).max(),
            ]
        )
    keys = [
        "tilt",
        "z",
        "speed",
        "omega",
        "dx",
        "dy",
        "vx",
        "vy",
        "wz",
        "yaw",
        "left",
        "right",
        "nonfoot",
        "neck",
        "pitch",
        "pan",
        "roll",
        "com_x",
        "com_y",
        "com_z",
        "push_x",
        "push_y",
        "gap_foot",
        "support_speed",
        "limit_error",
        "clamp_rad",
    ]
    data = {key: v[:, None] for key, v in zip(keys, np.asarray(trace).T, strict=True)}
    if diagnostic is not None:
        diagnostic.update({k: v[:, 0] for k, v in data.items()})
    return initial, score(p, data, i, moving, start, home[list(HEAD)], trace_column=0)


def evaluate(args):
    check_stop()
    sim = Sim(fast=False, source="scene")
    if (
        tuple(sim.names) != AXES
        or not np.array_equal(sim.q, np.arange(7, 21))
        or not np.isclose(sim.m.opt.timestep * 4, DT)
    ):
        raise RuntimeError("R23C simulation contract changed")
    nets = {name: Frozen(name) for name in ("official", "mud")}
    nets["mud_memory"] = nets["mud"]
    alternate = "hd1910" if args.hd1910_only else ("velstand" if args.legacy_only else None)
    reference = Frozen(alternate) if alternate else None
    if sha(V11) != V11_SHA:
        raise RuntimeError("V11R comparison artifact hash changed")
    nets["v11r"] = RecurrentDuck(V11)
    if args.student:
        from .imitation import Feedback

        nets["bc"] = Feedback(args.student)
    if tuple(nets["v11r"].joints) != AXES:
        raise RuntimeError("V11R joint order")
    args.out.mkdir(parents=True, exist_ok=False)
    report = {
        "status": "incomplete",
        "mode": "dev_native",
        "worlds": 1,
        "block": args.block,
        "n": args.n,
        "backend": "R23C scene, HD1910 1910_m6.json, native BAM, 200 Hz, policy 50 Hz",
        "mujoco": mj.__version__,
        "physics_hashes": {"scene": sha(MODEL / "scene.xml"), "motor": sha(HD)},
        "base_g": sim.m.body_mass.sum() * 1000,
        "models": {
            "official": nets["official"].digest,
            "mud": nets["mud"].digest,
            "mud_memory": nets["mud"].digest,
            "v11r": V11_SHA,
        },
        "legacy_only": args.legacy_only,
        "hd1910_only": args.hd1910_only,
        "hip_check": args.hip_check,
        "heading_check": args.heading_check,
        "crossed": args.crossed,
        "nominal": args.nominal,
        "candidates_only": args.candidates_only,
        "extra_map": args.extra_map,
        "official_also": args.official_also,
        "level": args.level,
        "episodes": {},
        "summary": {},
    }
    if args.student:
        report["models"]["bc"] = nets["bc"].digest
    if reference is not None:
        report["models"] = {alternate: reference.digest}
    pace = Pace(0.25)
    for task in TASKS if args.task == "all" else (args.task,):
        if args.candidates_only and task == "rise":
            continue
        p = plan(task, "dev", args.block, args.level, args.n)
        for i in range(args.n):
            seed = [p.seed, i, 14578]
            rng = np.random.default_rng(seed)
            if args.nominal:
                cfg = {"pack_g": 55.0, "head": 1.0, "mu": 1.0, "volt": 7.4, "kp": 5.0, "delay": 0}
                slope = 0.0
            else:
                cfg = {
                    "pack_g": rng.uniform(40, 70),
                    "head": rng.uniform(0.93, 1.07),
                    "mu": rng.uniform(0.52, 1.25),
                    "volt": rng.uniform(6.9, 7.5),
                    "kp": rng.uniform(4.6, 5.3),
                    "delay": int(rng.integers(0, 4)),
                }
                # Keep old paired pilots replayable. In crossed blocks both turn
                # signs appear equally often on flat and inclined ground.
                inclined = (i % 4 in (1, 2)) if args.crossed else i % 2
                slope = rng.uniform(1.0, 5.0) if inclined else 0.0
            key = None
            sim.vary(**cfg)
            active = nets
            if args.candidates_only:
                active = {"mud_roll": nets["mud"]}
                if task == "gait":
                    active["mud_calibrated"] = nets["mud"]
                    if args.extra_map:
                        active["mud_r23c"] = nets["mud"]
                if args.official_also:
                    active.update(
                        {name.replace("mud_", "official_"): nets["official"] for name in active}
                    )
            if args.heading_check:
                active = {"mud_calibrated": nets["mud"], "mud_heading": nets["mud"]}
            if args.hip_check:
                active = {"mud_calibrated": nets["mud"], "mud_hip": nets["mud"]}
            if reference is not None:
                active = {alternate: reference}
                if args.candidates_only:
                    active = {alternate + "_roll": reference}
                    if task == "gait":
                        active[alternate + "_calibrated"] = reference
            for name, net in active.items():
                if name == "bc":
                    net.reset()
                if task != "rise" and name in ("v11r", "mud_memory"):
                    continue
                for moving in (
                    (False, True)
                    if task == "balance" and not args.candidates_only
                    else (task != "rise",)
                ):
                    s = "balance_fixed" if task == "balance" and not moving else task
                    normal = place(sim, p, i, np.random.default_rng(seed + [17]), slope)
                    initial, result = trial(
                        sim,
                        p,
                        i,
                        net,
                        moving,
                        normal,
                        pace,
                        raw_history=(name == "mud_memory"),
                        head_mode="roll" if args.candidates_only else "direct",
                        calibrated=name.endswith(("_calibrated", "_r23c", "_hip", "_heading")),
                        hip_lead=name.endswith("_hip"),
                        heading=name.endswith("_heading"),
                        alternate_map=name.endswith("_r23c"),
                    )
                    if key is not None and initial != key:
                        raise RuntimeError(f"R23C resets diverged at {task} {i}")
                    key = initial
                    # The same plan supplies commands and pushes but this scene has no terrain tiles.
                    result.pop("terrain_id")
                    result.pop("row")
                    result.update(
                        seed=p.seed,
                        initial_sha256=initial,
                        **cfg,
                        slope_deg=float(slope),
                        normal=normal.tolist(),
                        mass_g=float(sim.m.body_mass.sum() * 1000),
                    )
                    label = name + "_" + s
                    records = report["episodes"].setdefault(label, [])
                    records.append(result)
                    report["summary"][label] = summarize(records)
            save(args.out / "metrics.json", report)
            print(
                task,
                i + 1,
                args.n,
                {k: r["passed"] for k, r in report["summary"].items() if task in k},
                flush=True,
            )
    report["status"] = "complete"
    save(args.out / "metrics.json", report)
    print("NATIVE COMPLETE", args.out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--crossed", action="store_true", help="balance turn signs within each surface")
    p.add_argument("--n", type=int, choices=range(1, 17), default=4)
    p.add_argument("--block", type=int, default=0)
    p.add_argument("--nominal", action="store_true")
    p.add_argument(
        "--student", type=Path, help="rise-only simulation check for a locally fitted student"
    )
    alternative = p.add_mutually_exclusive_group()
    alternative.add_argument(
        "--legacy-only", action="store_true", help="repository velstand.onnx baseline"
    )
    alternative.add_argument(
        "--hd1910-only",
        action="store_true",
        help="optional matched HD1910 walking reference, iteration 2000",
    )
    p.add_argument("--candidates-only", action="store_true")
    p.add_argument("--official-also", action="store_true")
    p.add_argument(
        "--hip-check", action="store_true", help="pair speed map with and without small hip correction"
    )
    p.add_argument(
        "--extra-map", action="store_true", help="additional R23C speed mapping for diagnostics"
    )
    p.add_argument(
        "--heading-check", action="store_true", help="pair calibrated walking with gyro heading hold"
    )
    p.add_argument("--level", type=int, choices=(2, 3), default=2)
    p.add_argument("--task", choices=(*TASKS, "all"), default="all")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.hd1910_only and (
        a.task not in ("balance", "gait")
        or a.extra_map
        or a.official_also
        or a.heading_check
        or a.hip_check
        or a.student
    ):
        p.error("--hd1910-only is a standalone comparison for --task balance or --task gait")
    if a.student and (a.task != "rise" or a.candidates_only or a.legacy_only):
        p.error("students are compared only in --task rise")
    if a.heading_check and a.hip_check:
        p.error("choose a single diagnostic")
    if (a.hip_check or a.heading_check) and (
        a.task != "gait" or not a.candidates_only or a.extra_map or a.legacy_only or a.official_also
    ):
        p.error(
            "each paired diagnostic requires --task gait --candidates-only and no additional variants"
        )
    if a.crossed and (a.n % 4 or a.nominal):
        p.error("a crossed block needs a multiple of four randomized trials")
    if a.block < 0 or (a.legacy_only and (a.extra_map or a.official_also)):
        p.error("invalid block or incompatible baseline options")
    if a.extra_map and (not a.candidates_only or a.task not in ("gait", "all")):
        p.error("the additional speed map requires a gait comparison with --candidates-only")
    if a.official_also and not a.candidates_only:
        p.error("use --official-also with --candidates-only")
    if a.candidates_only and a.task == "rise":
        p.error("no head-drive candidate during rise")
    evaluate(a)


if __name__ == "__main__":
    main()
