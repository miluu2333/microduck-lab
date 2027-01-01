"""CLI for one small V12 batch at a time. Defaults to preflight; no implicit training."""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

from .base import V11_SHA, check_stop
from .profile import read_profile, validate
from .protocol import LEVELS, TASKS, FailureSampler, bins, broaden, plan
from .scoring import score, summarize


def selected_tasks(task):
    if task == "rise-balance":
        return ("rise", "balance")
    return TASKS if task == "all" else (task,)


def parse(args=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "mode", choices=("preflight", "dev", "train", "holdout"), nargs="?", default="preflight"
    )
    p.add_argument("--task", choices=(*TASKS, "rise-balance", "all"), default="all")
    p.add_argument("--robot", choices=("v12", "r23c"), default="v12")
    p.add_argument(
        "--worlds", type=int, choices=range(1, 17), help="active-head defaults to 1, otherwise 4"
    )
    p.add_argument(
        "--compact",
        action=argparse.BooleanOptionalAction,
        help="R23C: trim unused terrain before Warp pair construction (auto for single-world preflight and light curricula)",
    )
    p.add_argument(
        "--bounded-pairs",
        action=argparse.BooleanOptionalAction,
        help="use bounded host buffers for a full R23C map on supported single-world MJLab runs",
    )
    p.add_argument(
        "--trim-startup",
        action=argparse.BooleanOptionalAction,
        help="release this Windows process's cold startup pages at phase boundaries on low-RAM runs",
    )
    p.add_argument("--head-mode", choices=("direct", "roll"), default="direct")
    p.add_argument("--gait-mode", choices=("direct", "calibrated"), default="direct")
    p.add_argument("--rise-teacher", choices=("base", "v11r"), default="base")
    p.add_argument(
        "--compare",
        action="store_true",
        help="dev only: verify each intervention against the same starts",
    )
    p.add_argument("--policy", choices=("mud", "official"), default="mud")
    p.add_argument("--level", type=int, choices=range(len(LEVELS)), default=2)
    p.add_argument("--blocks", type=int, help="training cycles tasks once per block")
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--out", type=Path)
    p.add_argument("--residual", type=Path, help="residual checkpoint with matching action contract")
    p.add_argument(
        "--reward-profile",
        type=Path,
        help="R23C residual training only, exported from the offline lab",
    )
    p.add_argument(
        "--record-lab",
        action="store_true",
        help="save completed R23C train/dev replay JSONs, no holdout capture",
    )
    p.add_argument(
        "--active-head",
        action="store_true",
        help="R23C 14-output residual policy for rise and balance. Requires a matching checkpoint in dev/holdout.",
    )
    p.add_argument(
        "--wide-head",
        action="store_true",
        help="wider external balance commands in train or dev only",
    )
    a = p.parse_args(args)
    if a.worlds is None:
        a.worlds = 1 if a.active_head else 4
    if a.compact is None:
        a.compact = (
            a.robot == "r23c"
            and a.worlds == 1
            and (a.mode == "preflight" or (a.mode == "train" and a.level < 2))
        )
    if a.compact and (a.robot != "r23c" or a.mode == "holdout"):
        p.error("compact scenes are only for R23C preflight, train and dev")
    if a.robot != "r23c" or a.worlds != 1 or a.mode == "holdout":
        if a.bounded_pairs:
            p.error("--bounded-pairs requires one R23C environment outside holdout")
        a.bounded_pairs = False
    elif a.compact and a.bounded_pairs is None:
        a.bounded_pairs = False
    allowed = a.robot == "r23c" and a.worlds == 1 and a.mode != "holdout"
    if a.trim_startup and not allowed:
        p.error("--trim-startup requires one R23C environment outside holdout")
    if a.trim_startup is None:
        a.trim_startup = allowed and os.name == "nt" and a.mode in ("train", "dev")
    if a.active_head and (
        a.robot != "r23c" or a.compare or (a.mode in ("dev", "holdout") and not a.residual)
    ):
        p.error("--active-head needs R23C and a matching residual for evaluation")
    if a.wide_head and (
        a.robot != "r23c" or a.mode == "holdout" or "balance" not in selected_tasks(a.task)
    ):
        p.error("--wide-head requires a balance task on R23C outside holdout")
    if a.record_lab and (a.robot != "r23c" or a.mode not in ("train", "dev")):
        p.error("--record-lab only supports R23C train/dev")
    a.reward_override = None
    if a.reward_profile is not None:
        if a.mode != "train" or a.robot != "r23c":
            p.error("a reward profile is valid only for train --robot r23c")
        try:
            a.reward_override = read_profile(a.reward_profile)
        except (OSError, ValueError) as exc:
            p.error(f"invalid reward profile: {exc}")
    cycle = len(selected_tasks(a.task)) if a.mode == "train" else 1
    if a.blocks is None:
        a.blocks = cycle
    if a.blocks % cycle:
        p.error(f"training requires whole cycles of {cycle} blocks")
    if a.blocks < 1 or a.offset < 0:
        p.error("invalid block count or offset")
    if a.mode != "preflight" and a.out is None:
        p.error("--out must be a new run directory")
    if a.policy == "official" and (a.mode != "dev" or a.residual):
        p.error("the official teacher is available only as a dev baseline without corrections")
    if a.mode == "preflight" and (a.residual or a.out):
        p.error("preflight uses the base only and has no run directory")
    if a.compare and (
        a.mode != "dev"
        or a.policy != "mud"
        or a.head_mode != "direct"
        or a.gait_mode != "direct"
        or a.rise_teacher != "base"
        or a.residual
    ):
        p.error("--compare is a controlled dev comparison on the unchanged reference")
    if a.mode == "train" and a.offset:
        p.error("resume training with --residual")
    if a.mode == "holdout" and (a.blocks * a.worlds < 64 or a.offset or a.task != "all"):
        p.error("holdout requires all three tasks and at least 64 cases per task from offset zero")
    return a


def scenario(p, wide):
    if wide and p.task == "balance":
        if p.split == "holdout":
            raise ValueError("do not change holdout motion")
        return replace(p, head=broaden(p.head))
    return p


def save(report, path):
    dest = path / "metrics.json"
    part = dest.with_suffix(".part")
    part.write_text(json.dumps(report, indent=2, allow_nan=False, ensure_ascii=False), encoding="utf8")
    os.replace(part, dest)


def smoke_case(task, level, n, mud_col, wide):
    p = scenario(plan(task, "dev", 0, level, n), wide)
    if task == "balance":
        p.cols[0] = mud_col
        if n > 1:
            p.cols[1] = 2
        p.force[1:3, :, 0] = 1.0
    return p


def occupied_tiles(a, tasks, terrain):
    """Get all possible terrain tiles before compilation, without consulting outcomes."""
    if not a.compact:
        return None
    if a.mode == "train":
        # Failure-weighted draws depend on prior successes. Keep their full support.
        rows = 2 if a.level == 1 else terrain.NUM_ROWS
        cols = 1 if a.level == 0 else len(terrain.TERRAIN_ORDER)
        return {(r, c) for r in range(rows) for c in range(cols)}
    if a.mode == "preflight":
        cases = (smoke_case(t, a.level, a.worlds, terrain.MUD_COLUMN, a.wide_head) for t in TASKS)
    elif a.mode == "dev":
        cases = (
            plan(t, "dev", b, a.level, a.worlds)
            for b in range(a.offset, a.offset + a.blocks)
            for t in tasks
        )
    else:
        raise ValueError("reserve all tiles for held-out runs")
    return {(int(r), int(c)) for p in cases for r, c in zip(p.rows, p.cols, strict=True)}


def preflight(d, wide=False):
    import torch

    from .audit import draws, rows, verify_pair
    from .learn import build_ppo
    from .scene import terrain

    p = smoke_case("balance", d.level, d.num_envs, terrain.MUD_COLUMN, wide)
    x = d.reset(p, moving=False)
    first = draws(d)
    print("verified_draw", rows(d, first)[0], flush=True)
    print("shapes", x["actor"].shape, x["critic"].shape)
    alg = build_ppo(d)
    for task in TASKS:
        if task != "balance":
            trial = smoke_case(task, d.level, d.num_envs, terrain.MUD_COLUMN, wide)
        else:
            trial = p
        d.reset(trial)
        if task == "balance":
            verify_pair(first, draws(d))
        with torch.no_grad():
            for _ in range(5):
                act = alg.actor(d.get_observations())
                assert not act.count_nonzero() and act.shape == (d.num_envs, d.num_actions)
                obs, reward = d.step(act)
                assert torch.isfinite(reward).all() and obs.isfinite().all()
        data = d.checked_trace()
        print(
            task,
            "tilt0",
            d.start_tilt.tolist(),
            "tilt5",
            data["tilt"][-1].tolist(),
            "net_x",
            data["net_x"][:, 0].tolist(),
            flush=True,
        )
    if d.active_head:
        # Same randomization, same push, only change the head commands. Check
        # the slots that actually reached MJLab and read the simulated encoders.
        from .protocol import HEAD

        traces = []
        with torch.no_grad():
            for scale in [0.0, 1.0]:
                d.reset(p, moving=True)
                verify_pair(first, draws(d))
                cmd = torch.zeros((d.num_envs, d.num_actions), device=d.device)
                cmd[:, 10:] = scale * cmd.new_tensor([-0.8, 0.7, 0.6, -0.7])
                seq = []
                for j in range(16):
                    obs, rew = d.step(cmd)
                    assert torch.isfinite(rew).all()
                    issued = obs["actor"][:, 34:48][:, HEAD]
                    torch.testing.assert_close(issued, d.driven[j] + d.assist.bias, atol=1e-6, rtol=1e-6)
                    seq.append(torch.stack([issued, d.state["joints"][:, HEAD]], dim=0))
                d.checked_trace()
                traces.append(torch.stack(seq, dim=1))
        span = (traces[1] - traces[0]).abs().amax(dim=(1, 2))
        assert (span[0] > 0.001).all() and span[1].max() > 0.0001
        print(
            "PAIRED HEAD max absolute change (deg) issued / measured",
            torch.rad2deg(span).tolist(),
            flush=True,
        )
    print("PREFLIGHT OK: 3 tasks, no optimizer updates", flush=True)


def variants(task, a):
    if task == "balance":
        yield "balance_fixed", False, a.rise_teacher, a.head_mode, a.gait_mode
    yield task, task != "rise", a.rise_teacher, a.head_mode, a.gait_mode
    if a.compare:
        if task == "rise":
            yield "rise_v11r", False, "v11r", "direct", "direct"
        else:
            yield task + "_roll", True, "base", "roll", "direct"
            if task == "gait":
                yield "gait_calibrated", True, "base", "roll", "calibrated"


def evaluate(d, a, tasks, report):
    import torch

    from .audit import draws, fingerprint, rows, verify_pair
    from .learn import build_ppo, load_agent

    alg = None
    for block in range(a.offset, a.offset + a.blocks):
        for task in tasks:
            p = scenario(plan(task, a.mode, block, a.level, a.worlds), a.wide_head)
            reference = None
            for label, moving, rise, head_mode, gait_mode in variants(task, a):
                if a.compare:
                    # Construct each wrapper over the same simulator. No duplicate worlds.
                    d = type(d)(d.env, d.teacher, rise, head_mode, gait_mode, a.robot)
                    d.level = a.level
                    d.wide_head = a.wide_head
                check_stop()
                d.reset(p, moving=moving)
                fields = draws(d)
                if reference is not None:
                    verify_pair(reference, fields)
                reference = fields
                meta = rows(d, fields)
                if a.residual and alg is None:
                    alg = build_ppo(d)
                    load_agent(alg, a.residual, d.device, d.contract)
                    alg.eval_mode()
                    # Constructing the network consumes RNG. Reset before either arm.
                    d.reset(p, moving=moving)
                    verify_pair(fields, draws(d))
                if a.record_lab:
                    from .record_lab import ReplayTape

                    d.tape = ReplayTape(d, label, fields)
                zeros = torch.zeros((a.worlds, d.num_actions), device=d.device)
                print(f"begin {label} block {block} seed {p.seed}", flush=True)
                with torch.no_grad():
                    for k in range(p.steps):
                        if k % 20 == 0:
                            check_stop()
                        d.step(alg.actor(d.get_observations()) if alg else zeros)
                tr = d.checked_trace()
                key = fingerprint(fields)
                records = report["episodes"].setdefault(label, [])
                for i in range(a.worlds):
                    records.append(
                        dict(
                            block=block,
                            seed=p.seed,
                            initial_sha256=key,
                            **meta[i],
                            **score(p, tr, i, moving, d.start_tilt[i], d.home),
                        )
                    )
                if a.record_lab:
                    tag = "v11r" if task == "rise" and d.reference else a.policy
                    files = d.tape.write(d, a.out, meta, tag)
                    report.setdefault("replays", []).extend(files)
                    d.tape = None
                report["summary"][label] = summarize(records)
                print(label, report["summary"][label], flush=True)
                save(report, a.out)


def train(d, a, tasks, report):
    import torch

    from .audit import draws, rows
    from .learn import build_ppo, load_agent, save_agent, train_block
    from .scene import terrain

    alg = None
    samplers = {task: FailureSampler(bins(task, a.level, len(terrain.TERRAIN_ORDER))) for task in tasks}
    start = 0
    if a.residual:
        state = torch.load(a.residual, weights_only=True, map_location="cpu")
        if a.reward_override is None and "reward_profile" in state:
            d.reward_profile = validate(state["reward_profile"])
        start = state["next_block"]
        if state["level"] == a.level and state["tasks"] == tasks:
            for key in tasks:
                samplers[key].rate[:] = state["rates"][key]
    if a.reward_override is not None:
        d.reward_profile = a.reward_override
    report["reward_profile"] = d.reward_profile
    for b in range(start, start + a.blocks):
        task = tasks[b % len(tasks)]
        check_stop()
        sampler = samplers[task]
        p = scenario(plan(task, "train", b, a.level, a.worlds, weights=sampler.weights()), a.wide_head)
        moving = task != "rise" and (a.level > 0 or b % 2 == 0)
        d.reset(p, moving=moving)
        fields = draws(d)
        cases = rows(d, fields)
        if a.record_lab:
            from .record_lab import ReplayTape

            d.tape = ReplayTape(d, task, fields)
        if alg is None:
            alg = build_ppo(d)
            if a.residual:
                load_agent(alg, a.residual, d.device, d.contract, full=True)
        losses, passes = train_block(d, alg, sampler, moving)
        cp = a.out / f"residual_{b + 1:05d}.pt"
        save_agent(alg, cp, a.level, b + 1, samplers, tasks, a.worlds, d.contract, d.reward_profile)
        if a.record_lab:
            tag = "v11r" if task == "rise" and d.reference else a.policy
            files = d.tape.write(d, a.out, cases, tag)
            report.setdefault("replays", []).extend(files)
            d.tape = None
        report["training"].append(
            {
                "task": task,
                "block": b,
                "seed": p.seed,
                "train_passes": passes,
                "mud_drag_scale": d.drag_scale,
                "mud_draws": [x for x in cases if x["terrain"] == "mud"],
                "updates": losses,
                "checkpoint": cp.name,
            }
        )
        save(report, a.out)
        print("completed training block", b, task, passes, "of", a.worlds, flush=True)


def release_startup(stage, report):
    """Return cold import/initialization pages to Windows, never touch other jobs.

    No change to the commit budget, RAM threshold, guard or ongoing working set
    policy. Active pages fault back as needed. Do not call in a training loop.
    """
    if os.name != "nt":
        return
    import ctypes
    import gc

    import psutil

    from .quiet import memory

    check_stop()
    free, _, _ = memory()
    if free >= 6144:
        return
    proc = psutil.Process()
    before = proc.memory_info().rss >> 20
    gc.collect()
    trim = ctypes.WinDLL("psapi", use_last_error=True).EmptyWorkingSet
    trim.argtypes = [ctypes.c_void_p]
    trim.restype = ctypes.c_int
    ok = trim(ctypes.c_void_p(-1))  # GetCurrentProcess pseudo-handle
    code = 0 if ok else ctypes.get_last_error()
    rec = dict(stage=stage, before=before, after=proc.memory_info().rss >> 20, error=code)
    report.setdefault("startup_reclaim", []).append(rec)
    print("HOST_RECLAIM", rec, flush=True)


def main():
    a = parse()
    if not os.environ.get("MICRODUCK_GPU_ENV"):
        raise SystemExit("use the local quiet3070.cmd launcher")
    from .driver import Driver, Teacher
    from .scene import make_env, terrain

    check_stop()
    tasks = selected_tasks(a.task)
    split = "dev" if a.mode == "preflight" else a.mode
    base = Teacher(a.policy)
    if a.out:
        a.out.mkdir(parents=True, exist_ok=False)
    report = {
        "status": "incomplete",
        "robot": a.robot,
        "mode": a.mode,
        "tasks": tasks,
        "level": a.level,
        "base_sha256": base.digest,
        "policy": a.policy,
        "head_mode": a.head_mode,
        "active_head": a.active_head,
        "wide_head": a.wide_head,
        "gait_mode": a.gait_mode,
        "compare": a.compare,
        "comparison_v11r_sha256": V11_SHA if a.compare else None,
        "rise_teacher": a.rise_teacher,
        "rise_sha256": V11_SHA if a.rise_teacher == "v11r" else base.digest,
        "residual_sha256": sha256(a.residual.read_bytes()).hexdigest() if a.residual else None,
        "worlds": a.worlds,
        "blocks": a.blocks,
        "offset": a.offset,
        "training": [],
        "episodes": {},
        "summary": {},
    }
    from .warp_pairs import scoped

    if a.trim_startup:
        release_startup("imports", report)
    with scoped(a.bounded_pairs) as info:
        env = make_env(
            a.worlds,
            a.level,
            split,
            a.robot,
            light=a.compact or a.record_lab or (a.active_head and a.mode == "preflight"),
            tiles=occupied_tiles(a, tasks, terrain),
        )
    try:
        if a.bounded_pairs and "count" not in info:
            raise RuntimeError("MJLab did not call the expected Warp builder")
        if "count" in info:
            report["pair_builder"] = info
        if a.robot == "r23c":
            report["assembly"] = env.assembly
            report["terrain_budget"] = env.terrain_budget
        d = Driver(
            env, base, a.rise_teacher, a.head_mode, a.gait_mode, a.robot, active_head=a.active_head
        )
        d.wide_head = a.wide_head
        d.level = a.level
        if a.trim_startup:
            release_startup("scene", report)
        if a.mode == "preflight":
            preflight(d, a.wide_head)
            return
        if a.mode == "train":
            train(d, a, tasks, report)
        else:
            evaluate(d, a, tasks, report)
        report["status"] = "complete"
        save(report, a.out)
        print("COMPLETE", a.mode, a.out, flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    main()
