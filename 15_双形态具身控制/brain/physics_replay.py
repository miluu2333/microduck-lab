"""Offline full Pilot + MuJoCo test. No device, renderer, network or fake clock."""
import argparse
from concurrent.futures import TimeoutError
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import arena
from pilot import Pilot
from pc_brain import Brain
from mini_vla import observe

PROMPT = "寻找红色标志并靠近后停稳"


def distance_to_sign(s):
    return math.hypot(arena.SIGNS[0][1] - s["x"], arena.SIGNS[0][2] - s["y"])


def pose(s):
    return {k: round(s[k], 5) for k in ("t", "x", "y", "yaw", "pan", "tilt", "vx", "height")}


def stationary_checks(brain, form):
    """Inject a near RGB image with a far ToF reading and zero odometry."""
    brain.reset()
    rgb = arena.camera(1.4, .49, 0.)
    results = []
    # Three contradictory readings must not complete a task. A nonzero velocity
    # interrupts three-frame confirmation even after the range becomes consistent.
    for i, speed in enumerate([0., 0., 0., 0., 0., .11, 0., 0., 0.]):
        state = dict(vx=speed, x=0., y=0., yaw=0., gait="pose" if form=="walk" else "roll",
                     obstacle_m=1.83 if i < 3 else .43, frame_id=i, session="conflict")
        intent = brain.infer("vla", PROMPT, rgb.copy(), form, state)
        assert intent["vx"] == intent["vy"] == intent["wz"] == 0.
        assert intent["skill"] == ("pause" if i < 3 else "hold" if i==8 else "settle")
        results.append(dict(tof=state["obstacle_m"], vx_observed=speed, skill=intent["skill"]))
    return {"form":form, "synthetic_sensor_disagreement":results}


def run(brain, provider, form, args):
    fusion = provider == "fusion"
    p = Pilot(engine="physics", form=form, brain=brain)
    seq = 0

    def send(op, **kwargs):
        nonlocal seq
        seq += 1
        p.command(dict(op=op, client="test_physics", epoch=p.epoch, seq=seq, stamp=time.monotonic(), **kwargs))

    try:
        send("start", mode="brain", provider="rua" if fusion else provider, fusion=fusion, prompt=PROMPT)
        start = time.monotonic()
        next_ping = start + .25
        trace = []
        counters = Counter()
        frames = 0
        last = None
        first_model = None
        max_delta = 0.
        initial = p.robot.state()
        for _ in range(args.limit):
            if p.mode == "idle":
                break
            if time.monotonic() >= next_ping:
                send("keep")
                next_ping = time.monotonic() + .25
            if p.pending:
                # Let the worker use one true 20 ms control period. Other physics steps
                # run as fast as the host allows. Never replace monotonic time or extend TTL.
                try:
                    intent, _finished = p.pending[2].result(timeout=.020)
                    if intent.get("vlm") and not first_model:
                        first_model = intent["vlm"]
                    counters["inferences"] += 1
                    if not intent.get("ok"):
                        counters["dropped"] += 1
                    if intent.get("vlm", {}).get("cached"):
                        counters["cache_hits"] += 1
                    if intent.get("policy") == "mini_vla":
                        counters["policy_calls"] += 1
                    if intent.get("skill") == "hold" and intent.get("ok"):
                        counters["hold"] += 1
                except TimeoutError:
                    pass
            p.tick()
            s = p.robot.state()
            if p.v > 0.:
                counters["forward_ticks"] += 1
            if abs(p.w) > .001:
                counters["turn_ticks"] += 1
            max_delta = max(max_delta, math.hypot(s["x"], s["y"]))
            if p.frame != frames or p.mode == "idle":
                frames = p.frame
                obs = observe(p.rgb, 0)
                marker = [round(float(v), 4) for v in obs] if obs else None
                if p.reason != last or p.steps % 50 == 1 or p.mode == "idle":
                    trace.append(dict(step=p.steps, pose=pose(s), cmd=[round(p.v, 4), round(p.w, 4)],
                                      reason=p.reason, marker=marker, tof=p.distance, latency_ms=p.inference_ms))
                last = p.reason
        wall = time.monotonic() - start
        state = p.robot.state()
        dist = distance_to_sign(state)
        moved = max_delta > .10
        done = p.mode == "idle" and p.v == p.w == 0.
        success = bool(done and moved and counters["hold"] and .32 <= dist <= .80 and not p.fault)
        result = dict(provider=provider, form=form, status=p.mode, reason=p.reason, steps=p.steps,
                      mode="physics", wall_s=round(wall, 3), initial=pose(initial), final=pose(state),
                      final_command=[p.v, p.w], fallen=p.fault, frame=p.frame,
                      near_target=dist <= .8, distance_to_sign=round(dist, 5), max_delta=round(max_delta, 5),
                      done=done, moved=moved, success=success, counters=dict(counters),
                      first_vlm=first_model, trace=trace)
        result["idle_without_motion"] = done and not moved
        result["settled"] = success and abs(state["vx"]) <= .05
        if done and not p.fault:
            # Diagnostic only. Pilot pauses in idle. Probe continued zero input on this
            # disposable plant, independent of the logged endpoint. Never overwrite it.
            coast = []
            for i in range(100):
                q = p.robot.step(0., 0., 0.)
                coast.append(math.hypot(q["x"]-state["x"], q["y"]-state["y"]))
                if q["fallen"]:
                    break
            result["zero_input_probe"] = dict(steps=i+1, pose=pose(q), fallen=q["fallen"],
                                              max_delta_m=round(max(coast), 5))
        print(provider, form, p.steps, p.mode, round(dist, 3), pose(state), p.reason,
              result.get("zero_input_probe", {}).get("max_delta_m"), flush=True)
        return result
    finally:
        p.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--providers", nargs="+", choices=["vla", "vlm", "fusion"], default=["fusion","vla","vlm"])
    parser.add_argument("--forms", nargs="+", choices=["walk", "roll"], default=["walk", "roll"])
    parser.add_argument("--limit", type=int, default=1250)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--label", choices=["trial","final"], default="final")
    args = parser.parse_args()
    suffix = "" if args.label == "final" else "." + args.label
    out = HERE / ("physics_replay"+suffix+".json")
    files = ["pc_brain.py","pilot.py","locomotion.py","mini_vla.py","arena.py"]
    report = dict(prompt=PROMPT, step_s=.02, step_limit=args.limit, clock="time.monotonic",
                  source_sha256={name:hashlib.sha256((HERE.parent / name).read_bytes()).hexdigest()
                                 for name in files}, runs=[])
    b = Brain()
    report["negative_checks"] = [stationary_checks(b, form) for form in args.forms]
    for repeat in range(args.repeat):
        for provider in args.providers:
            for form in args.forms:
                report["runs"].append(run(b, provider, form, args))
                report["successes"] = sum(r["success"] for r in report["runs"])
                report["settled"] = sum(r["settled"] for r in report["runs"])
                out.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)+"\n",
                               encoding="utf8")
    if report["settled"] != len(report["runs"]):
        raise SystemExit("One or more episodes failed to reach and settle")


if __name__ == "__main__":
    main()

