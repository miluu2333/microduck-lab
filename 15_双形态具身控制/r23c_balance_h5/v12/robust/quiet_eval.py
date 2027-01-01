"""Paired regression and untouched-start evaluation, one R23C at a time."""

from __future__ import annotations

import json
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path

import numpy as np

from .active_policy import AXES, SHAPE, TASKS, digest, read_weights
from .base import check_stop
from .protocol import HEAD
from .quiet import Budget, restrict
from .quiet_fit import Session, code_chain, scenario
from .scoring import summarize

# These blocks never populate the search direction estimator. The official,
# all-task MJLab holdout stream is intentionally untouched by this native test.
STAGES = {
    "screen": (840, 14, 16),
    "confirm": (1428, 14, 16),
    "audit": (4200, 28, 32),
    "repeat": (8400, 28, 32),
}


def mean(x):
    return round(float(np.mean(x)), 6) if len(x) else None


def stats(task, rows):
    s = summarize(rows)
    s.update(
        strict=sum(r["strict"] for r in rows),
        head_overruns=sum(r["head_overrun_deg"] > 0 for r in rows),
        peak_head_overrun_deg=max(r["head_overrun_deg"] for r in rows),
        intervention_count=sum(r["assisted_frames"] > 0 for r in rows),
        avg_reward=mean([r["return"] for r in rows]),
        mean_stable=mean([r["stable_frac"] for r in rows]),
        peak_head_N=max(r["head_peak_N"] for r in rows),
        mean_head_peak_N=mean([r["head_peak_N"] for r in rows]),
        max_added_deg=np.max([r["added_max_deg"] for r in rows], axis=0).tolist(),
    )
    if "span_deg" in rows[0]:
        s["median_span_deg"] = np.round(np.median([r["span_deg"] for r in rows], axis=0), 2).tolist()
    if task == "rise":
        s.update(
            mean_s_or_10=mean([r["hold_start_s"] if r["passed"] else 10 for r in rows]),
            relapses=sum(r["lost_after_hold"] for r in rows),
        )
    else:
        pulses = [q for r in rows for q in r["pushes"]]
        s.update(
            pushes=len(pulses),
            recovered_count=sum(u["passed"] for u in pulses),
            max_drift_mean_cm=mean([100 * r["max_drift_m"] for r in rows]),
            max_drift_median_cm=round(float(np.median([100 * r["max_drift_m"] for r in rows])), 5),
            recovery_s_or_2=mean([u["recover_s"] if u["passed"] else 2 for u in pulses]),
            mean_peak_deg=mean([u["peak_deg"] for u in pulses]),
            track_rad=np.round(np.mean([r["head_rmse_rad"] for r in rows], axis=0), 5).tolist(),
        )
    return s


def compare(task, base, learned):
    if not base or [r["pair"] for r in base] != [r["pair"] for r in learned]:
        raise ValueError("unpaired cases")
    common = [(x, y) for x, y in zip(base, learned, strict=True) if x["passed"] and y["passed"]]
    delta = [y["return"] - x["return"] for x, y in zip(base, learned, strict=True)]
    d = {
        "both": len(common),
        "saved": sum(r["passed"] for r in learned) - len(common),
        "lost": sum(r["passed"] for r in base) - len(common),
        "mean_return_delta": mean(delta),
    }
    if task == "rise":
        change = [x["hold_start_s"] - y["hold_start_s"] for x, y in common]
        d.update(
            faster=sum(x > 0.009 for x in change),
            slower=sum(x < -0.009 for x in change),
            common_mean_time_saved=mean(change),
            common_original=mean([x["hold_start_s"] for x, y in common]),
            common_trained=mean([y["hold_start_s"] for x, y in common]),
        )
    else:
        pu = [
            (a["recover_s"], b["recover_s"])
            for x, y in zip(base, learned, strict=True)
            for a, b in zip(x["pushes"], y["pushes"], strict=True)
            if a["passed"] and b["passed"]
        ]
        d.update(
            common_pushes=len(pu),
            faster=sum(a - b > 0.009 for a, b in pu),
            slower=sum(b - a > 0.009 for a, b in pu),
            common_mean_s_saved=mean([a - b for a, b in pu]),
            common_drift_saved_cm=mean([100 * (a["max_drift_m"] - b["max_drift_m"]) for a, b in common]),
        )
    return d


class Tape:
    """Optional export of actual transforms and sensors for the existing offline lab."""

    def begin(self, sim, p, normal):
        import mujoco as mj

        from world import HOME

        from .r23c import BODY_HEAD

        self.home = HOME
        self.mj = mj
        self.normal = normal
        self.p = p
        self.ids = np.array([sim.m.body(name).id for name in BODY_HEAD])
        mass = sim.m.body_mass[self.ids]
        self.ratio = mass / mass.sum()
        self.q0 = sim.d.qpos.copy()
        self.bodies = [self.pose(sim.d)]
        self.yaw = float(np.arctan2(sim.d.xmat[1, 3], sim.d.xmat[1, 0]))
        self.x = []

    @staticmethod
    def pose(d):
        return np.column_stack((d.xpos[1:], d.xquat[1:]))

    def frame(self, sim, k, foot, raw, goal, head, load):
        d = sim.d
        self.mj.mj_subtreeVel(sim.m, d)
        self.bodies.append(self.pose(d))
        rel = d.xmat[sim.base].reshape(3, 3).T @ (self.ratio @ d.xipos[self.ids] - d.xpos[sim.base])
        self.x.append(
            np.concatenate(
                [
                    d.subtree_com[1],
                    d.subtree_linvel[1],
                    foot.ravel(),
                    raw - goal,
                    d.qpos[7:] - self.home,
                    goal - self.home,
                    d.xfrc_applied[sim.base],
                    rel,
                    [load],
                ]
            )
        )

    def finish(self, row, tr):
        x = np.array(self.x)
        p = self.p
        com, vc, feet = x[:, :3], x[:, 3:6], x[:, 6:12].reshape((-1, 2, 3))
        forces = np.stack((tr["left"], tr["right"]), 1)
        shares = forces / np.maximum(forces.sum(1, keepdims=True), 0.01)
        shares[~(forces > 0.25).any(1)] = 0.5
        support = np.sum(feet * shares[:, :, None], 1)
        h = np.clip(com[:, 2] - support[:, 2], 0.04, 0.22)
        cp = com[:, :2] + vc[:, :2] * np.sqrt(h[:, None] / 9.81)
        ref = p.head[:, 0] if p.task == "balance" else np.zeros((p.steps, 4))
        q = x[:, 26:40][:, HEAD]
        row["span_deg"] = np.round(np.rad2deg(np.ptp(q, axis=0)), 4).tolist()
        row["goal_span_deg"] = np.round(np.rad2deg(np.ptp(x[:, 40:54][:, HEAD], axis=0)), 4).tolist()
        row["q_deg"] = np.round(
            np.rad2deg([q.min(0) + self.home[list(HEAD)], q.max(0) + self.home[list(HEAD)]]), 3
        ).tolist()
        row["head_com_span_mm"] = np.round(1000 * np.ptp(x[:, 60:63], axis=0), 4).tolist()
        self.data = dict(
            **tr,
            capture=np.linalg.norm(cp - support[:, :2], axis=1),
            head_err=np.linalg.norm(q - ref, axis=1),
            raw_clip=x[:, 12:26],
            joint=x[:, 26:40],
            goal=x[:, 40:54],
            wrench=x[:, 54:60],
            twist=p.twist[:, 0],
            head_command=ref,
            feet=feet,
            com=com,
            bodies=np.array(self.bodies),
            normal=self.normal,
            head_load=x[:, 63],
            head_com=x[:, 60],
            q0=self.q0,
            yaw0=self.yaw,
        )

    def write(self, dest):
        with dest.with_suffix(".part").open("wb") as f:
            np.savez_compressed(f, **self.data)
        dest.with_suffix(".part").replace(dest)


class HipTape(Tape):
    """Match each 50 Hz command to the IMU and hip rates that caused it."""

    def __init__(self, session, actor):
        self.actor = actor
        self.original = session.teachers["rise"]
        self.slots = []
        self.inputs = []

    def read_input(self, sim):
        self.g = -float(sim.gravity()[0])
        self.imu = np.concatenate((sim.d.qvel[3:6], sim.gravity())).copy()
        self.h = 0.5 * float(sim.d.qvel[8] - sim.d.qvel[17])

    def begin(self, sim, p, normal):
        super().begin(sim, p, normal)
        self.read_input(sim)

    def frame(self, sim, k, foot, raw, goal, head, load):
        super().frame(sim, k, foot, raw, goal, head, load)
        if self.actor is None:
            mode = float(self.original.memory[0, 0])
            bias = np.zeros(4)
            sweep = 0.0
        else:
            mode = float(self.actor.memory[0, 0])
            bias = self.actor.commands[-1]
            sweep = float(self.actor.state[0, 12]) if self.actor.rule else 0.0
        mem = (self.original if self.actor is None else self.actor).memory[0]
        self.inputs.append([*self.imu, mem[1], mem[4], (raw[2] - raw[11]) / 2, raw[6] - bias[1]])
        self.slots.append((self.h, self.g, bias[0], bias[1], mode, sweep))
        self.read_input(sim)

    def finish(self, row, tr):
        super().finish(row, tr)
        a = np.asarray(self.slots)
        assert a.shape == (self.p.steps, 6) and np.isfinite(a).all()
        np.testing.assert_allclose(
            np.rad2deg(np.max(abs(a[:, 2:4]), axis=0)), row["added_max_deg"][:2], atol=0.00001
        )
        self.data["coordination"] = a
        q = self.data["joint"] + self.home
        self.data["hip_bend"] = (q[:, 2] - q[:, 11]) / 2
        # Pre-command gyro, down vector, phase age, attempt, parent hip and pitch.
        # Kept outside the observation interface. Used for offline event alignment.
        self.data["signals"] = np.asarray(self.inputs)
        assert self.data["signals"].shape == (self.p.steps, 10)
        assert np.isfinite(self.data["signals"]).all()


def evaluate(a):
    from common import save

    check_stop()
    pace = Budget(a.share)
    final = a.stage in ("audit", "repeat")
    if a.bundle and a.candidates:
        raise ValueError("a bundle represents a single frozen policy")
    if final and a.candidates:
        raise ValueError("freeze a single policy before any independent comparison")
    if a.out.exists() and not a.resume:
        raise FileExistsError(a.out)
    a.out.mkdir(exist_ok=True, parents=True)
    session = Session(pace, not final)
    offset, nrise, nbal = STAGES[a.stage]
    for task in TASKS if a.task == "both" else (a.task,):
        path = a.out / f"{task}.json"
        if a.candidates:
            files = {f"iter{i}": a.fit / f"{task}_{i:04}.json" for i in a.candidates}
        else:
            files = {"learned": a.fit / f"{task}.json"}
        arms = {"base": np.zeros(SHAPE), **{k: read_weights(p, task) for k, p in files.items()}}
        n = nrise if task == "rise" else nbal
        ids = {k: digest(w) for k, w in arms.items()}
        model = None
        if a.bundle:
            from . import active_runtime as runtime

            model = runtime.Combined(a.bundle, task, arms["learned"])
        header = {
            "task": task,
            "stage": a.stage,
            "n": n,
            "first_block": offset,
            "models": ids,
            "hashes": session.hashes,
            "code": code_chain(),
            "axes": list(AXES),
            "backend": "native-BAM" if final else "native-search",
            "split": "dev",
            "worlds": 1,
            "frames": bool(a.tape),
            "evaluator": sha256(Path(__file__).read_bytes()).hexdigest(),
            "onnx": model.sha if model is not None else None,
            "runtime_code": sha256(Path(runtime.__file__).read_bytes()).hexdigest()
            if model is not None
            else None,
        }
        if a.resume and path.exists():
            doc = json.loads(path.read_text("utf8"))
            if any(doc[k] != v for k, v in header.items()):
                raise ValueError("resume inputs changed")
        else:
            doc = dict(**header, status="running", episodes={k: [] for k in arms}, summary={}, deltas={})
        ep = doc["episodes"]
        if len({len(v) for v in ep.values()}) != 1:
            raise ValueError("unsafe partial state")
        for i in range(len(ep["base"]), n):
            check_stop()
            case = scenario(task, offset + i, "dev")
            for key, x in arms.items():
                tape = Tape() if a.tape else None
                if final and task == "rise" and model is not None and a.tape:
                    tape = HipTape(session, model if key == "learned" else None)
                if key == "learned" and model is not None:
                    row = runtime.audit_roll(session, case, x, model, observe=tape)
                else:
                    row = session.roll(case, x, observe=tape, raw_base=key == "base")
                if tape:
                    tape.write(a.out / f"{task}_{i:02}_{key}.npz")
                ep[key].append(row)
            doc["summary"] = {k: stats(task, v) for k, v in ep.items()}
            doc["deltas"] = {k: compare(task, ep["base"], v) for k, v in ep.items() if k != "base"}
            doc["runtime"] = pace.stats()
            save(path, doc)
            print(
                "PAIR",
                a.stage,
                task,
                i + 1,
                "/",
                n,
                "passes",
                [v["passed"] for v in doc["summary"].values()],
                "returns",
                [r[-1]["return"] for r in ep.values()],
                flush=True,
            )
        doc["status"] = "complete"
        save(path, doc)
        print("COMPLETE", a.stage, task, doc["deltas"], pace.stats(), flush=True)


def main():
    restrict()
    p = ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=STAGES, required=True)
    p.add_argument("--task", choices=(*TASKS, "both"), default="both")
    p.add_argument("--fit", type=Path, required=True)
    p.add_argument("--bundle", type=Path, help="run the combined ONNX in the learned arm")
    p.add_argument("--candidates", nargs="+", type=int)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--tape", action="store_true")
    p.add_argument("--share", type=float, default=0.27)
    evaluate(p.parse_args())


if __name__ == "__main__":
    main()
