"""Reproducible scenarios. SI units, native VelStand 50 Hz contract, no simulator imports."""

from dataclasses import dataclass

import numpy as np

TASKS = ("rise", "balance", "gait")
# Neither development cases nor acceptance cases are sampled by the training loop.
STREAMS = {"train": 381727, "dev": 540207, "holdout": 872331}
DT = 0.02
HORIZON = {"rise": 500, "balance": 350, "gait": 400}
HEAD = (5, 6, 7, 8)  # action slots only, never joint indices on the backlash model
LEGS = (0, 1, 2, 3, 4, 9, 10, 11, 12, 13)
HEAD_RMSE_MAX = (0.14, 0.18, 0.15, 0.08)
HEAD_AMPLITUDE = np.array([0.115, 0.30, 0.265, 0.060])
# Absolute radian soft corridors for *added* head control only, not hardware limits.
ASSIST_LOW = (-0.224, -0.20, -0.28, -0.078)
ASSIST_HIGH = (0.405, 0.725, 0.28, 0.078)
ASSIST_RATE = (2.45, 2.80, 1.30, 0.80)
POSES = ("belly", "back", "side_a", "side_b", "inverted", "oblique", "random_SO3")
LEVELS = ("level", "moderate", "combined", "stress")
# Lower and upper delivered horizontal impulse in N s, not velocity overrides.
IMPULSE = ((0.0, 0.0), (0.025, 0.075), (0.055, 0.145), (0.15, 0.28))
FRICTION = ((0.85, 1.15), (0.65, 1.25), (0.42, 1.30), (0.28, 1.40))
COM = ((0.003, 0.002), (0.008, 0.004), (0.015, 0.010), (0.019, 0.012))
SHAPE = (61, 14)
BASE_SHA = "8de853b534d7db067472cadf5759a4b2dd60b6a588033cdfe0aeadf25b337984"


def episode_seed(split, task, block, level):
    if block < 0 or not 0 <= level < len(LEVELS):
        raise ValueError("invalid block or level")
    return int(
        np.random.SeedSequence([STREAMS[split], TASKS.index(task), block, level]).generate_state(1)[0]
        % 2147483647
    )


def fallen_quats(rng, kinds):
    """Uniform yaw plus tilted bodies. SO(3) samples reject starts within 50° of upright."""
    q = np.empty((len(kinds), 4))
    for i, kind in enumerate(kinds):
        if kind == 6:
            while True:
                u = rng.normal(size=4)
                u /= np.linalg.norm(u)
                if 1 - 2 * (u[1] ** 2 + u[2] ** 2) < np.cos(np.deg2rad(50)):
                    q[i] = u
                    break
            continue
        axis = [
            np.pi / 2,
            -np.pi / 2,
            0.0,
            np.pi,
            rng.uniform(-np.pi, np.pi),
            rng.uniform(-np.pi, np.pi),
        ][kind]
        angle = [90.0, 90.0, 90.0, 90.0, 176.0, rng.uniform(62, 153)][kind]
        h = np.deg2rad(angle + rng.uniform(-6, 6)) / 2
        a = rng.uniform(-np.pi, np.pi) / 2
        q[i] = [
            np.cos(h) * np.cos(a),
            np.sin(h) * np.cos(axis + a),
            np.sin(h) * np.sin(axis + a),
            np.cos(h) * np.sin(a),
        ]
    return q


def smooth(t):
    x = np.clip(t, 0, 1)
    return x * x * (3 - 2 * x)


def head_track(rng, t, n, level):
    # Exogenous and smooth. In particular, there is no action-dependent stop condition.
    amp = HEAD_AMPLITUDE * rng.uniform(0.76, 1.0, (n, 4)) * (0.32, 0.64, 1.0, 1.0)[level]
    freq = rng.uniform(0.42, 0.96, (n, 4)) * (0.62, 0.8, 1.0, 1.22)[level]
    p = rng.uniform(-np.pi, np.pi, (2, n, 4))
    phase = t[:, None, None] * freq * (2 * np.pi)
    x = 0.76 * np.sin(phase + p[0]) + 0.24 * np.sin(1.67 * phase + p[1])
    delta = amp * x
    # 0.3491 home -> at most 0.4091 commanded, below R23C's single-axis +0.46 bound.
    delta[..., 0] -= 0.055
    return delta * smooth((t - 0.32) / 0.8)[:, None, None]


@dataclass
class Plan:
    task: str
    split: str
    level: int
    block: int
    seed: int
    cols: np.ndarray
    rows: np.ndarray
    offset: np.ndarray
    start_q: np.ndarray
    pose: np.ndarray
    random_joints: np.ndarray
    twist: np.ndarray
    head: np.ndarray
    force: np.ndarray
    pulses: np.ndarray

    @property
    def steps(self):
        return len(self.force)


def stage_rise_drag(p, freshly_drawn):
    """One call after reset. Stage only the viscous force, never the test surface."""
    if p.task != "rise" or p.split != "train" or p.level not in (1, 2):
        return 1.0
    scale = 0.0 if p.level == 1 else (0.15, 0.35, 0.65, 1.0)[p.block % 4]
    # Dry tiles always have a zero wrench. reset_mud resamples all three arrays.
    if set(freshly_drawn) != {"xy", "z", "rot"}:
        raise ValueError("unexpected mud state")
    for values in freshly_drawn.values():
        if tuple(values.shape) != (len(p.cols),):
            raise ValueError("wrong number of drag values")
    for values in freshly_drawn.values():
        values *= scale
    return scale


def bins(task, level, ntypes=16):
    # At level zero there is one surface and only the four cardinal poses.
    if level == 0:
        return 4 if task == "rise" else 1
    return len(POSES) * ntypes if task == "rise" else ntypes


def indices(p):
    if p.task != "rise":
        return p.cols
    if p.level == 0:
        return p.pose
    return p.cols * len(POSES) + p.pose


def plan(task, split, block, level, n, ntypes=16, nrows=4, weights=None):
    """A case is unchanged when the head is locked in the comparison arm."""
    if n < 1 or n > 16:
        raise ValueError("use 1..16 environments, normally 4 or 8")
    if weights is not None and split != "train":
        raise ValueError("adaptive sampling is training-only")
    seed = episode_seed(split, task, block, level)
    rng = np.random.default_rng(seed)
    t = np.arange(HORIZON[task]) * DT
    k = np.arange(n) + block * n
    subpose = None
    if split == "train":
        if weights is not None:
            count = bins(task, level, ntypes)
            if len(weights) != count:
                raise ValueError("wrong failure table for stage")
            selected = rng.choice(count, n, p=weights)
            if task == "rise":
                cols, subpose = np.divmod(selected, len(POSES) if level else 4)
            else:
                cols = selected
        else:
            cols = rng.choice(ntypes, n)
        rows = rng.integers(0, nrows, n)
    else:
        # One complete permutation per 16 episodes irrespective of batch size.
        cols = (k * 5 + 3 + (7 if split == "holdout" else 0)) % ntypes
        rows = (k // ntypes + k * 3 + (split == "holdout")) % nrows
    if level == 0:
        cols[:] = 0
    if level == 1:
        rows %= min(2, nrows)
    # Alternate the original flat landing pads with off-centre contacts.
    off = rng.uniform(-0.18, 0.18, (n, 2))
    outside = (k // ntypes % 4 != 3) & (level >= 1)
    off[outside, 0] += rng.choice([-1.0, 1.0], n)[outside] * rng.uniform(1.03, 1.46, n)[outside]
    if split == "train":
        off[rng.random(n) < 0.18] *= 0.16
    pose = (k % len(POSES)) if split != "train" else rng.integers(len(POSES), size=n)
    if subpose is not None:
        pose = subpose
    if level == 0:
        pose %= 4
    start_q = fallen_quats(rng, pose)
    random_joints = (rng.random(n) < (0.0, 0.35, 0.68, 0.90)[level]) | (pose == 6)
    twist = np.zeros((len(t), n, 3))
    if task == "gait":
        speed = rng.choice([0.16, 0.22, 0.28], size=n)
        yaw = rng.choice([0.35, 0.75, 1.0], size=n) * np.where((k + k // ntypes) % 2, -1.0, 1.0)
        twist[:, :, 0] = (smooth((t - 0.55) / 0.40) - smooth((t - 3.18) / 0.42))[:, None] * speed
        twist[:, :, 2] = (smooth((t - 3.68) / 0.36) - smooth((t - 5.98) / 0.42))[:, None] * yaw
    head = head_track(rng, t, n, level)
    force = np.zeros((len(t), n, 3))
    pulses = np.zeros((n, 2, 2), dtype=int)
    if task != "rise" and level:
        for i in range(n):
            for j, at in enumerate((1.86, 4.58)):
                start = round((at + rng.uniform(-0.23, 0.23)) / DT)
                end = start + int(rng.integers(4, 9))
                # Relative to initial body yaw, including both lateral directions.
                a = (k[i] * 3 + j * 2 + 3 * (k[i] // ntypes)) * np.pi / 4 + rng.uniform(-0.19, 0.19)
                f = rng.uniform(*IMPULSE[level]) / ((end - start) * DT)
                force[start:end, i, :2] = f * np.array([np.cos(a), np.sin(a)])
                pulses[i, j] = (start, end)
    if task == "gait" and split == "train" and level:
        # Tests always retain both pulses. A quarter of training examples start
        # AND turn unaided; another quarter get a push only during the turn.
        slots = (rng.permutation(n) + block) % 4
        for i, slot in enumerate(slots):
            if slot <= 1:
                a, b = pulses[i, 0]
                force[a:b, i] = 0.0
                pulses[i, 0] = 0
            if slot == 0:
                a, b = pulses[i, 1]
                force[a:b, i] = 0.0
                pulses[i, 1] = 0
    return Plan(
        task,
        split,
        level,
        block,
        seed,
        cols,
        rows,
        off,
        start_q,
        pose,
        random_joints,
        twist,
        head,
        force,
        pulses,
    )


class FailureSampler:
    """Balance uniform coverage with an EMA of difficulty, never train on held-out cases."""

    def __init__(self, n):
        self.rate = np.full(n, 0.5)

    def update(self, cols, passed, split):
        if split != "train":
            raise ValueError("reserved cases must not feed the training sampler")
        for c in np.unique(cols):
            self.rate[c] = 0.8 * self.rate[c] + 0.2 * (1.0 - np.mean(passed[cols == c]))

    def weights(self):
        w = np.clip(self.rate, 0.10, 0.85)
        return 0.5 / len(w) + 0.5 * w / w.sum()


def broaden(target):
    """Stretch a head-command trace primarily toward forward reach, not toward the battery.

    Preserve the seed, phase, original command onset, and yaw/roll perturbations.
    The four channels are relative to the ~0.349 rad home of both pitch axes.
    """
    t = np.arange(len(target)) * DT
    ramp = smooth((t - 0.32) / 0.8).reshape((-1,) + (1,) * (target.ndim - 2))
    result = target.copy()
    result[..., 0] = (target[..., 0] + 0.055 * ramp) * (0.30 / 0.115) - 0.24 * ramp
    result[..., 1] = target[..., 1] * 1.35 - 0.035 * ramp
    # Keep a slew ceiling independent of random phase/frequency draws.
    rates = np.array([2.35, 3.05, 2.1, 0.8]) * DT
    for k in range(1, len(result)):
        result[k] = result[k - 1] + np.clip(result[k] - result[k - 1], -rates, rates)
    return result


def head_drive(target, mode):
    """Candidate roll-axis compensation for servo friction. Keep the test reference unchanged.

    No feedback from hidden simulation quantities. Only present/past targets are used.
    """
    if mode == "direct":
        return target.copy()
    if mode != "roll":
        raise ValueError(mode)
    command = target.copy()
    z = target[..., 3]
    vel = np.diff(z, axis=0, prepend=z[:1]) / DT
    request = np.clip(z + 0.037 * np.tanh(z / 0.015) + 0.05 * vel, -0.078, 0.078)
    last = np.zeros_like(z[0])
    for k in range(len(z)):
        last = last + np.clip(request[k] - last, -DT, DT)
        command[k, :, 3] = last
    return command


class GaitCalibrator:
    """Optional command mapping for the frozen teacher; never modify the evaluation target."""

    def __init__(self, n, r23c=False, heading=False):
        self.r23c = r23c
        self.heading = heading
        self.yaw_drift = np.zeros(n)
        self.rate = np.zeros(n)
        self.angle_error = np.zeros(n)
        self.prev_yaw = np.zeros(n)

    def apply(self, actor):
        if actor.shape != (len(self.angle_error), SHAPE[0]):
            raise ValueError("VelStand inputs required")
        # Only the same gyro and projected-gravity signal as the actor are available.
        omega = -(actor[:, :3] * actor[:, 3:6]).sum(1)
        x = actor[:, 48]
        z = actor[:, 50]
        active = np.abs(x) + np.abs(z) > 1e-5
        self.angle_error = np.where(
            active, np.clip(self.angle_error + DT * (self.prev_yaw - omega), -0.40, 0.40), 0.0
        )
        self.prev_yaw = z.copy()
        out = actor.copy()
        # Prior pilot: +.20 -> .068, +.30 -> .14, yaw ±.80 -> approx ±1.2.
        # Stay within the frozen teacher's command range and preserve a true stop.
        out[:, 48] = np.clip(x + np.sign(x) * 0.145 * smooth(np.abs(x) / 0.16), -0.395, 0.395)
        if self.r23c:
            # A separately labeled R23C development variant. Never silently apply
            # a simulator's speed map to a different actuator or observation model.
            out[:, 48] = np.sign(x) * np.interp(
                np.abs(x), [0.0, 0.16, 0.22, 0.28], [0.0, 0.37, 0.385, 0.395]
            )
        out[:, 50] = np.clip(0.68 * z + 0.90 * self.angle_error, -1.0, 1.0)
        if self.heading:
            # Relative ZYX heading from body gyro q,r and gravity g=-R^T e_z.
            # Discard rotations about body x. Avoid amplifying noise near gimbal lock.
            straight = (np.abs(x) > 1e-5) & (np.abs(z) < 1e-5) & (actor[:, 5] < -0.50)
            yz = actor[:, 4:6]
            yaw_rate = -(actor[:, 1:3] * yz).sum(1) / np.maximum((yz * yz).sum(1), 0.25)
            self.rate = np.where(straight, 0.82 * self.rate + 0.18 * yaw_rate, 0.0)
            self.yaw_drift = np.where(
                straight, np.clip(self.yaw_drift + DT * yaw_rate, -0.45, 0.45), 0.0
            )
            correction = np.clip(-2.30 * self.yaw_drift - 0.10 * self.rate, -0.60, 0.60)
            out[:, 50] = np.where(straight, smooth(np.abs(x) / 0.10) * correction, out[:, 50])
        return out
