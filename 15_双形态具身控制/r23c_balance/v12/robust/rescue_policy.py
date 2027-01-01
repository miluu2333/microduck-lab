"""Causal re-entry gates for the trained hip and neck controller.

The V11R recurrent state already counts the current supine launch (slot 4)
and the number of 50 Hz commands in its current phase (slot 1). Do not use
the true base pose, ground truth contact, time of landing or a case label.
"""

from __future__ import annotations

import json
from hashlib import sha256
from pathlib import Path

from .hip_head import HipHead, clip, rule_id


def gate(min_attempt=1, lead_delay=0, turn_age=0, stalled=False, retry_turn=False):
    for n, lo, hi in ((min_attempt, 1, 3), (lead_delay, 0, 12), (turn_age, 0, 60)):
        if type(n) is not int or not lo <= n <= hi:
            raise ValueError("bad attempt or phase timer")
    if type(stalled) is not bool or type(retry_turn) is not bool:
        raise ValueError("bad turn flags")
    return {
        "min_attempt": min_attempt,
        "lead_delay": lead_delay,
        "turn_age": turn_age,
        "stalled": stalled,
        "retry_turn": retry_turn,
    }


def gate_id(cfg, rule):
    if cfg is None:
        return None
    if rule is None or cfg != gate(**cfg):
        raise ValueError("missing trigger or activation settings")
    if cfg["lead_delay"] and rule["when"] != "lead":
        raise ValueError("only a detected tuck may be delayed")
    text = json.dumps(cfg, sort_keys=True, allow_nan=False)
    return sha256(("r23c.retry.1/" + rule_id(rule) + text).encode()).hexdigest()


def load_gate(folder, task, rule):
    file = Path(folder) / "rescue.json"
    if task != "rise" or not file.is_file():
        return None
    obj = json.loads(file.read_text("utf8"))
    if obj["gate"] is None or gate_id(obj["gate"], rule) != obj["sha"]:
        raise ValueError("incorrect rescue settings")
    return obj["gate"]


def toward_back(obs):
    # The unit down-vector evolves in body coordinates as -omega x g.
    # d(-gx)/dt = wy*gz - wz*gy. A positive slope means we are already rolling back.
    return float(obs[1]) * float(obs[5]) - float(obs[2]) * float(obs[4])


def turn_gain(cfg, ticks, attempt, rate):
    if ticks <= cfg["turn_age"] or (cfg["retry_turn"] and attempt < 1):
        return 0.0
    return clip((0.9 - rate) / 0.9) if cfg["stalled"] else 1.0


class RescueHead(HipHead):
    """Freeze the envelope during anticipation. Never read a future hip velocity."""

    def __init__(self, w, rule, cfg, session=None):
        gate_id(cfg, rule)
        super().__init__(w, rule, session)
        self.cfg = cfg
        self.turn_trace = []
        self.attempts = []
        self.sweep = []
        self.bows = []

    def sample(self, obs, raw, mode, memory=None):
        if memory is None:
            memory = self.session.teachers["rise"].memory
        ticks, attempt = int(memory[0, 1]), int(memory[0, 4])
        if mode != memory[0, 0] or ticks < 1 or attempt < 0:
            raise ValueError("expected V11R next_memory from current control step")
        i = len(self.commands)
        self.attempts.append(attempt)
        r, cfg = self.rule, self.cfg
        rate = toward_back(obs)
        scale = turn_gain(cfg, ticks, attempt, rate) if mode in (3, 4) else 0.0
        # A tuck arms the parent on this very step. With a positive delay,
        # do not advance the 14-sample bow envelope until the delay expires.
        since = i - self.events[-1] if self.events and self.state[3] >= 0 else 0
        waiting = since < cfg["lead_delay"]
        allowed = not waiting and attempt >= cfg["min_attempt"]
        self.rule = dict(r, roll=r["roll"] * scale, bow=r["bow"] if allowed else 0.0)
        try:
            result = super().sample(obs, raw, mode)
        finally:
            self.rule = r
        if waiting and self.state[3] >= 0:
            self.state[3] = 0
        if self.roll_steps and self.roll_steps[-1] == i:
            self.turn_trace.append((i, ticks, attempt, rate))
            if scale and r["roll"]:
                self.sweep.append(i)
        start_age = 5 if r["when"] == "lag" else 1
        if self.state[3] == start_age and allowed and r["bow"] and self.events[-1] >= r["wait"]:
            self.bows.append(i)
        return result

    def label(self, row):
        super().label(row)
        row.update(
            attempts=[self.attempts[k] for k in self.events],
            tuck_counts=[self.attempts[k] for k in self.tucks],
            extension_counts=[self.attempts[k] for k in self.extensions],
            started_bows=self.bows,
            started_sweep=self.sweep[0] if self.sweep else None,
            sweep_frames=len(self.sweep),
        )
        return row


def first_turn(trace, cfg):
    """Replay a causal trigger only up to its first nonzero request."""
    return next((k for k, ticks, n, rate in trace if turn_gain(cfg, ticks, n, rate)), None)
