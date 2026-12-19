"""CPU-only unit tests for the pure outer-loop controller ``roller_control.py``.

Run in WSL Ubuntu-22.04 from ``rl_v1/``::

    CUDA_VISIBLE_DEVICES="" ~/venvs/microduck_rl/bin/python -m unittest -v test_roller_control

Scope: pure controller module only (branch A, D1/D3).  These tests do NOT
integrate the controller into ``roller_env.py``, do NOT run simulation,
training, evaluation or GPU work, and do NOT claim that the gains are tuned or
that the controller is board-ready.  The closed-loop test uses a toy
first-order yaw-rate plant, not the roller dynamics.
"""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
os.chdir(HERE)  # keep relative course.json reads stable

import torch

import roller_control as rctl
from roller_control import (
    OBS_WZ_LIMIT,
    WMAX_DEFAULT,
    YawPidParams,
    YawPidState,
    guard_course,
    guard_evaluator_heading_cells,
    guard_profile_cell,
    profile_peak_rate,
    to_obs_wz,
    yaw_pid_step,
)


def T(x):
    """Convert a scalar/list to a CPU float32 tensor; tensors pass through."""
    if isinstance(x, torch.Tensor):
        return x
    if isinstance(x, (list, tuple)):
        return torch.tensor(x, dtype=torch.float32)
    return torch.tensor(float(x), dtype=torch.float32)


def pid(e, yaw_rate=0.0, ref=0.0, state=None, reset=None, **kw):
    r = None
    if reset is not None:
        if isinstance(reset, torch.Tensor):
            r = reset
        elif isinstance(reset, (list, tuple)):
            r = torch.tensor(reset, dtype=torch.bool)
        else:
            r = torch.tensor(bool(reset), dtype=torch.bool)
    return yaw_pid_step(T(e), T(yaw_rate), T(ref), state, reset=r, **kw)


def _run_closed_loop(target, *, seconds=6.0, tau=0.1, dt=0.02, **kw):
    """Toy plant: first-order yaw-rate tracking + yaw integration (CPU)."""
    state = YawPidState.zeros(1)
    yaw = 0.0
    yaw_rate = 0.0
    rows = []
    for _ in range(int(round(seconds / dt))):
        e = target - yaw
        out = pid(e, yaw_rate, 0.0, state, dt=dt, **kw)
        state = out.state
        wz = float(out.wz_cmd)
        yaw_rate += (dt / tau) * (wz - yaw_rate)
        yaw += dt * yaw_rate
        rows.append((e, yaw, yaw_rate, wz))
    return rows


class TestDefaultsAndUnits(unittest.TestCase):
    def test_defaults_match_signed_decisions(self):
        p = YawPidParams()
        self.assertEqual(p.dt, 0.02)
        self.assertEqual(p.wmax, WMAX_DEFAULT)
        self.assertEqual(p.wmax, 0.6)
        self.assertEqual(p.kp, 2.0)
        self.assertEqual(p.ki, 0.0)  # D3: first version is P+FF
        self.assertEqual(p.kd, 0.03)
        self.assertEqual(p.k_ff, 1.0)
        self.assertEqual(p.e_clip, 0.6)
        self.assertEqual(p.i_max, 0.15)
        self.assertEqual(p.anti_windup, "conditional")
        self.assertEqual(OBS_WZ_LIMIT, 0.6)
        self.assertEqual(rctl.DT_DEFAULT, 0.02)

    def test_sign_convention_left_positive(self):
        # e = target - yaw, left positive; positive e must produce positive wz.
        out = pid(0.05, kp=2.0, ki=0.0, kd=0.0, k_ff=0.0)
        self.assertAlmostEqual(float(out.wz_cmd), 0.10, places=6)
        out = pid(-0.05, kp=2.0, ki=0.0, kd=0.0, k_ff=0.0)
        self.assertAlmostEqual(float(out.wz_cmd), -0.10, places=6)
        # feed-forward has the same sign as the target rate
        out = pid(0.0, ref=0.2, kp=2.0, ki=0.0, kd=0.0, k_ff=1.0)
        self.assertAlmostEqual(float(out.wz_cmd), 0.2, places=6)
        out = pid(0.0, ref=-0.2, kp=2.0, ki=0.0, kd=0.0, k_ff=1.0)
        self.assertAlmostEqual(float(out.wz_cmd), -0.2, places=6)

    def test_zero_error_zero_wz(self):
        for ki in (0.0, 0.3):
            out = pid(0.0, 0.0, 0.0, YawPidState.zeros(1), kp=2.0, ki=ki, kd=0.03, k_ff=1.0)
            self.assertEqual(float(out.wz_cmd), 0.0)
            self.assertEqual(float(out.wz_unsat), 0.0)
            self.assertEqual(float(out.integral), 0.0)
            self.assertFalse(bool(out.saturated))
            self.assertFalse(bool(out.reset))
            self.assertFalse(bool(out.nonfinite))


class TestLimitsAndFeedForward(unittest.TestCase):
    def test_clip_wmax(self):
        for e, expected in ((0.4, 0.6), (-0.4, -0.6), (0.6, 0.6), (-0.6, -0.6)):
            out = pid(e, kp=2.0, ki=0.0, kd=0.0, k_ff=0.0)
            self.assertAlmostEqual(float(out.wz_cmd), expected, places=6)
            self.assertTrue(bool(out.saturated))
            self.assertLessEqual(abs(float(out.wz_cmd)), 0.6 + 1e-6)
        # unsaturated case keeps the P gain
        out = pid(0.2, kp=2.0, ki=0.0, kd=0.0, k_ff=0.0)
        self.assertAlmostEqual(float(out.wz_cmd), 0.4, places=6)
        self.assertFalse(bool(out.saturated))
        # wmax is configurable, but the obs limit stays at the board value
        out = pid(0.2, kp=2.0, ki=0.0, kd=0.0, k_ff=0.0, wmax=0.3)
        self.assertAlmostEqual(float(out.wz_cmd), 0.3, places=6)
        self.assertAlmostEqual(float(to_obs_wz(out.wz_cmd)), 0.3, places=6)
        self.assertAlmostEqual(float(to_obs_wz(torch.tensor(0.9))), 0.6, places=6)
        self.assertAlmostEqual(float(to_obs_wz(torch.tensor(-0.9))), -0.6, places=6)

    def test_feedforward_clip(self):
        # 25 deg @ 0.5 Hz sine peak rate ~1.37 rad/s; FF is clamped to wmax.
        out = pid(0.0, ref=1.37, kp=2.0, ki=0.0, kd=0.0, k_ff=1.0)
        self.assertAlmostEqual(float(out.ff), 0.6, places=6)
        self.assertAlmostEqual(float(out.wz_cmd), 0.6, places=6)
        self.assertLessEqual(abs(float(out.wz_cmd)), 0.6 + 1e-6)
        self.assertLessEqual(abs(float(out.wz_unsat)), 0.6 + 1e-6)
        out = pid(0.0, ref=-1.37, kp=2.0, ki=0.0, kd=0.0, k_ff=1.0)
        self.assertAlmostEqual(float(out.wz_cmd), -0.6, places=6)
        # conservative k_ff scales the feed-forward
        out = pid(0.0, ref=0.4, kp=2.0, ki=0.0, kd=0.0, k_ff=0.7)
        self.assertAlmostEqual(float(out.ff), 0.28, places=6)
        self.assertAlmostEqual(float(out.wz_cmd), 0.28, places=6)
        # explicit ff_clip
        out = pid(0.0, ref=1.37, kp=2.0, ki=0.0, kd=0.0, k_ff=1.0, ff_clip=0.25)
        self.assertAlmostEqual(float(out.ff), 0.25, places=6)
        self.assertAlmostEqual(float(out.wz_cmd), 0.25, places=6)

    def test_wrap_and_e_clip(self):
        # error is wrapped to (-pi, pi]
        out = pid(2.0 * math.pi + 0.05, kp=2.0, ki=0.0, kd=0.0, k_ff=0.0)
        self.assertAlmostEqual(float(out.wz_cmd), 0.10, places=5)
        self.assertAlmostEqual(float(out.e), 0.05, places=5)
        self.assertFalse(bool(out.e_clipped))
        out = pid(-2.0 * math.pi - 0.05, kp=2.0, ki=0.0, kd=0.0, k_ff=0.0)
        self.assertAlmostEqual(float(out.wz_cmd), -0.10, places=5)
        # e_clip is numeric protection only; it is applied before the P term
        out = pid(0.5, kp=1.0, ki=0.0, kd=0.0, k_ff=0.0, e_clip=0.3)
        self.assertAlmostEqual(float(out.e), 0.3, places=6)
        self.assertAlmostEqual(float(out.wz_cmd), 0.3, places=6)
        self.assertTrue(bool(out.e_clipped))
        out = pid(0.9, kp=1.0, ki=0.0, kd=0.0, k_ff=0.0)
        self.assertAlmostEqual(float(out.e), 0.6, places=6)
        self.assertTrue(bool(out.e_clipped))


class TestIntegratorAndAntiWindup(unittest.TestCase):
    def test_ki_zero_bypasses_integrator(self):
        state = YawPidState.zeros(1)
        for _ in range(100):
            out = pid(0.1, 0.0, 0.0, state, kp=2.0, ki=0.0, kd=0.0, k_ff=0.0)
            state = out.state
        self.assertEqual(float(state.integral), 0.0)
        self.assertAlmostEqual(float(out.wz_cmd), 0.2, places=6)
        # with ki > 0 the same sequence integrates up to i_max
        state = YawPidState.zeros(1)
        for _ in range(100):
            out = pid(0.1, 0.0, 0.0, state, kp=2.0, ki=0.3, kd=0.0, k_ff=0.0)
            state = out.state
        self.assertAlmostEqual(float(state.integral), 0.15, places=6)
        self.assertAlmostEqual(float(out.wz_cmd), 0.2 + 0.3 * 0.15, places=5)
        self.assertFalse(bool(out.saturated))

    def test_antiwindup_conditional_holds_integral(self):
        # (A) starting from zero: immediately saturated, the integrator is frozen at 0
        state = YawPidState.zeros(1)
        for _ in range(100):
            out = pid(0.5, 0.0, 0.0, state, kp=2.0, ki=0.3, kd=0.03, k_ff=0.0)
            state = out.state
            self.assertAlmostEqual(float(out.wz_cmd), 0.6, places=6)
            self.assertAlmostEqual(float(out.integral), 0.0, places=7)
            self.assertTrue(bool(out.saturated))
            self.assertTrue(bool(out.frozen))
        # (B) pre-charged to i_max: freeze holds it, output stays saturated
        state = YawPidState.zeros(1)
        for _ in range(100):
            state = pid(0.1, 0.0, 0.0, state, kp=2.0, ki=0.3, kd=0.03, k_ff=0.0).state
        self.assertAlmostEqual(float(state.integral), 0.15, places=6)
        for _ in range(100):
            out = pid(0.5, 0.0, 0.0, state, kp=2.0, ki=0.3, kd=0.03, k_ff=0.0)
            state = out.state
            self.assertAlmostEqual(float(out.wz_cmd), 0.6, places=6)
            self.assertAlmostEqual(float(out.integral), 0.15, places=6)
            self.assertTrue(bool(out.saturated))
            self.assertTrue(bool(out.frozen))
        self.assertLessEqual(abs(float(state.integral)), 0.15 + 1e-7)

    def test_reverse_error_unwinds(self):
        # pre-charge the integrator to i_max
        state = YawPidState.zeros(1)
        for _ in range(100):
            state = pid(0.1, 0.0, 0.0, state, kp=2.0, ki=0.3, kd=0.03, k_ff=0.0).state
        self.assertAlmostEqual(float(state.integral), 0.15, places=6)
        # reverse error: the output must leave +wmax on the first step
        out = pid(-0.1, 0.0, 0.0, state, kp=2.0, ki=0.3, kd=0.03, k_ff=0.0)
        self.assertLess(float(out.wz_cmd), 0.6)
        self.assertAlmostEqual(float(out.wz_cmd), -0.2 + 0.3 * (0.15 - 0.002), places=5)
        self.assertLess(float(out.integral), 0.15)
        self.assertFalse(bool(out.saturated))
        # holding the reverse error unwinds I linearly and keeps it bounded
        state = out.state
        prev_i = float(out.integral)
        for _ in range(100):
            out = pid(-0.1, 0.0, 0.0, state, kp=2.0, ki=0.3, kd=0.03, k_ff=0.0)
            state = out.state
            self.assertLessEqual(float(out.integral), prev_i + 1e-7)
            prev_i = float(out.integral)
            self.assertLessEqual(abs(float(out.integral)), 0.15 + 1e-7)
            self.assertLessEqual(abs(float(out.wz_cmd)), 0.6 + 1e-6)
        self.assertAlmostEqual(float(state.integral), 0.15 - 0.1 * 0.02 * 101, places=5)

    def test_antiwindup_backcalc_bounded_and_exits_saturation(self):
        state = YawPidState.zeros(1)
        for _ in range(100):
            out = pid(0.5, 0.0, 0.0, state, kp=2.0, ki=0.3, kd=0.03, k_ff=0.0,
                      anti_windup="backcalc", t_track=0.1)
            state = out.state
            self.assertAlmostEqual(float(out.wz_cmd), 0.6, places=6)
            self.assertLessEqual(abs(float(out.integral)), 0.15 + 1e-7)
            self.assertTrue(bool(torch.isfinite(out.integral).all()))
            self.assertTrue(bool(out.saturated))
            self.assertFalse(bool(out.frozen))
        # tracking back-calculation drives I negative while P alone exceeds wmax;
        # i_max keeps it bounded (documented trade-off vs conditional mode).
        self.assertAlmostEqual(float(state.integral), -0.15, places=6)
        out = pid(-0.1, 0.0, 0.0, state, kp=2.0, ki=0.3, kd=0.03, k_ff=0.0,
                  anti_windup="backcalc", t_track=0.1)
        self.assertLess(float(out.wz_cmd), 0.6)
        self.assertTrue(bool(torch.isfinite(out.wz_cmd).all()))

    def test_reset_clears_integral(self):
        state = YawPidState.zeros(1)
        for _ in range(50):
            out = pid(0.1, 0.0, 0.0, state, kp=2.0, ki=0.3, kd=0.03, k_ff=0.0)
            state = out.state
        self.assertAlmostEqual(float(state.integral), 0.1, places=6)
        self.assertAlmostEqual(float(out.wz_cmd), 0.2 + 0.3 * 0.1, places=5)
        # reset: integral cleared, e=0 -> output 0, no residual from before
        out = pid(0.0, 0.0, 0.0, state, reset=True, kp=2.0, ki=0.3, kd=0.03, k_ff=0.0)
        self.assertEqual(float(out.integral), 0.0)
        self.assertEqual(float(out.wz_cmd), 0.0)
        self.assertTrue(bool(out.reset))
        self.assertFalse(bool(out.saturated))
        # the old state object was not mutated
        self.assertAlmostEqual(float(state.integral), 0.1, places=6)
        # reset step with a small error starts from a clean integral
        state = YawPidState.zeros(1)
        for _ in range(50):
            state = pid(0.1, 0.0, 0.0, state, kp=2.0, ki=0.3, kd=0.03, k_ff=0.0).state
        out_r = pid(0.1, 0.0, 0.0, state, reset=True, kp=2.0, ki=0.3, kd=0.03, k_ff=0.0)
        fresh = pid(0.1, 0.0, 0.0, None, kp=2.0, ki=0.3, kd=0.03, k_ff=0.0)
        self.assertAlmostEqual(float(out_r.integral), 0.002, places=6)
        self.assertAlmostEqual(float(out_r.wz_cmd), float(fresh.wz_cmd), places=6)
        # a non-reset step afterwards stays clear of the old state
        out2 = pid(0.0, 0.0, 0.0, out_r.state, kp=2.0, ki=0.3, kd=0.03, k_ff=0.0)
        # only the tiny post-reset integral remains (0.002 rad*s), not the old 0.1
        self.assertAlmostEqual(float(out2.wz_cmd), 0.3 * 0.002, places=6)
        self.assertLess(abs(float(out2.wz_cmd)), 0.01)

    def test_local_reset_isolated(self):
        state = YawPidState.zeros(2)
        for _ in range(50):
            out = pid([0.1, 0.1], [0.0, 0.0], [0.0, 0.0], state, kp=2.0, ki=0.3, kd=0.03, k_ff=0.0)
            state = out.state
        self.assertAlmostEqual(float(state.integral[0]), 0.1, places=6)
        self.assertAlmostEqual(float(state.integral[1]), 0.1, places=6)
        before = state.integral.clone()
        out = pid([0.1, 0.1], [0.0, 0.0], [0.0, 0.0], state, reset=[True, False],
                  kp=2.0, ki=0.3, kd=0.03, k_ff=0.0)
        # env0 reset -> I = clamp(e*dt) = 0.002; env1 untouched by the reset
        self.assertAlmostEqual(float(out.integral[0]), 0.002, places=6)
        self.assertAlmostEqual(float(out.integral[1]), 0.1 + 0.002, places=6)
        self.assertEqual(out.reset.tolist(), [True, False])
        # env1 matches a reference run that never reset
        ref = pid(0.1, 0.0, 0.0, YawPidState(integral=before[1:2].clone()),
                  kp=2.0, ki=0.3, kd=0.03, k_ff=0.0)
        self.assertAlmostEqual(float(out.wz_cmd[1]), float(ref.wz_cmd[0]), places=6)
        self.assertAlmostEqual(float(out.integral[1]), float(ref.integral[0]), places=6)
        self.assertAlmostEqual(float(before[1]), 0.1, places=6)  # old state intact


class TestDerivativeAndRobustness(unittest.TestCase):
    def test_step_no_derivative_kick(self):
        # kd acts on measured yaw_rate only; a target step (e: 0 -> 0.436 rad)
        # must not generate a derivative kick, only the saturated P response.
        state = YawPidState.zeros(1)
        out0 = pid(0.0, 0.0, 0.0, state, kp=2.0, ki=0.0, kd=0.5, k_ff=1.0)
        self.assertAlmostEqual(float(out0.wz_cmd), 0.0, places=7)
        out = pid(0.436, 0.0, 0.0, out0.state, kp=2.0, ki=0.0, kd=0.5, k_ff=1.0)
        self.assertAlmostEqual(float(out.wz_unsat), 2.0 * 0.436, places=5)
        self.assertAlmostEqual(float(out.wz_cmd), 0.6, places=6)
        self.assertTrue(bool(out.saturated))
        self.assertTrue(bool(torch.isfinite(out.wz_cmd).all()))
        # holding the same step with zero measured rate keeps the same command
        for _ in range(10):
            out = pid(0.436, 0.0, 0.0, out.state, kp=2.0, ki=0.0, kd=0.5, k_ff=1.0)
            self.assertAlmostEqual(float(out.wz_unsat), 0.872, places=5)
            self.assertAlmostEqual(float(out.wz_cmd), 0.6, places=6)
        # measured yaw_rate still provides damping (sign: oppose the motion)
        out = pid(0.0, 0.5, 0.0, YawPidState.zeros(1), kp=2.0, ki=0.0, kd=0.5, k_ff=0.0)
        self.assertAlmostEqual(float(out.wz_cmd), -0.25, places=6)

    def test_nan_safe(self):
        state = YawPidState(integral=torch.full((6,), 0.1))
        e = torch.tensor([float("nan"), float("inf"), float("-inf"), 0.05, 0.05, 0.05])
        ref = torch.tensor([0.0, 0.0, 0.0, float("nan"), 0.0, 0.0])
        yr = torch.tensor([0.0, 0.0, 0.0, 0.0, float("inf"), 0.0])
        out = yaw_pid_step(e, yr, ref, state, kp=2.0, ki=0.3, kd=0.03, k_ff=0.0)
        expected_bad = torch.tensor([True, True, True, True, True, False])
        self.assertEqual(out.nonfinite.tolist(), expected_bad.tolist())
        self.assertEqual(out.reset.tolist(), [True, True, True, True, True, False])
        self.assertTrue(bool(torch.isfinite(out.wz_cmd).all()))
        self.assertTrue(bool(torch.isfinite(out.wz_unsat).all()))
        self.assertTrue(bool(torch.isfinite(out.integral).all()))
        self.assertTrue(bool((out.wz_cmd[:5] == 0).all()))
        self.assertTrue(bool((out.wz_unsat[:5] == 0).all()))
        self.assertTrue(bool((out.integral[:5] == 0).all()))
        self.assertTrue(bool((out.reset[:5]).all()))
        self.assertFalse(bool(out.nonfinite[5]))
        # the healthy env is unaffected by the bad ones in the batch
        self.assertAlmostEqual(float(out.wz_cmd[5]), 0.1 + 0.3 * (0.1 + 0.001), places=5)
        self.assertAlmostEqual(float(out.integral[5]), 0.101, places=6)
        # temperature check: non-finite state is also cleared
        bad_state = YawPidState(integral=torch.tensor([float("nan")]))
        out = pid(0.05, 0.0, 0.0, bad_state, kp=2.0, ki=0.0, kd=0.0, k_ff=0.0)
        self.assertEqual(float(out.wz_cmd), 0.0)
        self.assertEqual(float(out.integral), 0.0)
        self.assertTrue(bool(out.nonfinite))

    def test_extreme_finite_inputs_stay_finite(self):
        # kd * yaw_rate overflows to -inf; the step must still be finite/zeroed.
        e = torch.tensor([0.5, 0.5])
        yr = torch.tensor([1e38, 1e38])
        ref = torch.zeros(2)
        state = YawPidState(integral=torch.tensor([0.1, 0.1]))
        out = yaw_pid_step(e, yr, ref, state, kp=2.0, ki=0.3, kd=1e30, k_ff=0.0)
        self.assertTrue(bool(torch.isfinite(out.wz_cmd).all()))
        self.assertTrue(bool(torch.isfinite(out.wz_unsat).all()))
        self.assertTrue(bool(torch.isfinite(out.integral).all()))
        self.assertTrue(bool(out.nonfinite.all()))
        self.assertTrue(bool((out.wz_cmd == 0).all()))
        self.assertTrue(bool((out.integral == 0).all()))

    def test_params_validated(self):
        bad = [
            dict(dt=0.0), dict(dt=-0.02), dict(dt=float("nan")),
            dict(wmax=0.0), dict(wmax=-0.6), dict(wmax=float("inf")),
            dict(kp=-1.0), dict(kp=float("nan")), dict(ki=-0.1), dict(kd=-0.1), dict(k_ff=-0.1),
            dict(e_clip=0.0), dict(i_max=-0.1), dict(ff_clip=-0.1), dict(ff_clip=float("nan")),
            dict(t_track=0.0), dict(anti_windup="bogus"), dict(kp="2.0"), dict(kp=True),
        ]
        for kw in bad:
            with self.assertRaises(ValueError, msg=f"expected ValueError for {kw}"):
                YawPidParams(**kw)
        # valid edge values: disabled terms are allowed
        p = YawPidParams(kp=0.0, ki=0.0, kd=0.0, k_ff=0.0, i_max=0.0, ff_clip=0.0)
        self.assertEqual(p.kp, 0.0)
        with self.assertRaises(ValueError):
            pid(0.1, dt=0.0)
        with self.assertRaises(ValueError):
            pid(0.1, wmax=-1.0)
        with self.assertRaises(ValueError):
            pid(0.1, anti_windup="bogus")

    def test_params_object_and_overrides(self):
        base = YawPidParams(kp=2.0, ki=0.0, kd=0.0, k_ff=0.0)
        a = pid(0.05, params=base)
        b = pid(0.05, kp=2.0, ki=0.0, kd=0.0, k_ff=0.0)
        self.assertAlmostEqual(float(a.wz_cmd), float(b.wz_cmd), places=7)
        self.assertIs(a.params, base)
        # per-call override wins over the base params object
        c = pid(0.05, params=base, kp=4.0)
        self.assertAlmostEqual(float(c.wz_cmd), 0.2, places=6)
        self.assertEqual(c.params.kp, 4.0)
        d = pid(0.05, params=base, kd=0.5, yaw_rate=0.5)
        self.assertAlmostEqual(float(d.wz_cmd), 0.1 - 0.25, places=6)

    def test_random_bounds_and_finiteness(self):
        g = torch.Generator().manual_seed(1234)
        n = 16
        for trial in range(24):
            e = (torch.rand(n, generator=g) * 2.0 - 1.0) * math.pi
            yr = (torch.rand(n, generator=g) * 2.0 - 1.0) * 2.0
            ref = (torch.rand(n, generator=g) * 2.0 - 1.0) * 2.0
            reset = torch.rand(n, generator=g) < 0.1
            ki = 0.0 if trial % 2 == 0 else 0.3
            state = YawPidState(integral=(torch.rand(n, generator=g) - 0.5) * 0.3)
            out = yaw_pid_step(
                e, yr, ref, state, reset=reset,
                params=YawPidParams(kp=2.0, ki=ki, kd=0.03, k_ff=1.0,
                                    anti_windup="backcalc" if trial % 3 == 0 else "conditional"),
            )
            self.assertTrue(bool(torch.isfinite(out.wz_cmd).all()))
            self.assertTrue(bool(torch.isfinite(out.wz_unsat).all()))
            self.assertTrue(bool(torch.isfinite(out.integral).all()))
            self.assertTrue(bool((out.wz_cmd.abs() <= 0.6 + 1e-6).all()))
            self.assertTrue(bool((out.integral.abs() <= 0.15 + 1e-6).all()))
            self.assertTrue(bool((out.ff.abs() <= 0.6 + 1e-6).all()))
            self.assertEqual(out.wz_cmd.dtype, torch.float32)
            self.assertEqual(out.wz_cmd.shape, (n,))

    def test_module_imports_without_simulator(self):
        code = (
            "import sys, roller_control;"
            "assert 'mjlab' not in sys.modules, 'mjlab imported';"
            "assert 'mujoco' not in sys.modules, 'mujoco imported';"
            "print('pure import ok')"
        )
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = ""
        proc = subprocess.run(
            [sys.executable, "-c", code], cwd=str(HERE), env=env,
            capture_output=True, text=True, timeout=180,
        )
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("pure import ok", proc.stdout)


class TestToyClosedLoop(unittest.TestCase):
    """Sanity check on a toy first-order yaw-rate plant (not roller dynamics)."""

    def test_step_response_default_p_ff(self):
        for target in (math.radians(15.0), math.radians(25.0)):
            rows = _run_closed_loop(target, seconds=6.0, kp=2.0, ki=0.0, kd=0.03, k_ff=1.0)
            self.assertTrue(all(math.isfinite(v) for row in rows for v in row))
            self.assertTrue(all(abs(r[3]) <= 0.6 + 1e-6 for r in rows))
            self.assertTrue(all(abs(r[2]) <= 0.6 + 1e-6 for r in rows))
            e_final, yaw_final, yr_final, wz_final = rows[-1]
            self.assertLess(abs(e_final), 0.01, f"target={target}: final error {e_final}")
            self.assertLess(abs(yr_final), 0.01)
            self.assertLess(abs(wz_final), 0.02)
            # 25 deg starts saturated, 15 deg does not; both must not overshoot badly
            peak = max(r[1] for r in rows)
            self.assertLess(peak, target + 0.01, f"target={target}: peak yaw {peak}")

    def test_step_response_with_integral_and_antiwindup(self):
        target = math.radians(25.0)
        # ki=0.3 is only a candidate (D3 keeps ki=0 first); this toy plant shows
        # bounded overshoot and no windup, with a slow integral unwind (~0.9 deg
        # overshoot; |e| is still ~0.01 rad at 6 s), which is why the first-version
        # default stays P+FF.
        rows = _run_closed_loop(target, seconds=14.0, kp=2.0, ki=0.3, kd=0.03, k_ff=1.0)
        self.assertTrue(all(math.isfinite(v) for row in rows for v in row))
        self.assertTrue(all(abs(r[3]) <= 0.6 + 1e-6 for r in rows))
        self.assertTrue(all(abs(r[2]) <= 0.6 + 1e-6 for r in rows))
        e_final, yaw_final, yr_final, wz_final = rows[-1]
        self.assertLess(abs(e_final), 0.01)
        self.assertLess(abs(yaw_final - target), 0.01)
        self.assertLess(abs(yr_final), 0.01)
        self.assertLess(abs(wz_final), 0.02)
        peak = max(r[1] for r in rows)
        self.assertLess(peak, target + 0.02, f"peak yaw {peak} vs target {target}")


class TestProfileGuard(unittest.TestCase):
    def test_guard_constants_match_course(self):
        import roller_course as rc

        self.assertEqual(rctl.PROFILES, rc.PROFILES)
        self.assertEqual(rctl.RAMP_RISE_S, rc.RAMP_RISE_S)
        self.assertEqual(rctl.DT_DEFAULT, rc.DT)
        self.assertEqual(WMAX_DEFAULT, 0.6)
        self.assertEqual(rctl.WMAX_DEFAULT, rctl.OBS_WZ_LIMIT)

    def test_guard_peak_rate_matches_course_profile(self):
        import roller_course as rc

        tau = torch.linspace(0.0, 6.0, 24001)
        cases = []
        for profile in rc.PROFILES:
            for deg in (3.0, 10.0, 15.0, 25.0):
                if profile in ("sine", "s_curve"):
                    for hz in (0.15, 0.3, 0.5):
                        cases.append((profile, deg, hz))
                else:
                    cases.append((profile, deg, 0.3))
        for profile, deg, hz in cases:
            plan = rc.forced_plan(1, "cpu", mode="heading", profile=profile,
                                  amp_deg=deg, sign=1.0, hz=hz)
            _, rate, jump = rc._profile(plan, tau, dt=rc.DT)
            sampled = float(rate.abs().max())
            peak, has_jump, _ = profile_peak_rate(profile, deg, hz)
            msg = f"{profile} {deg}deg @ {hz}Hz"
            self.assertAlmostEqual(peak, sampled, delta=2e-4, msg=msg)
            self.assertEqual(has_jump, bool(jump.any()), msg=msg)

    def test_guard_rejects_25deg_05hz_sine(self):
        r = guard_profile_cell("sine", 25.0, 0.5, wmax=0.6)
        expected = math.radians(25.0) * 2.0 * math.pi * 0.5
        self.assertFalse(r.accepted)
        self.assertAlmostEqual(r.peak_rate, expected, places=9)
        self.assertGreater(r.peak_rate, 0.6)
        self.assertAlmostEqual(r.ratio, expected / 0.6, places=9)
        self.assertGreater(r.ratio, 2.2)
        self.assertEqual(r.cell, "sine_25deg_0.5hz")
        self.assertEqual(r.profile, "sine")
        self.assertFalse(r.has_jump)
        self.assertIn("rejected", r.reason)
        self.assertIn("not verified", r.reason)
        self.assertIn("profile/gate unchanged", r.reason)

    def test_guard_accept_reject_table(self):
        # (profile, amp_deg, hz, accepted, peak_rate, has_jump)
        cases = [
            ("sine", 25.0, 0.5, False, 1.370778, False),
            ("sine", 25.0, 0.3, False, 0.822467, False),
            ("sine", 15.0, 0.5, False, 0.822467, False),
            ("sine", 10.0, 0.5, True, 0.548311, False),
            ("sine", 25.0, 0.15, True, 0.411234, False),
            ("sine", 15.0, 0.15, True, 0.246740, False),
            ("s_curve", 25.0, 0.5, False, 0.872665, True),
            ("s_curve", 25.0, 0.3, True, 0.523599, True),
            ("s_curve", 15.0, 0.5, True, 0.523599, True),
            ("s_curve", 10.0, 0.5, True, 0.349066, True),
            ("ramp", 25.0, 0.0, True, 0.436332, True),
            ("ramp", 15.0, 0.0, True, 0.261799, True),
            ("step", 25.0, 0.0, True, 0.0, True),
            ("reverse", 15.0, 0.0, True, 0.0, True),
        ]
        for profile, deg, hz, accepted, peak, has_jump in cases:
            r = guard_profile_cell(profile, deg, hz)
            msg = f"{profile} {deg}deg @ {hz}Hz"
            self.assertEqual(r.accepted, accepted, msg=msg)
            self.assertAlmostEqual(r.peak_rate, peak, places=5, msg=msg)
            self.assertEqual(r.has_jump, has_jump, msg=msg)
            self.assertEqual(r.wmax, 0.6)
        # a cell exactly at the limit is accepted; tolerance is tiny (numerical)
        r = guard_profile_cell("sine", 10.0, 0.5, wmax=0.5483113556)
        self.assertTrue(r.accepted)
        # tighter wmax rejects an otherwise accepted cell
        r = guard_profile_cell("sine", 10.0, 0.5, wmax=0.5)
        self.assertFalse(r.accepted)
        self.assertAlmostEqual(r.peak_rate, 0.548311, places=5)

    def test_guard_course_matrix(self):
        path = HERE / "course.json"
        before = path.read_bytes()
        report = guard_course()
        after = path.read_bytes()
        self.assertEqual(before, after, "guard must not modify course.json")
        self.assertEqual(report.wmax, 0.6)
        self.assertEqual(len(report.cells), 45)  # 2 waves*5 amps*3 hz + 3 profiles*5 amps
        self.assertEqual(len(report.rejected), 4)
        self.assertEqual(len(report.accepted), 41)
        rejected = {(c.profile, c.amplitude_deg, c.hz) for c in report.rejected}
        expected = {
            ("sine", 15.0, 0.5),
            ("sine", 25.0, 0.3),
            ("sine", 25.0, 0.5),
            ("s_curve", 25.0, 0.5),
        }
        self.assertEqual(rejected, expected)
        self.assertIn("sine_25deg_0.5hz", report.rejected_cells)
        for c in report.cells:
            self.assertEqual(c.accepted, c.peak_rate <= 0.6 + c.tolerance)
            if c.accepted:
                self.assertLessEqual(c.peak_rate, 0.6 + 1e-9)
            else:
                self.assertGreater(c.peak_rate, 0.6)
        d = report.to_dict()
        self.assertEqual(d["n_cells"], 45)
        self.assertEqual(d["n_rejected"], 4)
        self.assertEqual(d["rejected_cells"], list(report.rejected_cells))
        json.dumps(d)  # must be JSON-serializable for the acceptance record
        # wider wmax changes only the rate outcome, not the course data
        rep = guard_course(wmax=1.0)
        self.assertEqual(
            {(c.profile, c.amplitude_deg, c.hz) for c in rep.rejected},
            {("sine", 25.0, 0.5)},
        )
        # custom course data is read without touching course.json
        custom = {"profiles": ["sine", "step"], "step_deg_abs": [10, 25], "wave_hz": [0.5]}
        rep = guard_course(course_data=custom)
        self.assertEqual(len(rep.cells), 4)
        self.assertEqual(
            {(c.profile, c.amplitude_deg, c.hz) for c in rep.rejected},
            {("sine", 25.0, 0.5)},
        )
        self.assertEqual(after, path.read_bytes())

    def test_guard_evaluator_heading_cells(self):
        report = guard_evaluator_heading_cells()
        names = {c.cell for c in report.cells}
        expected = {f"step_{side}_{deg}" for side in ("L", "R") for deg in (3, 5, 10, 15, 25)}
        expected |= {"reverse_15", "ramp_15", "sine_15", "s_curve_15"}
        self.assertEqual(names, expected)
        self.assertEqual(len(report.cells), 14)
        # current angle gate's sine cell (15 deg @ 0.5 Hz) exceeds the board limit
        self.assertEqual(report.rejected_cells, ("sine_15",))
        sine_cell = next(c for c in report.cells if c.cell == "sine_15")
        self.assertFalse(sine_cell.accepted)
        self.assertAlmostEqual(sine_cell.peak_rate, math.radians(15.0) * 2.0 * math.pi * 0.5, places=9)
        self.assertGreater(sine_cell.peak_rate, 0.6)
        for name in ("reverse_15", "ramp_15", "s_curve_15"):
            c = next(c for c in report.cells if c.cell == name)
            self.assertTrue(c.accepted, name)
            self.assertTrue(c.has_jump, name)
        for c in report.cells:
            if c.profile == "step":
                self.assertTrue(c.accepted)
                self.assertTrue(c.has_jump)
                self.assertEqual(c.peak_rate, 0.0)

    def test_guard_invalid_inputs(self):
        with self.assertRaises(ValueError):
            guard_profile_cell("bogus", 10.0, 0.5)
        with self.assertRaises(ValueError):
            guard_profile_cell("sine", -1.0, 0.5)
        with self.assertRaises(ValueError):
            guard_profile_cell("sine", 10.0, -0.5)
        with self.assertRaises(ValueError):
            guard_profile_cell("sine", float("nan"), 0.5)
        with self.assertRaises(ValueError):
            guard_profile_cell("sine", 10.0, 0.5, wmax=0.0)
        with self.assertRaises(ValueError):
            guard_profile_cell("sine", 10.0, 0.5, tolerance=-1e-9)
        with self.assertRaises(ValueError):
            guard_course(course_data={"profiles": ["sine"]})
        with self.assertRaises(ValueError):
            guard_course(course_data={"profiles": ["bogus"], "step_deg_abs": [10], "wave_hz": [0.5]})

    def test_guard_report_save_json(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "guard.json"
            out = guard_course().save_json(target)
            self.assertTrue(out.exists())
            data = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(data["label"], "course_matrix")
            self.assertEqual(data["n_cells"], 45)
            self.assertIn("sine_25deg_0.5hz", data["rejected_cells"])
            # every rejected cell is recorded with a reason and peak > wmax
            for cell in data["cells"]:
                if not cell["accepted"]:
                    self.assertGreater(cell["peak_rate_rad_s"], cell["wmax_rad_s"])
                    self.assertIn("rejected", cell["reason"])
                    self.assertTrue(cell["reason"])


class TestTrackPathUnchanged(unittest.TestCase):
    """R2-ARCH-02 does not touch the path layer; reuse of roller_course is unchanged."""

    def test_track_target_unchanged(self):
        import roller_course as rc

        plan = rc.forced_plan(1, "cpu", mode="track", radius=0.0, level=0.5)
        st = rc.State(
            t=torch.tensor([3.0]),  # after the 2 s straight glide
            v0=torch.tensor([0.0]),
            x=torch.tensor([0.0]),
            y=torch.tensor([0.05]),
            yaw=torch.tensor([0.0]),
        )
        out = rc.evaluate(plan, st)
        offset, tangent = rc.path_geometry(st.x, st.y, plan.radius)
        self.assertAlmostEqual(float(offset[0]), 0.05, places=6)
        self.assertAlmostEqual(float(tangent[0]), 0.0, places=6)
        expected_target = -math.atan2(0.05, rc.TRACK_PREVIEW_M)
        self.assertAlmostEqual(float(out["target"][0]), expected_target, places=6)
        self.assertLess(float(out["target"][0]), 0.0)  # offset +0.05 -> steer back (right)
        self.assertAlmostEqual(float(out["error"][0]), expected_target, places=6)
        self.assertAlmostEqual(float(out["yaw_ref_rate"][0]), 0.0, places=9)
        self.assertFalse(bool(out["discontinuity"][0]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
