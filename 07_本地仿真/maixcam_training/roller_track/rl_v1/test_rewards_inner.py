"""CPU-only unit tests for the cascade inner-loop reward ``rewards_inner.py``.

Run in WSL Ubuntu-22.04 from ``rl_v1/``::

    CUDA_VISIBLE_DEVICES="" ~/venvs/microduck_rl/bin/python -m unittest -v test_rewards_inner

Scope: pure reward module only (branch A, D4 A / D8).  These tests do NOT
integrate the inner reward into ``roller_env.py``, do NOT run simulation,
training, evaluation or GPU work, and do NOT claim that weights are tuned or
that cascade training has been validated.  The old ``rewards.py`` is imported
only in the isolation test and in the separate old-regression run; it is not
modified.
"""
from __future__ import annotations

import math
import os
import subprocess
import sys
import unittest
from dataclasses import replace
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
os.chdir(HERE)

import torch

import rewards_inner as ri
from rewards_inner import (
    REMOVED_TERMS,
    WEIGHTS,
    Batch,
    diagnostics,
    gating,
    moving_mask,
    quality,
    ratio,
    reward,
    terms,
    weighted_terms,
    yaw_gate,
)

N = 4
OLD_ONLY_TERMS = ("heading", "closing", "crossing", "damping", "center", "braking", "coast_distance")


def sample(n: int = N, **kw) -> Batch:
    """Build a deterministic inner-loop Batch; defaults are moving/aligned.

    Default: up=1, vx=speed_ref=0.25, vy=0, yaw_rate=yaw_rate_cmd=0,
    action_delta=0, brake/discontinuity/fallen=False.  Optional logging fields
    default to zeros/False.  Keyword values may be scalars, 1-D tensors, or a
    tensor for ``action_delta``.
    """
    z = torch.zeros(n)
    d = dict(
        up=z + 1.0,
        vx=z + 0.25,
        vy=z.clone(),
        speed_ref=z + 0.25,
        yaw_rate=z.clone(),
        yaw_rate_cmd=z.clone(),
        action_delta=torch.zeros(n, 14),
        brake=z.bool(),
        discontinuity=z.bool(),
        fallen=z.bool(),
        error=z.clone(),
        prev_error=z.clone(),
        yaw_ref_rate=z.clone(),
        offset=z.clone(),
        track=z.bool(),
    )
    for key, value in kw.items():
        if key not in d:
            raise KeyError(f"unknown sample field {key!r}")
        if isinstance(value, torch.Tensor):
            d[key] = value
        elif key in ("brake", "discontinuity", "fallen", "track"):
            d[key] = torch.full((n,), bool(value), dtype=torch.bool)
        elif key == "action_delta":
            raise TypeError("action_delta must be a tensor")
        else:
            d[key] = torch.full((n,), float(value))
    return Batch(**d)


def raw(b: Batch, **kw) -> float:
    """First-env scalar reward (all tests use identical envs unless stated)."""
    return float(reward(b, **kw)[0])


class TestStructureAndValidation(unittest.TestCase):
    def test_weights_match_plan(self):
        expected = {
            "upright": 2.0, "lateral": -0.6, "reverse": -1.0, "speed": 1.5,
            "progress": 3.0, "yaw_rate": 2.0, "stand": 2.0, "fall": -20.0,
            "effort_delta": -0.18,
        }
        self.assertEqual(WEIGHTS, expected)
        self.assertEqual(set(terms(sample())), set(expected))
        self.assertEqual(set(weighted_terms(sample())), set(expected))
        self.assertEqual(set(REMOVED_TERMS), set(OLD_ONLY_TERMS))

    def test_old_terms_absent_from_weights_and_terms(self):
        t = terms(sample())
        for name in OLD_ONLY_TERMS:
            self.assertNotIn(name, WEIGHTS, name)
            self.assertNotIn(name, t, name)
        # the old heading-error fields are not reward inputs
        self.assertNotIn("error", t)
        self.assertNotIn("prev_error", t)
        self.assertNotIn("offset", t)
        self.assertNotIn("target", t)

    def test_batch_required_and_optional_fields(self):
        b = Batch(
            up=torch.ones(3),
            vx=torch.zeros(3),
            vy=torch.zeros(3),
            speed_ref=torch.zeros(3),
            yaw_rate=torch.zeros(3),
            yaw_rate_cmd=torch.zeros(3),
            action_delta=torch.zeros(3, 14),
            brake=torch.zeros(3, dtype=torch.bool),
            discontinuity=torch.zeros(3, dtype=torch.bool),
            fallen=torch.zeros(3, dtype=torch.bool),
        )
        for name in ("error", "prev_error", "yaw_ref_rate", "offset", "track"):
            self.assertIsNone(getattr(b, name), name)
        self.assertTrue(torch.equal(b.wz_cmd, b.yaw_rate_cmd))
        t = terms(b)
        for k, v in t.items():
            self.assertEqual(tuple(v.shape), (3,), k)
            self.assertTrue(bool(torch.isfinite(v).all()), k)
        r = reward(b)
        self.assertEqual(tuple(r.shape), (3,))
        # standstill: upright 2 + stand 2 = 4 raw/step
        self.assertTrue(bool((r == 4.0).all()))

    def test_terms_shapes_and_finiteness(self):
        b = sample()
        t = terms(b)
        for k, v in t.items():
            self.assertEqual(tuple(v.shape), (N,), k)
            self.assertTrue(bool(torch.isfinite(v).all()), k)
            self.assertEqual(v.dtype, torch.float32, k)
        r = reward(b)
        self.assertEqual(tuple(r.shape), (N,))
        self.assertTrue(bool(torch.isfinite(r).all()))
        self.assertEqual(r.dtype, torch.float32)
        wt = weighted_terms(b)
        self.assertAlmostEqual(float(sum(wt.values())[0]), float(r[0]), places=6)

    def test_diagnostics_fields(self):
        b = sample(vx=0.125, speed_ref=0.25)
        d = diagnostics(b)
        self.assertEqual(
            set(d),
            {"moving", "idle", "ratio", "gating", "planar", "yaw_gate", "upright", "cost_delta"},
        )
        self.assertTrue(bool(d["moving"].all()))
        self.assertFalse(bool(d["idle"].any()))
        self.assertAlmostEqual(float(d["ratio"][0]), 0.5, places=6)
        self.assertAlmostEqual(float(d["gating"][0]), 0.5, places=6)
        self.assertAlmostEqual(float(d["planar"][0]), 0.125, places=6)
        self.assertAlmostEqual(float(d["yaw_gate"][0]), 0.5, places=6)
        self.assertAlmostEqual(float(d["upright"][0]), 1.0, places=6)
        self.assertAlmostEqual(float(d["cost_delta"][0]), 0.0, places=6)

    def test_quality(self):
        self.assertAlmostEqual(float(quality(torch.tensor(0.0), 0.15)), 1.0, places=7)
        self.assertAlmostEqual(float(quality(torch.tensor(0.15), 0.15)), 0.5, places=7)
        self.assertAlmostEqual(float(quality(torch.tensor(0.30), 0.15)), 0.2, places=7)
        x = torch.tensor([0.0, 0.1, -0.1, 0.2])
        torch.testing.assert_close(quality(x, 0.1), quality(-x, 0.1))
        for bad in (0.0, -0.1, float("nan"), float("inf"), True):
            with self.assertRaises(ValueError):
                quality(torch.tensor(0.0), bad)

    def test_dt_validated(self):
        b = sample()
        for bad in (0.0, -0.02, float("nan"), float("inf"), True):
            with self.assertRaises(ValueError, msg=f"dt={bad!r}"):
                terms(b, bad)
            with self.assertRaises(ValueError, msg=f"dt={bad!r}"):
                reward(b, bad)
            with self.assertRaises(ValueError, msg=f"dt={bad!r}"):
                weighted_terms(b, bad)

    def test_batch_validated(self):
        base = sample()
        with self.assertRaises(TypeError):
            terms({"up": torch.ones(N)}, 0.02)
        with self.assertRaises(ValueError):
            terms(replace(base, vx=torch.zeros(N - 1)), 0.02)  # mismatched env count
        with self.assertRaises(ValueError):
            terms(replace(base, up=torch.ones(N, 1)), 0.02)  # 2-D
        with self.assertRaises(ValueError):
            terms(replace(base, brake=torch.zeros(N)), 0.02)  # float, must be bool
        with self.assertRaises(ValueError):
            terms(replace(base, fallen=torch.zeros(N, dtype=torch.int64)), 0.02)
        with self.assertRaises(ValueError):
            terms(replace(base, action_delta=torch.zeros(N, 13)), 0.02)  # wrong action dim
        with self.assertRaises(ValueError):
            terms(replace(base, action_delta=torch.zeros(N)), 0.02)  # not [N,14]
        with self.assertRaises(TypeError):
            terms(replace(base, vx=[0.0] * N), 0.02)  # list, not tensor
        # error message mentions the shape/field for debuggability
        with self.assertRaises(ValueError) as cm:
            terms(replace(base, action_delta=torch.zeros(N, 13)), 0.02)
        self.assertIn("action_delta", str(cm.exception))

    def test_weights_override(self):
        b = sample(vx=0.25, speed_ref=0.25, yaw_rate=0.3, yaw_rate_cmd=0.3)
        self.assertAlmostEqual(raw(b), 8.5, places=6)
        self.assertAlmostEqual(raw(b, weights={"yaw_rate": 0.0}), 6.5, places=6)
        self.assertAlmostEqual(raw(b, weights={"progress": 6.0}), 11.5, places=6)
        self.assertAlmostEqual(raw(b, weights={"yaw_rate": -2.0}), 4.5, places=6)
        self.assertAlmostEqual(raw(b, weights={}), 8.5, places=6)
        wt = weighted_terms(b, 0.02, {"progress": 0.0})
        self.assertAlmostEqual(float(sum(wt.values())[0]), raw(b, weights={"progress": 0.0}), places=6)
        with self.assertRaises(ValueError):
            reward(b, 0.02, {"bogus": 1.0})
        with self.assertRaises(ValueError):
            reward(b, 0.02, {"progress": float("nan")})
        with self.assertRaises(ValueError):
            reward(b, 0.02, {"progress": True})
        with self.assertRaises(TypeError):
            reward(b, 0.02, [("progress", 1.0)])

    def test_module_imports_pure(self):
        code = (
            "import sys, rewards_inner;"
            "assert 'mjlab' not in sys.modules, 'mjlab imported';"
            "assert 'mujoco' not in sys.modules, 'mujoco imported';"
            "assert 'rewards' not in sys.modules, 'old rewards imported';"
            "assert 'roller_course' not in sys.modules, 'roller_course imported';"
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


class TestYawRateTerm(unittest.TestCase):
    def test_yaw_track_max_when_matched(self):
        b = sample(vx=0.25, speed_ref=0.25, yaw_rate=0.3, yaw_rate_cmd=0.3)
        t = terms(b)
        self.assertAlmostEqual(float(t["yaw_rate"][0]), 1.0, places=6)
        self.assertAlmostEqual(float(yaw_gate(b)[0]), 1.0, places=6)
        self.assertAlmostEqual(float(weighted_terms(b)["yaw_rate"][0]), 2.0, places=6)
        # matching in the opposite direction is symmetric
        b2 = sample(vx=0.25, speed_ref=0.25, yaw_rate=-0.3, yaw_rate_cmd=-0.3)
        self.assertAlmostEqual(float(terms(b2)["yaw_rate"][0]), 1.0, places=6)

    def test_yaw_track_penalizes_mismatch(self):
        # residual = yaw_rate - wz_cmd in {.05, .15, .30}; quality width .15
        expected = {0.05: 0.9, 0.15: 0.5, 0.30: 0.2}
        values = []
        for res, exp in expected.items():
            b = sample(vx=0.25, speed_ref=0.25, yaw_rate_cmd=0.3, yaw_rate=0.3 + res)
            t = terms(b)
            self.assertAlmostEqual(float(t["yaw_rate"][0]), exp, places=6, msg=f"res={res}")
            self.assertAlmostEqual(
                float(weighted_terms(b)["yaw_rate"][0]), 2.0 * exp, places=6, msg=f"res={res}"
            )
            values.append(float(t["yaw_rate"][0]))
        self.assertGreater(values[0], values[1])
        self.assertGreater(values[1], values[2])
        # negative residuals are symmetric
        b_neg = sample(vx=0.25, speed_ref=0.25, yaw_rate_cmd=0.3, yaw_rate=0.3 - 0.15)
        self.assertAlmostEqual(float(terms(b_neg)["yaw_rate"][0]), 0.5, places=6)

    def test_yaw_rate_symmetry(self):
        b_pos = sample(vx=0.25, speed_ref=0.25, yaw_rate=0.1, yaw_rate_cmd=0.3)
        b_neg = sample(vx=0.25, speed_ref=0.25, yaw_rate=-0.1, yaw_rate_cmd=-0.3)
        for k in WEIGHTS:
            self.assertAlmostEqual(
                float(terms(b_pos)[k][0]), float(terms(b_neg)[k][0]), places=6, msg=k
            )

    def test_yaw_gate_no_free_stand(self):
        # (case, kwargs, expected gate, expected yaw_rate term)
        cases = [
            ("stand, wz=0, yaw_rate=0", dict(vx=0.0, speed_ref=0.0, yaw_rate=0.0, yaw_rate_cmd=0.0), 0.0, 0.0),
            ("stand, wz=0, stray yaw_rate=.5", dict(vx=0.0, speed_ref=0.0, yaw_rate=0.5, yaw_rate_cmd=0.0), 0.0, 0.0),
            ("moving, vx=0, wz=0", dict(vx=0.0, speed_ref=0.25, yaw_rate=0.0, yaw_rate_cmd=0.0), 0.0, 0.0),
            ("brake, vx=.25, wz=0", dict(vx=0.25, speed_ref=0.25, brake=True, yaw_rate=0.0, yaw_rate_cmd=0.0), 0.0, 0.0),
            ("brake, wz=.3, matched", dict(vx=0.25, speed_ref=0.25, brake=True, yaw_rate=0.3, yaw_rate_cmd=0.3), 1.0, 1.0),
            ("stand, wz=.3, matched", dict(vx=0.0, speed_ref=0.0, yaw_rate=0.3, yaw_rate_cmd=0.3), 1.0, 1.0),
            ("moving straight, wz=0, yaw=0", dict(vx=0.25, speed_ref=0.25, yaw_rate=0.0, yaw_rate_cmd=0.0), 1.0, 1.0),
            ("moving half speed, wz=0, yaw=0", dict(vx=0.125, speed_ref=0.25, yaw_rate=0.0, yaw_rate_cmd=0.0), 0.5, 0.5),
            ("moving vx=0 but wz=.3, matched", dict(vx=0.0, speed_ref=0.25, yaw_rate=0.3, yaw_rate_cmd=0.3), 1.0, 1.0),
            ("reverse vx=-.1, wz=0", dict(vx=-0.1, speed_ref=0.25, yaw_rate=0.0, yaw_rate_cmd=0.0), 0.0, 0.0),
            ("moving straight, stray yaw=.3", dict(vx=0.25, speed_ref=0.25, yaw_rate=0.3, yaw_rate_cmd=0.0), 1.0, 0.2),
        ]
        for name, kw, exp_gate, exp_term in cases:
            b = sample(**kw)
            with self.subTest(case=name):
                self.assertAlmostEqual(float(yaw_gate(b)[0]), exp_gate, places=6)
                self.assertAlmostEqual(float(terms(b)["yaw_rate"][0]), exp_term, places=6)

    def test_yaw_gate_command_deadband(self):
        self.assertEqual(ri.YAW_CMD_DEADBAND, 0.02)
        b = sample(vx=0.0, speed_ref=0.0, yaw_rate=0.0,
                   yaw_rate_cmd=torch.tensor([0.0, 0.0199, 0.0201, -0.0201]))
        gate = yaw_gate(b)
        self.assertEqual(gate.tolist(), [0.0, 0.0, 1.0, 1.0])
        # with a nonzero command the inner loop must track it, even when standing
        b2 = sample(vx=0.0, speed_ref=0.0, yaw_rate=0.0,
                    yaw_rate_cmd=torch.tensor([0.0, 0.0, 0.0201, -0.0201]))
        t = terms(b2)["yaw_rate"]
        self.assertEqual(t.tolist()[0], 0.0)
        self.assertGreater(float(t[2]), 0.0)  # wrong yaw_rate=0 for a nonzero command earns little
        self.assertAlmostEqual(float(t[2]), float(quality(torch.tensor(-0.0201), 0.15)), places=5)

    def test_yaw_gate_straight_hold_partial_credit(self):
        # straight command, forward motion: gate = relu(ratio) (partial at low speed)
        b = sample(vx=0.125, speed_ref=0.25, yaw_rate=0.0, yaw_rate_cmd=0.0)
        self.assertAlmostEqual(float(yaw_gate(b)[0]), 0.5, places=6)
        self.assertAlmostEqual(float(terms(b)["yaw_rate"][0]), 0.5, places=6)
        self.assertAlmostEqual(float(weighted_terms(b)["yaw_rate"][0]), 1.0, places=6)


class TestProgressAndSpeed(unittest.TestCase):
    def test_progress_independent_of_error(self):
        base = dict(vx=0.125, speed_ref=0.25, yaw_rate=0.1, yaw_rate_cmd=0.1)
        b_small = sample(**base, error=0.0, prev_error=0.0, yaw_ref_rate=0.0, offset=0.0, track=False)
        b_big = sample(**base, error=2.5, prev_error=-2.0, yaw_ref_rate=1.37, offset=0.5, track=True)
        t_small, t_big = terms(b_small), terms(b_big)
        for k in WEIGHTS:
            self.assertAlmostEqual(float(t_small[k][0]), float(t_big[k][0]), places=7, msg=k)
        self.assertAlmostEqual(raw(b_small), raw(b_big), places=7)
        # progress/speed are exactly the no-error values
        self.assertAlmostEqual(float(t_small["progress"][0]), 0.5, places=6)
        self.assertAlmostEqual(float(t_small["speed"][0]), 0.5 * float(quality(torch.tensor(-0.125), 0.08)), places=6)
        # even non-finite logging fields must not leak into the inner reward
        b_nan = sample(**base, error=float("nan"), prev_error=float("inf"), yaw_ref_rate=float("-inf"),
                       offset=float("nan"))
        r_nan = reward(b_nan)
        self.assertTrue(bool(torch.isfinite(r_nan).all()))
        self.assertAlmostEqual(float(r_nan[0]), raw(b_small), places=7)

    def test_progress_no_cos(self):
        # progress = moving * clamp(vx / max(speed_ref, .05), -1, 1), no cos(err)
        for err in (0.0, math.radians(5), math.radians(10), math.radians(25),
                    math.radians(90), math.pi):
            t = terms(sample(vx=0.125, speed_ref=0.25, error=err))
            self.assertAlmostEqual(float(t["progress"][0]), 0.5, places=6, msg=f"err={err}")
        # equivalent to a 90 deg error (old cos would have given 0.0 there)
        t90 = terms(sample(vx=0.25, speed_ref=0.25, error=math.radians(90)))
        self.assertAlmostEqual(float(t90["progress"][0]), 1.0, places=6)
        self.assertAlmostEqual(float(weighted_terms(sample(vx=0.25, speed_ref=0.25))["progress"][0]), 3.0, places=6)

    def test_progress_signed_and_clamped(self):
        cases = [
            (0.125, 0.25, 0.5),
            (0.25, 0.25, 1.0),
            (0.50, 0.25, 1.0),   # ratio clamped to +1
            (0.00, 0.25, 0.0),
            (-0.125, 0.25, -0.5),
            (-0.25, 0.25, -1.0),
            (-0.50, 0.25, -1.0),  # ratio clamped to -1
            (0.25, 0.0, 0.0),     # not moving -> 0
            (0.25, 0.024, 0.0),   # speed_ref below the moving threshold (not > .025) -> 0
        ]
        for vx, ref, exp in cases:
            b = sample(vx=vx, speed_ref=ref)
            self.assertAlmostEqual(float(terms(b)["progress"][0]), exp, places=6, msg=f"vx={vx}, ref={ref}")
        b_brake = sample(vx=0.25, speed_ref=0.25, brake=True)
        self.assertEqual(float(terms(b_brake)["progress"][0]), 0.0)

    def test_speed_gating_and_low_vx(self):
        q = float(quality(torch.tensor(-0.125), 0.08))
        self.assertAlmostEqual(q, 1.0 / (1.0 + (0.125 / 0.08) ** 2), places=7)
        expected = {
            0.0: 0.0,
            0.125: 0.5 * q,
            0.25: 1.0,
            0.33: float(quality(torch.tensor(0.08), 0.08)),  # gating clamped to 1, |vx-ref|=.08 -> .5
            -0.10: 0.0,
        }
        for vx, exp in expected.items():
            b = sample(vx=vx, speed_ref=0.25)
            self.assertAlmostEqual(float(terms(b)["speed"][0]), exp, places=6, msg=f"vx={vx}")
        # weighted speed contribution at vx=.125
        b = sample(vx=0.125, speed_ref=0.25)
        self.assertAlmostEqual(float(weighted_terms(b)["speed"][0]), 1.5 * 0.5 * q, places=6)
        # zero reference never pays speed/progress
        b0 = sample(vx=0.25, speed_ref=0.0)
        self.assertEqual(float(terms(b0)["speed"][0]), 0.0)
        self.assertEqual(float(terms(b0)["progress"][0]), 0.0)

    def test_no_free_speed_at_zero(self):
        b = sample(vx=0.0, speed_ref=0.25)
        t = terms(b)
        self.assertEqual(float(t["speed"][0]), 0.0)
        self.assertEqual(float(t["progress"][0]), 0.0)
        self.assertEqual(float(t["yaw_rate"][0]), 0.0)
        self.assertEqual(float(t["reverse"][0]), 0.0)
        self.assertAlmostEqual(raw(b), 2.0, places=6)  # upright only
        # moving with vx=0 must not beat standstill (4) on this reward
        self.assertLess(raw(b), raw(sample(vx=0.0, speed_ref=0.0)))


class TestBaselinesAndOldTerms(unittest.TestCase):
    def test_standstill_baseline_inner(self):
        # stand mode, still: upright 2 + stand 2 = 4 raw/step (old was 7.5)
        stand = sample(speed_ref=0.0, vx=0.0, vy=0.0, yaw_rate=0.0, yaw_rate_cmd=0.0)
        t = terms(stand)
        self.assertAlmostEqual(float(t["upright"][0]), 1.0, places=6)
        self.assertAlmostEqual(float(t["stand"][0]), 1.0, places=6)
        for k in ("speed", "progress", "yaw_rate", "lateral", "reverse", "effort_delta", "fall"):
            self.assertEqual(float(t[k][0]), 0.0, k)
        self.assertAlmostEqual(raw(stand), 4.0, places=6)
        self.assertAlmostEqual(raw(stand) * 0.02 * 600, 48.0, places=4)  # 12 s
        # moving mode, still: upright only = 2 raw/step (24 per 12 s)
        moving_still = sample(vx=0.0, speed_ref=0.25, yaw_rate=0.0, yaw_rate_cmd=0.0)
        self.assertAlmostEqual(raw(moving_still), 2.0, places=6)
        self.assertAlmostEqual(raw(moving_still) * 0.02 * 600, 24.0, places=4)
        # brake (coast), still, zero command: upright only = 2 raw/step (24 per 12 s)
        brake_still = sample(vx=0.0, speed_ref=0.25, brake=True, yaw_rate=0.0, yaw_rate_cmd=0.0)
        self.assertAlmostEqual(raw(brake_still), 2.0, places=6)
        self.assertAlmostEqual(raw(brake_still) * 0.02 * 600, 24.0, places=4)
        # no 3.5 heading free credit and no 2.0 stand credit while braking
        self.assertNotIn("heading", t)
        self.assertNotIn("braking", t)
        self.assertEqual(float(terms(brake_still)["stand"][0]), 0.0)

    def test_moving_aligned_max_scale(self):
        # moving, vx=speed_ref, both turn-direction pairs matched: upright+speed+progress+yaw_rate
        for wz in (0.3, 0.0):
            b = sample(vx=0.25, speed_ref=0.25, vy=0.0, up=1.0, yaw_rate=wz, yaw_rate_cmd=wz)
            t = terms(b)
            self.assertAlmostEqual(float(t["upright"][0]), 1.0, places=6)
            self.assertAlmostEqual(float(t["lateral"][0]), 0.0, places=6)
            self.assertAlmostEqual(float(t["reverse"][0]), 0.0, places=6)
            self.assertAlmostEqual(float(t["speed"][0]), 1.0, places=6)
            self.assertAlmostEqual(float(t["progress"][0]), 1.0, places=6)
            self.assertAlmostEqual(float(t["yaw_rate"][0]), 1.0, places=6)
            self.assertAlmostEqual(float(t["stand"][0]), 0.0, places=6)
            self.assertAlmostEqual(float(t["fall"][0]), 0.0, places=6)
            self.assertAlmostEqual(raw(b), 8.5, places=6, msg=f"wz={wz}")
        self.assertAlmostEqual(8.5 * 0.02 * 600, 102.0, places=4)  # 12 s upper bound

    def test_brake_zero_v0_no_free_braking(self):
        # old rewards.py gave brake + heading + upright = 7.5 for a motionless coast;
        # inner v1 has no braking/coast_distance, so only upright (2) remains.
        b = sample(brake=True, speed_ref=0.0, vx=0.0, vy=0.0, yaw_rate=0.0, yaw_rate_cmd=0.0)
        t = terms(b)
        for name in ("braking", "coast_distance", "heading"):
            self.assertNotIn(name, t)
            self.assertNotIn(name, WEIGHTS)
        self.assertAlmostEqual(raw(b), 2.0, places=6)
        # same when the reference is positive but the robot never moved (v0 = 0)
        b2 = sample(brake=True, speed_ref=0.5, vx=0.0, yaw_rate=0.0, yaw_rate_cmd=0.0)
        self.assertAlmostEqual(raw(b2), 2.0, places=6)

    def test_fall_impulse(self):
        fallen = torch.tensor([False, True, False, False])
        b = sample(fallen=fallen, vx=0.25, speed_ref=0.25, yaw_rate=0.3, yaw_rate_cmd=0.3)
        r = reward(b)
        self.assertAlmostEqual(float(r[0]), 8.5, places=6)
        self.assertGreater(float(r[0]), 0.0)
        for dt in (0.02, 0.01):
            r = reward(b, dt)
            self.assertAlmostEqual(float(r[1]) * dt, -20.0, places=5, msg=f"dt={dt}")
            t = terms(b, dt)
            for k, v in t.items():
                if k != "fall":
                    self.assertEqual(float(v[1]), 0.0, f"{k} must be zeroed on fall")
            self.assertEqual(float(t["fall"][1]), 1.0)
            self.assertEqual(float(t["fall"][0]), 0.0)
            self.assertAlmostEqual(float(weighted_terms(b, dt)["fall"][1]), -20.0 / dt, places=5)
        self.assertAlmostEqual(raw(sample(fallen=torch.zeros(N, dtype=torch.bool))), 8.5, places=6)

    def test_dt_once_no_double_count(self):
        b = sample(vx=0.25, speed_ref=0.25, yaw_rate=0.3, yaw_rate_cmd=0.3)
        # per-step values do not depend on dt (manager multiplies by dt exactly once)
        for dt in (0.02, 0.01, 0.04):
            self.assertAlmostEqual(float(reward(b, dt)[0]), 8.5, places=6, msg=f"dt={dt}")
        self.assertAlmostEqual(float(reward(b, 0.02)[0] * 0.02 * 600), 102.0, places=4)
        self.assertAlmostEqual(
            float(sum(weighted_terms(b, 0.02).values())[0]), float(reward(b, 0.02)[0]), places=7
        )
        # only the fall impulse is divided by dt
        fb = sample(fallen=torch.tensor([False, True, False, False]))
        self.assertAlmostEqual(float(reward(fb, 0.02)[1] * 0.02), -20.0, places=5)
        self.assertAlmostEqual(float(reward(fb, 0.04)[1] * 0.04), -20.0, places=5)

    def test_old_rewards_unchanged_and_isolated(self):
        # D8: old rewards.py stays intact and is not used by the inner reward.
        import rewards as old

        self.assertEqual(old.WEIGHTS["heading"], 3.5)
        self.assertEqual(
            set(old.WEIGHTS),
            {"upright", "stand", "progress", "speed", "heading", "closing", "crossing",
             "damping", "lateral", "center", "braking", "reverse", "effort_delta",
             "coast_distance", "fall"},
        )

        def old_batch(**kw):
            z = torch.zeros(N)
            d = dict(
                up=z + 1.0, vx=z + 0.25, vy=z.clone(), speed_ref=z + 0.25,
                error=z.clone(), prev_error=z.clone(), yaw_rate=z.clone(),
                yaw_ref_rate=z.clone(), action_delta=torch.zeros(N, 14),
                offset=z.clone(), coast_path=z.clone(), coast_budget=z.clone(),
                brake=z.bool(), track=z.bool(), discontinuity=z.bool(), fallen=z.bool(),
            )
            for key, value in kw.items():
                if isinstance(value, torch.Tensor):
                    d[key] = value
                elif key in ("brake", "track", "discontinuity", "fallen"):
                    d[key] = torch.full((N,), bool(value), dtype=torch.bool)
                else:
                    d[key] = torch.full((N,), float(value))
            return old.Batch(**d)

        # old idle stand still pays heading 3.5 (free credit) -> 7.5/step
        old_idle = old_batch(vx=0.0, speed_ref=0.0, yaw_rate=0.0, yaw_ref_rate=0.0, error=0.0)
        ot = old.terms(old_idle)
        self.assertAlmostEqual(float(ot["heading"][0]), 1.0, places=6)
        self.assertAlmostEqual(float(ot["stand"][0]), 1.0, places=6)
        self.assertAlmostEqual(float(ot["upright"][0]), 1.0, places=6)
        self.assertAlmostEqual(float(old.reward(old_idle)[0]), 7.5, places=5)
        # old moving/aligned raw is 10.0 (upright 2 + progress 3 + speed 1.5 + heading 3.5)
        old_move = old_batch(vx=0.25, speed_ref=0.25, error=0.0, yaw_rate=0.0, yaw_ref_rate=0.0)
        self.assertAlmostEqual(float(old.reward(old_move)[0]), 10.0, places=5)
        # old motionless coast: braking 2 + free heading 3.5 + upright 2 = 7.5 (known flaw, untouched)
        old_coast = old_batch(vx=0.0, speed_ref=0.0, brake=True, error=0.0, yaw_rate=0.0)
        oct = old.terms(old_coast)
        self.assertAlmostEqual(float(oct["braking"][0]), 1.0, places=6)
        self.assertAlmostEqual(float(oct["heading"][0]), 1.0, places=6)
        self.assertAlmostEqual(float(old.reward(old_coast)[0]), 7.5, places=5)

        # same physical states under the inner reward: no free heading / braking
        inner_idle = sample(vx=0.0, speed_ref=0.0, yaw_rate=0.0, yaw_rate_cmd=0.0, error=0.0)
        self.assertAlmostEqual(raw(inner_idle), 4.0, places=6)
        inner_coast = sample(vx=0.0, speed_ref=0.0, brake=True, yaw_rate=0.0, yaw_rate_cmd=0.0, error=0.0)
        self.assertAlmostEqual(raw(inner_coast), 2.0, places=6)
        inner_move = sample(vx=0.25, speed_ref=0.25, yaw_rate=0.0, yaw_rate_cmd=0.0, error=0.0)
        self.assertAlmostEqual(raw(inner_move), 8.5, places=6)
        for k in ("heading", "closing", "crossing", "damping", "center", "braking", "coast_distance"):
            self.assertIn(k, ot, f"old rewards must keep {k}")
            self.assertNotIn(k, WEIGHTS)
            self.assertNotIn(k, terms(inner_idle))
        # old module has no inner yaw_rate term; inner module has no error input
        self.assertNotIn("yaw_rate", old.WEIGHTS)
        self.assertNotIn("heading", WEIGHTS)


class TestOtherTerms(unittest.TestCase):
    def test_upright(self):
        for up, expected in (
            (1.0, 1.0),
            (math.cos(math.radians(20.0)), float(quality(torch.tensor(1.0 - math.cos(math.radians(20.0))), 0.055))),
            (0.0, float(quality(torch.tensor(1.0), 0.055))),
            (-1.0, float(quality(torch.tensor(2.0), 0.055))),
            (1.5, 1.0),  # clamped to 1
            (-2.0, float(quality(torch.tensor(2.0), 0.055))),  # clamped to -1
        ):
            t = terms(sample(up=up))
            self.assertAlmostEqual(float(t["upright"][0]), expected, places=5, msg=f"up={up}")
        b = sample(up=1.0)
        self.assertAlmostEqual(float(weighted_terms(b)["upright"][0]), 2.0, places=6)

    def test_lateral_and_reverse(self):
        for vy, exp in ((0.0, 0.0), (0.1, 0.5), (-0.1, 0.5), (0.2, 0.8), (5.0, 1.0 - float(quality(torch.tensor(5.0), 0.10)))):
            t = terms(sample(vy=vy))
            self.assertAlmostEqual(float(t["lateral"][0]), exp, places=6, msg=f"vy={vy}")
        t = terms(sample(vy=0.1))
        self.assertAlmostEqual(float(weighted_terms(sample(vy=0.1))["lateral"][0]), -0.6 * 0.5, places=6)
        for vx, exp in ((0.0, 0.0), (0.25, 0.0), (-0.05, 0.5), (-0.1, 0.8), (-5.0, 1.0 - float(quality(torch.tensor(-5.0), 0.05)))):
            t = terms(sample(vx=vx, speed_ref=0.25))
            self.assertAlmostEqual(float(t["reverse"][0]), exp, places=6, msg=f"vx={vx}")
        self.assertAlmostEqual(float(weighted_terms(sample(vx=-0.1, speed_ref=0.25))["reverse"][0]), -0.8, places=6)

    def test_effort_delta(self):
        base = sample(vx=0.25, speed_ref=0.25, yaw_rate=0.0, yaw_rate_cmd=0.0)
        self.assertEqual(float(terms(base)["effort_delta"][0]), 0.0)
        a1 = torch.full((N, 14), 0.1)
        b1 = sample(action_delta=a1, vx=0.25, speed_ref=0.25, yaw_rate=0.0, yaw_rate_cmd=0.0)
        # cost = mean(0.1^2) = 0.01 -> 0.01 / 0.05 = 0.2; weighted -0.18*0.2 = -0.036
        self.assertAlmostEqual(float(terms(b1)["effort_delta"][0]), 0.2, places=6)
        self.assertAlmostEqual(float(weighted_terms(b1)["effort_delta"][0]), -0.036, places=6)
        self.assertAlmostEqual(raw(b1), 8.5 - 0.036, places=6)
        a2 = torch.full((N, 14), 0.2)
        b2 = sample(action_delta=a2, vx=0.25, speed_ref=0.25, yaw_rate=0.0, yaw_rate_cmd=0.0)
        self.assertAlmostEqual(float(terms(b2)["effort_delta"][0]), 0.5, places=6)
        self.assertGreater(float(terms(b2)["effort_delta"][0]), float(terms(b1)["effort_delta"][0]))
        self.assertLess(raw(b2), raw(b1))
        # discontinuity zeroes the effort term
        bd = sample(action_delta=a1, discontinuity=True, vx=0.25, speed_ref=0.25,
                    yaw_rate=0.0, yaw_rate_cmd=0.0)
        self.assertEqual(float(terms(bd)["effort_delta"][0]), 0.0)
        self.assertAlmostEqual(raw(bd), 8.5, places=6)

    def test_terms_do_not_depend_on_optional_logging_fields(self):
        # explicit guard that the optional Batch fields are not read anywhere
        base = dict(vx=0.25, speed_ref=0.25, yaw_rate=0.3, yaw_rate_cmd=0.3, vy=0.0, up=1.0)
        variants = [
            dict(error=0.0, prev_error=0.0, yaw_ref_rate=0.0, offset=0.0, track=False),
            dict(error=3.0, prev_error=-3.0, yaw_ref_rate=2.0, offset=1.0, track=True),
            dict(error=float("nan"), prev_error=float("nan"), yaw_ref_rate=float("nan"),
                 offset=float("nan"), track=True),
        ]
        ref = terms(sample(**base, **variants[0]))
        for extra in variants[1:]:
            t = terms(sample(**base, **extra))
            for k in WEIGHTS:
                torch.testing.assert_close(t[k], ref[k], msg=f"{k} changed by {extra}")
            self.assertTrue(bool(torch.isfinite(reward(sample(**base, **extra))).all()))


if __name__ == "__main__":
    unittest.main(verbosity=2)
