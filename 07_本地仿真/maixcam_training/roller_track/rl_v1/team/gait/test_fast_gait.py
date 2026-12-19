"""Numerical cross-check and hot-path guards for team/gait/fast_gait.py.

The fake environment (`Rig`) is shared with test_gait.py so both modules are
driven by exactly the same tensors; every term and the total are compared at
every step.  The other tests pin wheel direction/units, four-wheel support,
the camera-shake term, and the absence of host-synchronizing calls or
per-environment Python loops in the per-step path.

Run:

    python -m unittest team.gait.test_fast_gait -v
    python team/gait/test_fast_gait.py
"""
from __future__ import annotations

import inspect
import sys
import unittest
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
for path in (HERE, HERE.parent.parent):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import fast_gait  # noqa: E402
import gait  # noqa: E402
from test_gait import Rig  # noqa: E402

ATOL = 2.0e-6
RTOL = 1.0e-5

CONSTANT_NAMES = (
    "WEIGHTS", "WHEEL_RADIUS_M", "CONTACT_SENSOR", "CONTACT_FORCE_N",
    "MOTION_SCALE_MPS", "PUSH_MOTION_SCALE_MPS", "SLIP_DEADBAND_MPS",
    "SLIP_SCALE_MPS", "AIR_GRACE_S", "AIR_SOFT_S", "BOOT_GRACE_S",
    "BOUNCE_SCALE_MPS", "SHAKE_SCALE_RADPS", "CAMERA_SCALE_RADPS",
    "LEG_QUIET_SCALE_RADPS", "CHATTER_HZ", "TAU_BODY_S", "TAU_BOUNCE_S",
    "TAU_CAMERA_S", "STEP_DT_DEFAULT",
)


def advance(rig, **kw):
    """Apply inputs, then emulate mjlab's step bump before the reward call."""
    rig._apply(**kw)
    rig.env.common_step_counter += 1
    rig.env.episode_length_buf += 1


def compare_all(case, ref_parts, fast_parts, atol=ATOL, rtol=RTOL):
    case.assertEqual(set(ref_parts), set(fast_parts))
    for name in ref_parts:
        torch.testing.assert_close(fast_parts[name], ref_parts[name],
                                   atol=atol, rtol=rtol, msg=name)


def compare(rig):
    ref_total, ref_parts = gait.gait_eval(rig.env, rig.batch)
    fast_total, fast_parts = fast_gait.gait_eval(rig.env, rig.batch)
    return (ref_total, ref_parts), (fast_total, fast_parts)


class TestContract(unittest.TestCase):
    def test_constants_match_reference(self):
        for name in CONSTANT_NAMES:
            self.assertEqual(getattr(fast_gait, name), getattr(gait, name), name)

    def test_layout_is_four_wheels_left_right(self):
        rig = Rig(2)
        layout = fast_gait.wheel_layout(rig.env)
        self.assertEqual(layout["names"], list(fast_gait.WHEEL_NAMES))
        self.assertEqual(layout["signs"], (1.0, 1.0, 1.0, 1.0))
        self.assertEqual(layout["left"], ["passive_LF_wheel", "passive_LR_wheel"])
        self.assertEqual(layout["right"], ["passive_RF_wheel", "passive_RR_wheel"])
        self.assertTrue(layout["side_ok"])
        self.assertAlmostEqual(layout["radius_m"], 0.0175)

    def test_describe(self):
        info = fast_gait.describe()
        self.assertEqual(info["terms"], list(gait.WEIGHTS))
        self.assertNotIn("fallen", info["active"])

class TestEquivalence(unittest.TestCase):
    """fast_gait must reproduce gait.py term-by-term on the same tensors."""

    def test_scripted_rollout(self):
        n = 8
        rig = Rig(n)
        gen = torch.Generator().manual_seed(11)
        for step in range(180):
            vx = torch.rand(n, generator=gen) * 0.8 - 0.2
            wheel_l = vx + (torch.rand(n, generator=gen) - 0.5) * 0.25
            wheel_r = vx + (torch.rand(n, generator=gen) - 0.5) * 0.25
            support = torch.rand(n, 2, generator=gen) > 0.2
            vz = (torch.rand(n, generator=gen) - 0.5) * 0.4
            ang = (torch.rand(n, generator=gen) - 0.5) * 2.0
            head = (torch.rand(n, generator=gen) - 0.5) * 4.0
            leg = (torch.rand(n, generator=gen) - 0.5) * 6.0
            speed_ref = torch.rand(n, generator=gen)
            brake = torch.rand(n, generator=gen) > 0.85
            fallen = torch.zeros(n, dtype=torch.bool)
            up = torch.ones(n)
            yaw = torch.full((n,), 0.5)
            if step % 43 == 0:
                fallen[1::3] = True
            if step % 31 == 0:
                up[0] = 0.2
            if 60 <= step < 85:                       # explicit flight phase
                support[0] = False
                support[1] = False
            if 95 <= step < 115:                      # explicit weight shift
                support[2] = torch.tensor([True, False])
                support[3] = torch.tensor([False, True])
            if step == 120:                           # NaN must stay finite
                vx = vx.clone()
                vx[2] = float("nan")
            if step % 47 == 46:                       # local resets
                rig.env.episode_length_buf[0] = 0
                rig.env.episode_length_buf[3] = 0
            advance(rig, vx=vx, wheel_l=wheel_l, wheel_r=wheel_r,
                    support=support, vz=vz, roll_rate=ang[:, 0],
                    pitch_rate=ang[:, 1], yaw_rate=yaw, head_speed=head,
                    leg_speed=leg, speed_ref=speed_ref, brake=brake,
                    fallen=fallen, up=up)
            (ref_total, ref_parts), (fast_total, fast_parts) = compare(rig)
            compare_all(self, ref_parts, fast_parts)
            torch.testing.assert_close(fast_total, ref_total,
                                       atol=3.0e-6, rtol=RTOL)

    def test_extreme_values(self):
        n = 4
        rig = Rig(n)
        for step in range(60):
            vx = torch.tensor([5.0, -5.0, 0.0, 0.3])
            wheel_l = torch.tensor([5.0, 5.0, 0.0, 0.3])
            wheel_r = torch.tensor([0.0, -5.0, 0.3, 0.3])
            ang = torch.tensor([8.0, -8.0, 0.0, 0.7])
            head = torch.tensor([10.0, -10.0, 0.0, 1.0])
            support = torch.tensor([[True, True], [False, False],
                                    [True, False], [True, True]])
            advance(rig, vx=vx, wheel_l=wheel_l, wheel_r=wheel_r,
                    support=support, vz=ang * 0.1, roll_rate=ang,
                    pitch_rate=-ang, yaw_rate=torch.zeros(n),
                    head_speed=head, speed_ref=torch.ones(n))
            (ref_total, ref_parts), (fast_total, fast_parts) = compare(rig)
            compare_all(self, ref_parts, fast_parts)
            torch.testing.assert_close(fast_total, ref_total,
                                       atol=3.0e-6, rtol=RTOL)

    def test_no_contact_sensor_fallback(self):
        n = 4
        rig = Rig(n, sensor=False)
        for step in range(60):
            z = torch.full((n,), 0.13)
            if 20 <= step < 40:
                z[0] = 0.20                       # height-based jump proxy
            advance(rig, vx=0.2, wheel_l=0.2, wheel_r=0.2, z=z)
            (ref_total, ref_parts), (fast_total, fast_parts) = compare(rig)
            compare_all(self, ref_parts, fast_parts)
            torch.testing.assert_close(fast_total, ref_total,
                                       atol=3.0e-6, rtol=RTOL)

    def test_custom_weights_match(self):
        rig = Rig(2)
        advance(rig, vx=0.3, wheel_l=0.3, wheel_r=0.3, speed_ref=0.3)
        _, ref_parts = gait.gait_eval(rig.env, rig.batch)
        _, fast_parts = fast_gait.gait_eval(rig.env, rig.batch)
        weights = {"glide": 2.0, "airborne": -7.5, "camera": -0.25}
        torch.testing.assert_close(
            fast_gait.gait_reward(rig.env, rig.batch, weights=weights),
            gait.gait_reward(rig.env, rig.batch, weights=weights),
            atol=ATOL, rtol=RTOL)
        for name in ref_parts:
            torch.testing.assert_close(fast_parts[name], ref_parts[name],
                                       atol=ATOL, rtol=RTOL, msg=name)

class WheelRig(Rig):
    """Rig with per-wheel speeds in LF, LR, RF, RR order."""

    def _apply(self, **kw):
        wheel4 = kw.pop("wheel4", None)
        super()._apply(**kw)
        if wheel4 is not None:
            w = torch.as_tensor(wheel4, dtype=torch.float32).reshape(-1, 4)
            if w.shape[0] == 1:
                w = w.expand(self.n, 4)
            self.data.joint_vel[:, 14:18] = w / fast_gait.WHEEL_RADIUS_M


class TestDirectionAndUnits(unittest.TestCase):
    def test_rolling_speed_is_rad_per_second_times_radius(self):
        rig = Rig(2)
        advance(rig, vx=0.3, wheel_l=0.3, wheel_r=0.3)
        v_roll, v_left, v_right = fast_gait.rolling_speed(rig.env, rig.batch)
        for value in (v_roll, v_left, v_right):
            torch.testing.assert_close(value, torch.full((2,), 0.3),
                                       atol=1e-5, rtol=0)
        omega = float(rig.data.joint_vel[0, 14])       # passive_LF_wheel, rad/s
        self.assertAlmostEqual(omega, 0.3 / 0.0175, places=4)

    def test_positive_joint_velocity_is_forward(self):
        rig = Rig(2)
        advance(rig, wheel_l=0.4, wheel_r=0.4)
        v_roll, _, _ = fast_gait.rolling_speed(rig.env, rig.batch)
        self.assertTrue(bool((v_roll > 0).all()))
        self.assertTrue(all(sign > 0 for sign in fast_gait.WHEEL_SIGNS))
        advance(rig, wheel_l=-0.4, wheel_r=-0.4)
        v_roll, _, _ = fast_gait.rolling_speed(rig.env, rig.batch)
        self.assertTrue(bool((v_roll < 0).all()))

    def test_forward_rolling_has_no_slip(self):
        rig = Rig(2)
        advance(rig, vx=0.3, wheel_l=0.3, wheel_r=0.3, speed_ref=0.3)
        total, parts = fast_gait.gait_eval(rig.env, rig.batch)
        self.assertLess(float(parts["slip"].max()), 1e-6)
        self.assertGreater(float(parts["glide"].min()), 0.7)
        self.assertGreater(float(parts["push"].min()), 0.4)
        self.assertGreater(float(total.min()), 0.0)

    def test_reverse_wheels_are_slip_not_progress(self):
        rig = Rig(2)
        advance(rig, vx=0.3, wheel_l=-0.3, wheel_r=-0.3, speed_ref=0.3)
        _, parts = fast_gait.gait_eval(rig.env, rig.batch)
        self.assertGreater(float(parts["slip"].min()), 0.8)
        self.assertLess(float(parts["glide"].max()), 0.2)

    def test_all_four_wheels_feed_the_rolling_speed(self):
        rig = WheelRig(1)
        advance(rig, vx=0.3, wheel4=[[0.3, 0.3, 0.3, 0.0]])
        v_roll, v_left, v_right = fast_gait.rolling_speed(rig.env, rig.batch)
        self.assertAlmostEqual(float(v_roll[0]), 0.225, places=5)
        self.assertAlmostEqual(float(v_left[0]), 0.30, places=5)
        self.assertAlmostEqual(float(v_right[0]), 0.15, places=5)
        _, parts = fast_gait.gait_eval(rig.env, rig.batch)
        self.assertGreater(float(parts["slip"][0]), 0.05)
        partial_glide = float(parts["glide"][0])
        advance(rig, vx=0.3, wheel4=[[0.3, 0.3, 0.3, 0.3]])
        _, parts = fast_gait.gait_eval(rig.env, rig.batch)
        self.assertLess(float(parts["slip"][0]), 1e-6)
        self.assertGreater(float(parts["glide"][0]), partial_glide + 0.1)

class TestSupportAndCamera(unittest.TestCase):
    def test_both_slots_are_four_wheel_support(self):
        rig = Rig(2)
        advance(rig, vx=0.3, wheel_l=0.3, wheel_r=0.3)
        _, parts = fast_gait.gait_eval(rig.env, rig.batch)
        self.assertGreater(float(parts["glide"].min()), 0.7)

    def test_single_support_is_weight_shift_not_jump(self):
        rig = Rig(2)
        support = torch.tensor([[True, False], [False, True]])
        for _ in range(40):
            advance(rig, vx=0.3, wheel_l=0.3, wheel_r=0.3,
                    speed_ref=0.3, support=support)
            _, parts = fast_gait.gait_eval(rig.env, rig.batch)
        self.assertLess(float(parts["airborne"].max()), 1e-6)
        self.assertGreater(float(parts["glide"].min()), 0.3)
        self.assertLess(float(parts["glide"].max()), 0.7)

    def test_both_slots_airborne_is_a_flight_phase(self):
        rig = Rig(2)
        for _ in range(45):
            advance(rig, vx=0.2, wheel_l=0.2, wheel_r=0.2, support=False)
            total, parts = fast_gait.gait_eval(rig.env, rig.batch)
        self.assertGreater(float(parts["airborne"].min()), 0.5)
        self.assertLess(float(total.max()), 0.0)

    def test_brake_keeps_glide_but_no_push(self):
        rig = Rig(2)
        advance(rig, vx=0.3, wheel_l=0.3, wheel_r=0.3,
                speed_ref=0.3, brake=True)
        _, parts = fast_gait.gait_eval(rig.env, rig.batch)
        self.assertLess(float(parts["push"].max()), 1e-6)
        self.assertGreater(float(parts["glide"].min()), 0.7)

    def test_camera_jitter_is_penalised(self):
        rig = Rig(2)
        for i in range(20):
            advance(rig, head_speed=2.0 if i % 2 else -2.0)
            _, parts = fast_gait.gait_eval(rig.env, rig.batch)
        self.assertGreater(float(parts["camera"].min()), 0.5)

    def test_still_head_has_no_camera_term(self):
        rig = Rig(2)
        for _ in range(20):
            advance(rig, head_speed=0.0)
            _, parts = fast_gait.gait_eval(rig.env, rig.batch)
        self.assertLess(float(parts["camera"].max()), 1e-6)

    def test_standing_still_scores_zero(self):
        rig = Rig(2)
        for _ in range(20):
            advance(rig, vx=0.0, wheel_l=0.0, wheel_r=0.0, speed_ref=0.0)
            total, _ = fast_gait.gait_eval(rig.env, rig.batch)
        self.assertLess(float(total.abs().max()), 1e-6)

class TestHotPathGuards(unittest.TestCase):
    """Structural guarantees: no host syncs and no per-environment loops."""

    def test_update_has_no_sync_and_no_env_loop(self):
        src = inspect.getsource(fast_gait._update)
        for token in (".item(", ".tolist(", ".cpu(", ".numpy(", "bool(", "int(",
                      " for ", "while "):
            self.assertNotIn(token, src)

    def test_hot_helpers_have_no_host_sync(self):
        for func in (fast_gait._filters, fast_gait._terms, fast_gait._rolling,
                     fast_gait._support, fast_gait._snapshot):
            src = inspect.getsource(func)
            for token in (".item(", ".tolist(", ".cpu(", ".numpy(",
                          "bool(", "int("):
                self.assertNotIn(token, src, f"{func.__name__}: {token}")

    def test_tag_never_converts_a_tensor(self):
        src = inspect.getsource(fast_gait._tag)
        for token in (".item(", ".tolist(", "int(", "float(", "bool("):
            self.assertNotIn(token, src)

    def test_no_per_env_loop_in_terms(self):
        for func in (fast_gait._update, fast_gait._terms, fast_gait._rolling,
                     fast_gait._filters):
            self.assertNotIn(" for ", inspect.getsource(func), func.__name__)

    def test_large_batch_shapes_and_finiteness(self):
        n = 1024
        rig = Rig(n)
        gen = torch.Generator().manual_seed(3)
        for _ in range(4):
            vx = torch.rand(n, generator=gen) - 0.2
            support = torch.rand(n, 2, generator=gen) > 0.3
            advance(rig, vx=vx, wheel_l=vx, wheel_r=vx, support=support)
            total, parts = fast_gait.gait_eval(rig.env, rig.batch)
            self.assertEqual(tuple(total.shape), (n,))
            self.assertTrue(bool(torch.isfinite(total).all()))
            for name, value in parts.items():
                self.assertEqual(tuple(value.shape), (n,), name)
                self.assertTrue(bool(torch.isfinite(value).all()), name)


class TestAPI(unittest.TestCase):
    def test_cache_updates_once_per_int_step(self):
        rig = Rig(2)
        advance(rig, vx=0.3, wheel_l=0.3, wheel_r=0.3)
        self.assertIsNone(getattr(rig.env, fast_gait.STATE_ATTR, None))
        total = fast_gait.gait_reward(rig.env, rig.batch)
        state = getattr(rig.env, fast_gait.STATE_ATTR)
        age = state["age"].clone()
        again = fast_gait.gait_reward(rig.env, rig.batch)
        torch.testing.assert_close(again, total)
        torch.testing.assert_close(state["age"], age)
        parts = fast_gait.gait_breakdown(rig.env, rig.batch)
        torch.testing.assert_close(state["age"], age)
        self.assertEqual(set(parts), set(fast_gait.WEIGHTS))

    def test_tensor_counter_disables_cache_without_sync(self):
        rig = Rig(2)
        rig.env.episode_length_buf += 5
        rig.env.common_step_counter = torch.tensor(7)
        fast_gait.gait_eval(rig.env, rig.batch)
        state = getattr(rig.env, fast_gait.STATE_ATTR)
        first = float(state["age"][0])
        fast_gait.gait_eval(rig.env, rig.batch)
        second = float(state["age"][0])
        self.assertAlmostEqual(second - first, 0.02, places=6)

    def test_reset_state_drops_filters(self):
        rig = Rig(2)
        advance(rig)
        fast_gait.gait_reward(rig.env, rig.batch)
        self.assertTrue(hasattr(rig.env, fast_gait.STATE_ATTR))
        fast_gait.reset_state(rig.env)
        self.assertFalse(hasattr(rig.env, fast_gait.STATE_ATTR))

    def test_contributions_and_active_terms(self):
        rig = Rig(2)
        advance(rig, vx=0.3, wheel_l=0.3, wheel_r=0.3, speed_ref=0.3)
        total, parts = fast_gait.gait_eval(rig.env, rig.batch)
        torch.testing.assert_close(sum(fast_gait.contributions(parts).values()),
                                   total, atol=ATOL)
        self.assertEqual(set(fast_gait.active_terms()),
                         set(fast_gait.WEIGHTS) - {"fallen"})
        peaks = fast_gait.term_peaks(parts)
        self.assertEqual(set(peaks), set(parts))
        self.assertIsInstance(peaks["glide"], torch.Tensor)


if __name__ == "__main__":
    unittest.main(verbosity=2)
