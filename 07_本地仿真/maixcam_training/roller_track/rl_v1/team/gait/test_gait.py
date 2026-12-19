"""CPU unit tests for team/gait/gait.py.

No mujoco, no mjlab, no GPU: a fake scene reproduces exactly the tensors
roller_env.py exposes (joint names/order, feet_ground_contact found/force,
root state) so the shaping logic can be checked before the simulator runs.

Run from the repo root or from team/gait:

    python -m unittest team.gait.test_gait -v
    python team/gait/test_gait.py
"""
from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

HERE = Path(__file__).resolve().parent
for path in (HERE, HERE.parent.parent):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import gait  # noqa: E402

# Same 18-joint layout as robot_allcollisions_rollers.xml: 10 leg + 4
# neck/head + 4 wheels (exact names, deliberately re-ordered so the name-based
# resolver is exercised rather than relying on XML order).
JOINT_NAMES = [
    "left_hip_yaw", "left_hip_roll", "left_hip_pitch", "left_knee", "left_ankle",
    "right_hip_yaw", "right_hip_roll", "right_hip_pitch", "right_knee", "right_ankle",
    "neck_pitch", "head_pitch", "head_yaw", "head_roll",
    "passive_LF_wheel", "passive_LR_wheel", "passive_RF_wheel", "passive_RR_wheel",
]
WHEEL_L = slice(14, 16)
WHEEL_R = slice(16, 18)
HEAD = slice(10, 14)
LEG = slice(0, 10)


class _Data:
    pass


class Rig:
    """Minimal env + batch with per-env, per-side controls."""

    def __init__(self, n: int = 4, sensor: bool = True):
        self.n = n
        self.device = torch.device("cpu")
        self.dt = 0.02

        data = _Data()
        data.joint_vel = torch.zeros(n, len(JOINT_NAMES))
        data.root_link_ang_vel_b = torch.zeros(n, 3)
        data.root_link_lin_vel_w = torch.zeros(n, 3)
        data.root_link_pos_w = torch.zeros(n, 3)
        data.joint_pos = torch.zeros(n, len(JOINT_NAMES))
        data.actuator_force = torch.zeros(n, len(JOINT_NAMES))

        robot = SimpleNamespace(data=data, joint_names=list(JOINT_NAMES))
        scene = {"robot": robot}
        if sensor:
            sensor_data = _Data()
            sensor_data.found = torch.zeros(n, 2, 1)
            sensor_data.force = torch.zeros(n, 2, 3)
            scene["feet_ground_contact"] = SimpleNamespace(data=sensor_data)
        self.data = data
        self.sensor = scene.get("feet_ground_contact")

        self.env = SimpleNamespace(
            scene=scene,
            device=self.device,
            step_dt=self.dt,
            common_step_counter=0,
            episode_length_buf=torch.zeros(n, dtype=torch.long),
        )

        # per-env controls (scalars are broadcast)
        self.vx = 0.0
        self.vy = 0.0
        self.vz = 0.0
        self.z = 0.13
        self.wheel_l = 0.0
        self.wheel_r = 0.0
        self.leg_speed = 0.0
        self.head_speed = 0.0
        self.roll_rate = 0.0
        self.pitch_rate = 0.0
        self.yaw_rate = 0.0
        self.support = True
        self.force_n = 1.0
        self.speed_ref = 0.0
        self.brake = False
        self.fallen = False
        self.up = 1.0
        self.no_joint_vel = False

        self.batch = SimpleNamespace(
            vx=torch.zeros(n),
            vy=torch.zeros(n),
            up=torch.ones(n),
            speed_ref=torch.zeros(n),
            brake=torch.zeros(n, dtype=torch.bool),
            fallen=torch.zeros(n, dtype=torch.bool),
            discontinuity=torch.zeros(n, dtype=torch.bool),
        )

    # -- helpers -----------------------------------------------------------
    def _col(self, value) -> torch.Tensor:
        t = torch.as_tensor(value, dtype=torch.float32)
        if t.ndim == 0:
            return t.expand(self.n).clone()
        t = t.reshape(-1)
        if t.numel() == 1:
            return t.expand(self.n).clone()
        if t.numel() != self.n:
            raise ValueError(f"expected {self.n} values, got {t.numel()}")
        return t

    def _sup(self, value) -> torch.Tensor:
        t = torch.as_tensor(value, dtype=torch.bool)
        if t.ndim == 0:
            return t.expand(self.n, 2).clone()
        if t.ndim == 1:
            if t.numel() == 2:
                return t.expand(self.n, 2).clone()
            if t.numel() == self.n:
                return t.unsqueeze(-1).expand(self.n, 2).clone()
        if tuple(t.shape) == (self.n, 2):
            return t
        raise ValueError(f"cannot interpret support of shape {tuple(t.shape)}")

    def _flag(self, value) -> torch.Tensor:
        t = torch.as_tensor(value, dtype=torch.bool)
        if t.numel() == 1:
            return t.expand(self.n).clone()
        return t.reshape(-1)

    def _apply(self, **kw) -> None:
        for key, value in kw.items():
            if not hasattr(self, key):
                raise AttributeError(key)
            setattr(self, key, value)

        vx, vy, vz = self._col(self.vx), self._col(self.vy), self._col(self.vz)
        wheel_l = self._col(self.wheel_l) / gait.WHEEL_RADIUS_M
        wheel_r = self._col(self.wheel_r) / gait.WHEEL_RADIUS_M
        leg = self._col(self.leg_speed)
        head = self._col(self.head_speed)
        roll = self._col(self.roll_rate)
        pitch = self._col(self.pitch_rate)
        yaw = self._col(self.yaw_rate)

        if not self.no_joint_vel:
            self.data.joint_vel[:] = 0.0
            self.data.joint_vel[:, LEG] = leg.unsqueeze(-1)
            self.data.joint_vel[:, HEAD] = head.unsqueeze(-1)
            self.data.joint_vel[:, WHEEL_L] = wheel_l.unsqueeze(-1)
            self.data.joint_vel[:, WHEEL_R] = wheel_r.unsqueeze(-1)
        self.data.root_link_ang_vel_b[:] = torch.stack((roll, pitch, yaw), dim=-1)
        self.data.root_link_lin_vel_w[:] = 0.0
        self.data.root_link_lin_vel_w[:, 2] = vz
        self.data.root_link_pos_w[:] = 0.0
        self.data.root_link_pos_w[:, 2] = self._col(self.z)

        self.batch.vx[:] = vx
        self.batch.vy[:] = vy
        self.batch.up[:] = self._col(self.up)
        self.batch.speed_ref[:] = self._col(self.speed_ref)
        self.batch.brake[:] = self._flag(self.brake)
        self.batch.fallen[:] = self._flag(self.fallen)
        self.batch.discontinuity[:] = False

        if self.sensor is not None:
            support = self._sup(self.support)
            self.sensor.data.found[:] = support.to(torch.float32).unsqueeze(-1)
            magnitude = support.to(torch.float32) * float(self.force_n)
            self.sensor.data.force[:] = 0.0
            self.sensor.data.force[:, :, 2] = magnitude

    def step(self, **kw):
        self._apply(**kw)
        self.env.common_step_counter += 1
        self.env.episode_length_buf += 1
        total = gait.gait_reward(self.env, self.batch)
        parts = gait.gait_breakdown(self.env, self.batch)
        return total, parts

    @property
    def state(self) -> dict:
        return getattr(self.env, gait.STATE_ATTR)


def run(rig: Rig, steps: int = 1, **kw):
    total = parts = None
    for _ in range(steps):
        total, parts = rig.step(**kw)
    return total, parts


class TestContract(unittest.TestCase):
    def test_terms_shapes_bounds(self):
        rig = Rig(3)
        total, parts = run(rig, 8, vx=0.3, wheel_l=0.3, wheel_r=0.3, speed_ref=0.3)
        self.assertEqual(set(parts), set(gait.WEIGHTS))
        for name, value in parts.items():
            self.assertEqual(tuple(value.shape), (3,), name)
            self.assertTrue(torch.isfinite(value).all(), name)
            self.assertGreaterEqual(float(value.min()), -1e-6, name)
            self.assertLessEqual(float(value.max()), 1.0 + 1e-6, name)
        self.assertEqual(tuple(total.shape), (3,))
        self.assertTrue(torch.isfinite(total).all())

    def test_weighted_sum_matches_breakdown(self):
        rig = Rig(2)
        total, parts = run(rig, 10, vx=0.25, wheel_l=0.25, wheel_r=0.25, speed_ref=0.25)
        expected = sum(gait.WEIGHTS[name] * parts[name] for name in parts)
        torch.testing.assert_close(total, expected)

    def test_describe(self):
        info = gait.describe()
        self.assertEqual(info["terms"], list(gait.WEIGHTS))
        self.assertEqual(info["contact_sensor"], gait.CONTACT_SENSOR)
        self.assertAlmostEqual(info["wheel_radius_m"], 0.0175)

    def test_probe_reports_interfaces(self):
        rig = Rig(3)
        info = gait.probe(rig.env)
        self.assertEqual(info["n_joints"], len(JOINT_NAMES))
        self.assertEqual(info["contact_sensor"], gait.CONTACT_SENSOR)
        self.assertEqual(info["contact_shape"], (3, 2, 1))
        self.assertEqual(len(info["wheel_joints"]), 4)
        self.assertEqual(len(info["head_joints"]), 4)
        self.assertEqual(len(info["leg_joints"]), 10)
        blind = Rig(2, sensor=False)
        self.assertIsNone(gait.probe(blind.env)["contact_sensor"])

    def test_weights_override(self):
        rig = Rig(2)
        run(rig, 8, vx=0.3, wheel_l=0.3, wheel_r=0.3, speed_ref=0.0)
        zero = gait.gait_reward(rig.env, rig.batch, weights={})
        self.assertTrue(torch.equal(zero, torch.zeros(2)))
        only_glide = gait.gait_reward(rig.env, rig.batch, weights={"glide": 2.0})
        parts = gait.gait_breakdown(rig.env, rig.batch)
        torch.testing.assert_close(only_glide, 2.0 * parts["glide"])

    def test_gait_eval_matches_reward(self):
        rig = Rig(2)
        run(rig, 8, vx=0.3, wheel_l=0.3, wheel_r=0.3, speed_ref=0.3)
        total, parts = gait.gait_eval(rig.env, rig.batch)
        self.assertEqual(len(parts), len(gait.WEIGHTS))
        torch.testing.assert_close(total, gait.gait_reward(rig.env, rig.batch))
        weighted = gait.contributions(parts)
        summed = sum(weighted.values())
        torch.testing.assert_close(total, summed)

    def test_standing_still_earns_nothing(self):
        """No farm for standing: every shaping term is gated on motion/support."""
        rig = Rig(2)
        total, _ = run(rig, 20, vx=0.0, wheel_l=0.0, wheel_r=0.0, speed_ref=0.0)
        self.assertLess(float(total.abs().max()), 1e-6)


class TestGlideAndSlip(unittest.TestCase):
    def test_supported_rolling_glides(self):
        rig = Rig(2)
        total, parts = run(rig, 8, vx=0.3, wheel_l=0.3, wheel_r=0.3, speed_ref=0.3)
        self.assertGreater(float(parts["glide"].min()), 0.7)
        self.assertLess(float(parts["slip"].max()), 1e-6)
        self.assertGreater(float(parts["push"].min()), 0.4)
        self.assertGreater(float(total.min()), 1.0)

    def test_free_spin_is_penalised(self):
        bad = Rig(2)
        _, bad_parts = run(bad, 8, vx=0.0, wheel_l=1.0, wheel_r=1.0)
        good = Rig(2)
        _, good_parts = run(good, 8, vx=0.3, wheel_l=0.3, wheel_r=0.3)
        self.assertGreater(float(bad_parts["slip"].min()), 0.8)
        self.assertLess(float(bad_parts["glide"].max()), 1e-6)
        self.assertGreater(float(good_parts["glide"].min()), 0.7)

    def test_locked_wheel_skid_is_penalised(self):
        skid = Rig(2)
        _, parts = run(skid, 8, vx=0.35, wheel_l=0.0, wheel_r=0.0)
        self.assertGreater(float(parts["slip"].min()), 0.5)
        self.assertLess(float(parts["glide"].max()), 0.2)

    def test_reverse_is_symmetric(self):
        forward = Rig(2)
        f_total, f_parts = run(forward, 10, vx=0.3, wheel_l=0.3, wheel_r=0.3, speed_ref=0.3)
        reverse = Rig(2)
        r_total, r_parts = run(reverse, 10, vx=-0.3, wheel_l=-0.3, wheel_r=-0.3, speed_ref=0.3)
        self.assertGreater(float(r_parts["push"].min()), 0.4)
        self.assertLess(float(r_parts["slip"].max()), 1e-6)
        torch.testing.assert_close(r_total, f_total)

    def test_single_support_is_weight_shift_not_jump(self):
        rig = Rig(2)
        support = torch.tensor([[True, False], [True, False]])
        total, parts = run(rig, 40, vx=0.3, wheel_l=0.3, wheel_r=0.3,
                           speed_ref=0.3, support=support)
        self.assertLess(float(parts["airborne"].max()), 1e-6)
        self.assertGreater(float(parts["glide"].min()), 0.3)
        self.assertGreater(float(total.min()), 0.5)

    def test_left_right_mirror_is_equal(self):
        left = Rig(2)
        l_total, _ = run(left, 8, vx=0.3, wheel_l=0.3, wheel_r=0.0,
                        speed_ref=0.3, support=torch.tensor([[True, False], [True, False]]))
        right = Rig(2)
        r_total, _ = run(right, 8, vx=0.3, wheel_l=0.0, wheel_r=0.3,
                         speed_ref=0.3, support=torch.tensor([[False, True], [False, True]]))
        torch.testing.assert_close(l_total, r_total)


class TestAirborneAndBounce(unittest.TestCase):
    def test_both_airborne_is_penalised(self):
        rig = Rig(2)
        total, parts = run(rig, 45, vx=0.2, wheel_l=0.2, wheel_r=0.2, support=False)
        self.assertGreater(float(parts["airborne"].min()), 0.5)
        self.assertLess(float(total.max()), 0.0)

    def test_jump_in_place_is_penalised(self):
        """A hop at zero speed is still a flight phase, not a weight shift."""
        rig = Rig(2)
        total, parts = run(rig, 45, vx=0.0, wheel_l=0.0, wheel_r=0.0, support=False)
        self.assertGreater(float(parts["airborne"].min()), 0.5)
        self.assertLess(float(total.max()), 0.0)

    def test_short_unload_is_not_airborne(self):
        rig = Rig(2)
        run(rig, 30, vx=0.2, wheel_l=0.2, wheel_r=0.2, support=True)
        _, parts = run(rig, 1, support=False)
        self.assertLess(float(parts["airborne"].max()), 1e-6)

    def test_bounce_is_penalised(self):
        steady = Rig(2)
        s_total, _ = run(steady, 25, vx=0.3, wheel_l=0.3, wheel_r=0.3)
        osc = Rig(2)
        for i in range(25):
            osc.step(vx=0.3, wheel_l=0.3, wheel_r=0.3, vz=0.15 if i % 2 else -0.15)
        o_total, parts = osc.step(vx=0.3, wheel_l=0.3, wheel_r=0.3, vz=0.15)
        self.assertGreater(float(parts["bounce"].min()), 0.4)
        self.assertLess(float(o_total.max()), float(s_total.min()))

    def test_contact_chatter_is_penalised(self):
        rig = Rig(2)
        for i in range(45):
            rig.step(vx=0.2, wheel_l=0.2, wheel_r=0.2, support=bool(i % 2))
        _, parts = rig.step(vx=0.2, wheel_l=0.2, wheel_r=0.2, support=False)
        self.assertGreater(float(parts["chatter"].min()), 0.5)

    def test_stable_contact_has_no_chatter(self):
        rig = Rig(2)
        _, parts = run(rig, 40, vx=0.2, wheel_l=0.2, wheel_r=0.2, support=True)
        self.assertLess(float(parts["chatter"].max()), 1e-6)


class TestBodyAndCameraShake(unittest.TestCase):
    def test_wobble_is_penalised(self):
        rig = Rig(2)
        for i in range(20):
            rig.step(vx=0.3, wheel_l=0.3, wheel_r=0.3, roll_rate=1.0 if i % 2 else -1.0)
        _, parts = rig.step(vx=0.3, wheel_l=0.3, wheel_r=0.3, roll_rate=-1.0)
        self.assertGreater(float(parts["shake"].min()), 0.5)

    def test_steady_lean_and_turn_are_allowed(self):
        rig = Rig(2)
        _, parts = run(rig, 25, vx=0.3, wheel_l=0.3, wheel_r=0.3,
                       roll_rate=0.5, pitch_rate=0.2, yaw_rate=1.0)
        self.assertLess(float(parts["shake"].max()), 0.05)

    def test_yaw_oscillation_is_not_body_shake(self):
        rig = Rig(2)
        for i in range(20):
            rig.step(vx=0.2, wheel_l=0.2, wheel_r=0.2, yaw_rate=2.0 if i % 2 else -2.0)
        _, parts = rig.step(vx=0.2, wheel_l=0.2, wheel_r=0.2, yaw_rate=2.0)
        self.assertLess(float(parts["shake"].max()), 1e-6)

    def test_camera_jitter_is_penalised(self):
        rig = Rig(2)
        for i in range(20):
            rig.step(vx=0.3, wheel_l=0.3, wheel_r=0.3, head_speed=2.0 if i % 2 else -2.0)
        _, parts = rig.step(vx=0.3, wheel_l=0.3, wheel_r=0.3, head_speed=-2.0)
        self.assertGreater(float(parts["camera"].min()), 0.5)

    def test_still_head_has_no_camera_term(self):
        rig = Rig(2)
        _, parts = run(rig, 20, vx=0.3, wheel_l=0.3, wheel_r=0.3, head_speed=0.0)
        self.assertLess(float(parts["camera"].max()), 1e-6)


class TestFallenAndState(unittest.TestCase):
    def test_fallen_scores_exactly_zero(self):
        rig = Rig(2)
        run(rig, 10, vx=0.3, wheel_l=0.3, wheel_r=0.3, speed_ref=0.3)
        total, parts = run(rig, 1, fallen=torch.tensor([True, False]))
        self.assertEqual(float(total[0]), 0.0)
        self.assertEqual(float(parts["glide"][0]), 0.0)
        self.assertEqual(float(parts["fallen"][0]), 1.0)
        self.assertGreater(float(parts["glide"][1]), 0.0)

    def test_inverted_robot_scores_zero(self):
        rig = Rig(2)
        total, _ = run(rig, 10, vx=0.3, wheel_l=0.3, wheel_r=0.3, up=0.2)
        self.assertTrue(torch.equal(total, torch.zeros(2)))

    def test_local_reset_isolated(self):
        rig = Rig(2)
        run(rig, 10, vx=torch.tensor([0.2, 0.3]),
            wheel_l=torch.tensor([0.2, 0.3]), wheel_r=torch.tensor([0.2, 0.3]),
            vz=torch.tensor([0.1, -0.1]))
        state = rig.state
        before = state["ema_vz"][1].clone()
        rig.env.episode_length_buf[0] = 0
        rig.env.common_step_counter += 1
        gait.gait_breakdown(rig.env, rig.batch)
        self.assertEqual(int(state["age"][0]), 0)
        torch.testing.assert_close(state["ema_vz"][1], before)
        self.assertAlmostEqual(float(state["ema_vz"][0]), 0.1, places=6)

    def test_repeat_call_does_not_advance_state(self):
        rig = Rig(2)
        run(rig, 8, vx=0.3, wheel_l=0.3, wheel_r=0.3)
        state = rig.state
        before = state["chatter_time"].clone()
        first = gait.gait_breakdown(rig.env, rig.batch)
        second = gait.gait_breakdown(rig.env, rig.batch)
        torch.testing.assert_close(first["glide"], second["glide"])
        torch.testing.assert_close(state["chatter_time"], before)

    def test_reset_state_drops_filters(self):
        rig = Rig(2)
        run(rig, 5, vx=0.2, wheel_l=0.2, wheel_r=0.2)
        self.assertTrue(hasattr(rig.env, gait.STATE_ATTR))
        gait.reset_state(rig.env)
        self.assertFalse(hasattr(rig.env, gait.STATE_ATTR))

    def test_nan_inputs_stay_finite(self):
        rig = Rig(2)
        nan = float("nan")
        total, parts = run(rig, 5, vx=nan, vy=nan, wheel_l=nan, wheel_r=nan,
                           leg_speed=nan, head_speed=nan, roll_rate=nan,
                           pitch_rate=nan, vz=nan, z=nan)
        self.assertTrue(torch.isfinite(total).all())
        for name, value in parts.items():
            self.assertTrue(torch.isfinite(value).all(), name)


class TestFallbacks(unittest.TestCase):
    def test_without_contact_sensor_stays_finite(self):
        rig = Rig(2, sensor=False)
        total, parts = run(rig, 20, vx=0.3, wheel_l=0.3, wheel_r=0.3)
        self.assertTrue(torch.isfinite(total).all())
        self.assertLess(float(parts["airborne"].max()), 1e-6)

    def test_without_contact_sensor_detects_jump(self):
        rig = Rig(2, sensor=False)
        run(rig, 20, vx=0.2, wheel_l=0.2, wheel_r=0.2, z=0.13)
        _, parts = run(rig, 30, vx=0.2, wheel_l=0.2, wheel_r=0.2, z=0.20)
        self.assertGreater(float(parts["airborne"].min()), 0.3)

    def test_missing_joint_velocity_does_not_punish_motion(self):
        rig = Rig(2)
        rig.no_joint_vel = True
        rig.data.joint_vel = None
        total, parts = run(rig, 8, vx=0.3, speed_ref=0.3)
        self.assertTrue(torch.isfinite(total).all())
        self.assertLess(float(parts["slip"].max()), 1e-6)
        self.assertGreater(float(parts["glide"].min()), 0.7)


class TestRealBatch(unittest.TestCase):
    def test_accepts_the_repo_batch_dataclass(self):
        try:
            import rewards as real_rewards
        except Exception as error:                       # pragma: no cover
            self.skipTest(f"rewards.py not importable: {error}")
        n = 2
        z = torch.zeros(n)
        batch = real_rewards.Batch(
            up=z + 1.0, vx=z + 0.3, vy=z, speed_ref=z + 0.3,
            error=z, prev_error=z, yaw_rate=z, yaw_ref_rate=z,
            action_delta=torch.zeros(n, 14), offset=z, coast_path=z,
            coast_budget=z, brake=z.bool(), track=z.bool(),
            discontinuity=z.bool(), fallen=z.bool(),
        )
        rig = Rig(n)
        run(rig, 8, vx=0.3, wheel_l=0.3, wheel_r=0.3, speed_ref=0.3)
        gait.reset_state(rig.env)          # force a read of the real Batch
        total = gait.gait_reward(rig.env, batch)
        self.assertEqual(tuple(total.shape), (n,))
        self.assertTrue(torch.isfinite(total).all())
        self.assertGreater(float(total.min()), 0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
