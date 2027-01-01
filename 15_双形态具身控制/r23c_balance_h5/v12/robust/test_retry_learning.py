"""Synthetic activation/update checks. Physical branch parity is checked per training draw."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .active_policy import SHAPE, digest, parameters
from .hip_head import setting
from .quiet_fit import scenario
from .rescue_policy import RescueHead, gate
from .retry_audit import ARMS, OFFSETS, review
from .retry_audit import test_case as draw_from_group
from .retry_fit import FRESH, params, schedule, step, verify
from .retry_replay import arm, copy_head, signal


class RetryLearningTest(unittest.TestCase):
    def test_copy_reset_isolates_mutable_head_state(self):
        session = object()
        head = RescueHead(np.zeros(SHAPE), setting("lead", 0.76), gate(min_attempt=2))
        head.session = session
        head.commands.append(np.zeros(4))
        snap = copy_head(session, head)
        restored = copy_head(session, snap)
        self.assertIs(restored.assist.xp, np)
        self.assertIs(restored.session, session)
        restored.commands[0][0] = restored.assist.bias[0, 0] = restored.state[0] = 1.0
        for prev in (head, snap):
            self.assertEqual(prev.assist.bias[0, 0], 0.0)
            self.assertEqual(prev.commands[0][0], 0.0)
            self.assertEqual(prev.state[0], 0.0)
        with self.assertRaises(ValueError):
            copy_head(object(), head)

    def test_independent_draws_and_conservative_review(self):
        rows = []
        for name in OFFSETS:
            p, cfg = draw_from_group(name, 0)
            self.assertEqual(p.split, "dev")
            if name == "steep_delay":
                self.assertGreater(cfg["slope_deg"], 4.5)
                self.assertIn(cfg["dynamics"]["delay"], (3, 4, 5))
            ref = dict(
                case=p.block,
                pair=name,
                seed=p.seed,
                draw=cfg,
                initial_tilt_deg=120,
                hold_start_s=None,
                lost_after_hold=False,
                neck_outside_R23C=False,
                head_overrun_deg=0,
                head_peak_N=15,
                head_contact_s=0.4,
                stable_frac=0.0,
                assisted_frames=0,
                added_max_deg=[0.0] * 4,
                back=0.5,
                lift_change=None,
                turn_change=None,
                support={"stable_on_both": False},
                passed=False,
                strict=False,
                final_hold=False,
            )
            ref["return"] = 0.0
            row = dict(group=name, index=0, **{arm: dict(ref) for arm in ARMS})
            rows.append(row)
        self.assertIn("no_additional_recovery", review(rows, 1)["more_blockers"])
        rows[0]["more"].update(
            passed=True, strict=True, hold_start_s=2.0, final_hold=True
        )
        self.assertEqual(review(rows, 1)["more_blockers"], [])
        rows[1]["more"].update(head_overrun_deg=0.02)
        self.assertTrue(review(rows, 1)["more_blockers"])
        rows[1]["more"]["case"] -= 1
        with self.assertRaisesRegex(ValueError, "unmatched"):
            review(rows, 1)

    def test_snapshot_precedes_first_eligible_bow(self):
        for timing in ("lead", "sync", "lag"):
            policy = RescueHead(
                np.zeros(SHAPE), setting(timing, 0.76), gate(min_attempt=2)
            )
            mem = np.zeros((1, 36))
            obs = np.zeros(34, dtype=np.float32)
            raw = np.zeros(14)
            hits = []
            for i in range(80):
                phase = 7 if i % 40 < 35 else 2
                mem[0, :2] = [phase, i % 40 + 1]
                mem[0, 4] = 1 + i // 40
                obs[3:6] = [-1, 0, 0]
                speed = -3.0 if i % 40 >= 12 else 0.0
                obs[22], obs[31] = speed, -speed
                raw[2] = 1.35 if i % 40 < 12 else 0.90
                raw[11] = -raw[2]
                raw[6] = 0.25
                if arm(policy, raw, obs[3:6], speed, mem):
                    hits.append(i)
                policy.sample(obs, raw, phase, mem)
            self.assertEqual(hits, [40 if timing == "lead" else 52])
            self.assertEqual(policy.bows, [hits[0] + (4 if timing == "lag" else 0)])

    def test_draws_are_unique_and_mirrored(self):
        self.assertEqual(set(schedule([4, 12], 2, 8)), {4, 12, FRESH, FRESH + 1})
        with self.assertRaises(ValueError):
            schedule([4, 4], 1, 123)
        w = np.ones(SHAPE) * 0.3
        for pos, neg in params(w, 2, 71, 2):
            np.testing.assert_allclose(pos + neg, 2 * w)
            self.assertGreater(np.linalg.norm(pos - neg), 0.0)

    def test_update_replay_and_detection_of_tampering(self):
        from common import save

        w = np.zeros(SHAPE)
        meta = dict(order=[19], seed=7)
        p, draw = scenario("rise", 19)
        s = dict(
            block=19,
            generation=0,
            eligible=True,
            n=105,
            frame=222,
            proof="a1" * 32,
            seed=p.seed,
            pair="one",
            initial=digest(w),
            origin="retries",
            parent=dict(seed=p.seed, pair="one", draw=draw, case=19, events=[55, 222]),
            pairs=[
                [dict(policy=digest(x), reward=3.0 - j) for j, x in enumerate(pair)]
                for pair in params(w, 0, 19, meta["seed"])
            ],
        )
        new, log = step(w, [s], 0, meta["seed"])
        doc = dict(**meta, status="complete", episodes=[s], history=[log])
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            save(folder / "rise_0001.json", parameters("rise", new))
            result, batch, n = verify(meta, w, doc, folder, final=True)
            self.assertEqual(n, 1)
            self.assertFalse(batch)
            np.testing.assert_array_equal(new, result)
            s["pairs"][0][0]["policy"] = "wrong"
            with self.assertRaisesRegex(ValueError, "wrong perturbation"):
                verify(meta, w, doc, folder, final=True)

    def test_pitching_fast_without_support_cannot_beat_a_stable_recovery(self):
        v = np.zeros(100)
        q = np.zeros((100, 4))
        label = dict(
            hold_start_s=0.8,
            final_hold=True,
            lost_after_hold=False,
            stable_frac=0.6,
            max_measured_limit_overrun_rad=0,
            command_clip_fraction=0,
            last_tilt_deg=2.0,
        )
        tr = dict(tilt=v, omega=v, left=v + 2, right=v + 2, nonfoot=v)
        good = signal(label, tr, q, v, 0)
        bad = signal(
            dict(label, hold_start_s=None, final_hold=False, stable_frac=0),
            dict(tr, omega=v + 4, nonfoot=v + 2),
            q,
            v + 25,
            0.04,
        )
        self.assertGreater(good["reward"], bad["reward"] + 4)


if __name__ == "__main__":
    unittest.main()
