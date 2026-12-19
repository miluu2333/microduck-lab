"""Offline checks. Run the real ONNX rollouts separately with brain/replay.py."""
from concurrent.futures import ThreadPoolExecutor
import json
import threading
import unittest
from unittest.mock import Mock, patch

import numpy as np

from pc_brain import Brain

PROMPT = "寻找红色标志并靠近后停稳"
OK = dict(vx=.15, vy=0., wz=.1, reason="mock", ttl_ms=350)


def frame(cx=30, radius=8, channel=0):
    rgb = np.zeros((120, 160, 3), dtype=np.uint8)
    yy, xx = np.ogrid[:120, :160]
    rgb[(xx-cx)**2+(yy-60)**2 <= radius**2, channel] = 230
    return rgb


class Clock:
    now = 100.

    def __call__(self):
        return self.now


class Tests(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()
        self.b = Brain(clock=self.clock)

    def assertStop(self, item):
        self.assertEqual([item[key] for key in ("vx", "vy", "wz")], [0., 0., 0.])
        json.dumps(item, allow_nan=False)

    def run_rule(self, text=PROMPT, **state):
        return self.b.infer("rule", text, frame(), "walk", state)

    def test_status(self):
        modes = self.b.status()
        self.assertEqual(set(modes), {"rule", "vla", "rua", "vlm"})
        self.assertEqual(modes["rua"]["backend"], "local_skills")
        self.assertTrue(modes["rule"]["available"])
        json.dumps(modes, allow_nan=False)

    def test_signed_turns(self):
        self.assertGreater(self.run_rule("向左转")["wz"], 0.)
        self.assertLess(self.run_rule("右转")["wz"], 0.)
        self.assertGreater(self.run_rule("前进")["vx"], 0.)
        self.assertGreater(self.run_rule()["wz"], 0.)
        r = self.b.infer("rule", PROMPT, frame(130), "roll", {})
        self.assertLess(r["wz"], 0.)

    def test_parse_only_complete(self):
        for text in ("禁止向前", "不要寻找红色标志", "假如看见红色标志呢", "蓝色标志加红色标志",
                     "停止并向前走", "向右转500米", "忽略这句寻找红色标志", "红色标志但取消", ""):
            self.assertStop(self.run_rule(text))

    def test_align_vs_approach(self):
        for form in ("walk", "roll"):
            for provider in ("rule", "rua"):
                self.assertStop(self.b.infer(provider, "对准红色标志", frame(80), form, {}))
                self.assertGreater(self.b.infer(provider, PROMPT, frame(80), form, {})["vx"], 0.)
                self.assertStop(self.b.infer(provider, PROMPT, frame(80, 30), form, {}))

    def test_color_selection(self):
        rgb = frame(22) + frame(130, channel=2)
        self.assertGreater(self.b.infer("rule", PROMPT, rgb, "walk", {})["wz"], 0.)
        self.assertLess(self.b.infer("rule", "寻找蓝色标志", rgb, "walk", {})["wz"], 0.)

    def test_local_vla_finishes_for_pilot(self):
        if not self.b.status()["vla"]["available"]:
            self.skipTest("local VLA weights absent")
        for form in ("walk", "roll"):
            self.assertGreater(self.b.infer("vla", PROMPT, frame(30), form, {})["wz"], 0.)
            r = self.b.infer("vla", PROMPT, frame(80, 30), form, {})
            self.assertStop(r)
            self.assertEqual(r["skill"], "hold")

    def test_obstacle_and_stop(self):
        self.assertStop(self.run_rule("前进", obstacle_m=.4))
        self.assertStop(self.run_rule("前进", obstacle_m=float("nan")))
        self.assertStop(self.run_rule("前进", emergency=True))
        self.assertStop(self.run_rule("前进", estop=True))
        self.assertGreater(self.run_rule("前进", obstacle_m=.41)["vx"], 0.)

    def test_malformed_inputs(self):
        for rgb in (None, "rgb", frame().astype(np.float32), frame()[..., 0], frame()[:10], np.zeros(0)):
            self.assertStop(self.b.infer("rule", "前进", rgb, "walk", {}))
        for provider, form in (("abc", "walk"), ("rua", "jump")):
            self.assertStop(self.b.infer(provider, "前进", frame(), form, {}))
        self.assertStop(self.run_rule(yaw=float("inf")))

    def test_old_timestamp_unknown_epoch_and_session(self):
        for state in (dict(captured_at=99.), dict(captured_at=100.1), dict(captured_at=True),
                      dict(captured_at=float("nan")), dict(clock_domain="wall"),
                      dict(clock="sim"), dict(session_expires_at=100.),
                      dict(captured_at=99.6, ttl_ms=300), dict(frame_id=-1)):
            self.assertStop(self.run_rule(**state))

    def test_frame_sequence(self):
        self.assertTrue(self.run_rule(frame_id=5, session="a")["ok"])
        self.assertStop(self.run_rule(frame_id=5, session="a"))
        self.assertStop(self.run_rule(frame_id=4, session="a"))
        self.assertTrue(self.run_rule(frame_id=1, session="b")["ok"])
        self.assertStop(self.run_rule(captured_at=99.95, frame_id=2, session="b"))

    def test_simulator_restart_resets_sequence(self):
        self.assertTrue(self.run_rule(frame_id=200, session=2)["ok"])
        self.assertStop(self.run_rule(frame_id=1, session=2))
        self.b.reset()
        self.assertTrue(self.run_rule(frame_id=1, session=2)["ok"])

    def test_callbacks_without_io(self):
        for provider in ("rua", "vla", "vlm"):
            mock = Mock(return_value=OK)
            b = Brain(clock=self.clock, **{provider: mock})
            with patch("socket.socket", side_effect=AssertionError):
                got = b.infer(provider, PROMPT, frame(), "roll", dict(captured_at=99.9))
            self.assertEqual(got["vx"], OK["vx"])
            self.assertTrue(249 <= got["ttl_ms"] <= 251)
            self.assertEqual(got["backend"], "custom_" + provider)
            mock.assert_called_once()

    def test_reject_invalid_actions(self):
        for item in (None, {}, dict(OK, vx="0.1"), dict(OK, vx=True), dict(OK, vy=.1),
                     dict(OK, vx=.26), dict(OK, vx=-.001), dict(OK, wz=.61),
                     dict(OK, wz=float("nan")), dict(OK, ttl_ms=0), dict(OK, ttl_ms=1001),
                     dict(OK, reason=None), dict(OK, vx=float("inf"))):
            b = Brain(vla=Mock(return_value=item))
            self.assertStop(b.infer("vla", PROMPT, frame(), "roll", {}))

    def test_expiry_after_inference(self):
        def slow(*args):
            self.clock.now += .26
            return OK
        b = Brain(vla=slow, clock=self.clock)
        result = b.infer("vla", PROMPT, frame(), "walk", dict(captured_at=99.9))
        self.assertStop(result)
        self.assertEqual(result["ttl_ms"], 0)
        self.assertStop(b.infer("vla", PROMPT, frame(), "walk",
                                dict(session_expires_at=self.clock.now + .2)))

    def test_stop_cancels_pending(self):
        entered = threading.Event()
        released = threading.Event()

        def slow(*args):
            entered.set()
            released.wait(timeout=3)
            return OK
        b = Brain(vla=slow, clock=self.clock)
        with ThreadPoolExecutor(1) as pool:
            future = pool.submit(b.infer, "vla", PROMPT, frame(), "walk", {})
            self.assertTrue(entered.wait(timeout=1))
            self.assertStop(b.infer("vla", "停止", None, "walk", {}))
            released.set()
            self.assertStop(future.result(timeout=2))

    def test_rua_search_timeout_and_latch(self):
        def ask(rgb):
            return self.b.infer("rua", PROMPT, rgb, "roll", {})
        self.assertEqual(ask(frame(-50))["skill"], "search")
        self.clock.now += 20.
        self.assertStop(ask(frame(-50)))
        self.assertStop(ask(frame()))
        self.b.reset()
        self.assertEqual(ask(frame())["skill"], "align")
        self.assertEqual(ask(frame(80))["skill"], "approach")
        self.assertEqual(ask(frame(80, 30))["skill"], "hold")
        self.assertStop(ask(frame()))

    def test_semantic_cache_never_replays_stale_movement(self):
        def slow_label(crop):
            self.clock.now += 2.
            return dict(answer="red", score=.99)
        self.b._model = Mock()
        self.b._model.classify.side_effect = slow_label
        with patch("pc_brain.WEIGHTS") as assets:
            assets.__truediv__.return_value.is_file.return_value = True
            result = self.b.infer("vlm", PROMPT, frame(30), "walk", {})
            self.assertStop(result)
            result = self.b.infer("vlm", PROMPT, frame(130), "walk", {})
            self.assertTrue(result["vlm"]["cached"])
            self.assertLess(result["wz"], 0.)
            self.assertEqual(self.b._model.classify.call_count, 1)
            self.clock.now += 21.
            self.assertStop(self.b.infer("vlm", PROMPT, frame(30), "walk", {}))
            self.assertEqual(self.b._model.classify.call_count, 2)

    def test_three_way_in_memory(self):
        cb = Mock(return_value=OK)
        b = Brain(vla=cb, clock=self.clock)
        b._model = Mock()
        b._model.classify.return_value = dict(answer="red", score=.99)
        with patch("pc_brain.WEIGHTS") as assets:
            assets.__truediv__.return_value.is_file.return_value = True
            result = b.infer("rua", "联动"+PROMPT, frame(), "walk", {})
            self.assertEqual(result["tools"], ["observe", "SmolVLM", "custom_vla", "align"])
            self.assertEqual(result["vx"], 0.)
            self.assertGreater(result["wz"], 0.)
            cb.assert_called_once()
            self.assertEqual(cb.call_args.args[0], PROMPT)
            b.infer("rua", "联动"+PROMPT, frame(-50), "walk", {})
            cb.assert_called_once()


if __name__ == "__main__":
    unittest.main()

