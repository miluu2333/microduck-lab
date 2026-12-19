"""Tests for the Unity track module.

Part A runs everywhere numpy does: it loads the real ``unity_track0_lap.npz``
and checks the geometry, the height field, the projection/cross-track sign, the
local-progress accounting, the curriculum, the segment/lap spawn plan, the
terrain-relative fall test and the raster camera.  Part B needs the mjlab
training environment and is skipped when it is not importable.

Run from this directory::

    python -m unittest test_unity -v
"""
from __future__ import annotations

import math
import os
import sys
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
for extra in (HERE, HERE.parents[1]):          # this dir, then rl_v1 (rewards/roller_env)
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

import unity  # noqa: E402

REQUESTED_LAP = os.environ.get(unity.LAP_ENV_VAR)
try:
    LAP = unity.load_lap(REQUESTED_LAP)
    LAP_ERROR = ""
except Exception as error:                                # pragma: no cover
    if REQUESTED_LAP:
        # A requested asset that cannot be loaded must fail the run instead of
        # skipping every track test behind a green "skipped" line.
        raise
    LAP = None
    LAP_ERROR = f"{type(error).__name__}: {error}"

needs_lap = unittest.skipIf(LAP is None, f"Unity lap asset unavailable: {LAP_ERROR}")


# ------------------------------------------------------------------ part A ----
@needs_lap
class TestAsset(unittest.TestCase):
    def test_contract(self):
        self.assertEqual(LAP.step, 0.01)
        self.assertEqual(LAP.road.shape, LAP.height.shape)
        self.assertEqual(LAP.road.ndim, 2)
        self.assertEqual(LAP.origin.shape, (2,))
        self.assertGreater(len(LAP.route), 1000, "route should be dense (~49 m at 1 cm)")
        self.assertEqual(len(LAP.checkpoint_indices), 28)
        self.assertGreater(LAP.lap_length, 45.0)
        self.assertLess(LAP.lap_length, 55.0)
        gap = float(np.linalg.norm(LAP.route[0, :2] - LAP.route[-1, :2]))
        self.assertLess(gap, 0.05, "route must be a closed loop without a duplicated point")
        self.assertTrue(np.all(np.diff(LAP.checkpoint_indices) > 0))
        self.assertFalse(math.isnan(LAP.route_clearance))
        if math.isfinite(LAP.route_clearance):
            self.assertGreater(LAP.route_clearance, 0.03)

    def test_geometry_is_finite(self):
        self.assertEqual(len(LAP.ds), len(LAP.route))
        self.assertTrue(np.all(LAP.ds > 0.0))
        self.assertTrue(np.all(np.diff(LAP.s) > 0.0))
        self.assertAlmostEqual(float(LAP.s[-1] + LAP.ds[-1]), LAP.lap_length, places=4)
        norms = np.linalg.norm(LAP.tangent, axis=1)
        np.testing.assert_allclose(norms, 1.0, atol=1e-9)
        np.testing.assert_allclose(LAP.yaw_ref, np.arctan2(LAP.tangent[:, 1],
                                                          LAP.tangent[:, 0]), atol=1e-12)
        self.assertTrue(np.all(np.isfinite(LAP.kappa)))
        self.assertTrue(np.all(np.isfinite(LAP.grade)))
        self.assertTrue(np.all(np.isfinite(LAP.speed_limit)))
        self.assertGreater(float(np.abs(LAP.grade).max()), 0.10, "the ramp must show up")

    def test_height_field_and_ramp(self):
        surface, inside = LAP.height_at(LAP.route[:, 0], LAP.route[:, 1])
        self.assertTrue(np.all(inside), "route points must be inside the raster")
        error = np.abs(surface - LAP.route[:, 2])
        self.assertLess(float(error.max()), 0.02,
                        "route z must match the sampled terrain height (1 cm raster)")
        self.assertGreater(float(LAP.height.max()), 0.10, "ramp height missing")
        self.assertAlmostEqual(float(LAP.height.min()), 0.001, places=4)
        ramp = int(np.argmax(LAP.height))
        j, i = np.unravel_index(ramp, LAP.height.shape)
        x = LAP.origin[0] + i * LAP.step
        y = LAP.origin[1] + j * LAP.step
        height, _ = LAP.height_at(x, y)
        self.assertGreater(float(np.ravel(height)[0]), 0.10)
        off, inside_off = LAP.height_at(x + 40.0, y + 40.0)
        self.assertFalse(bool(inside_off.all()))
        self.assertGreaterEqual(float(np.ravel(off)[0]), 0.0)

    def test_speed_profile_bounds_and_shapes(self):
        limit = LAP.speed_limit
        self.assertEqual(limit.shape, LAP.kappa.shape)
        self.assertTrue(np.all(np.isfinite(limit)))
        self.assertTrue(np.all(limit >= 0.0))
        self.assertTrue(np.all(limit <= unity.MAX_SPEED + 1e-9))
        curvature_cap = np.sqrt(unity.A_LAT_MAX / np.maximum(np.abs(LAP.kappa), 1e-3))
        # Round-2 regression: V_MIN used to lift the profile above the curvature
        # cap.  The geometric profile is a hard cap and must never exceed it.
        self.assertTrue(np.all(limit <= np.minimum(curvature_cap, unity.MAX_SPEED) + 1e-9))
        tight = curvature_cap < unity.V_MIN
        if bool(tight.any()):
            self.assertTrue(np.all(limit[tight] < unity.V_MIN),
                            "V_MIN must not floor a corner below its curvature cap")
            self.assertLess(float(limit.min()), unity.V_MIN)
        self.assertGreater(float(limit.max()), 1.8, "a 49 m lap must have a fast section")
        self.assertLess(float(np.median(limit)), unity.MAX_SPEED + 1e-9)

    def test_projection_round_trip(self):
        for index in range(0, len(LAP.route), max(len(LAP.route) // 17, 1)):
            x, y = LAP.route[index, :2]
            found = LAP.project(float(x), float(y), hint=index)
            self.assertAlmostEqual(found.mileage, LAP.s[index], delta=0.03)
            self.assertLess(abs(found.offset), 0.01)
            self.assertLess(found.distance, 0.01)
            offset = (found.index - index + len(LAP.route) // 2) % len(LAP.route) \
                - len(LAP.route) // 2
            self.assertLessEqual(abs(offset), 2, "local search jumped to another part of the lap")

    def test_cross_track_sign_and_progress(self):
        index = min(137, len(LAP.route) - 1)
        x, y = LAP.route[index, :2]
        tangent = LAP.tangent[index]
        left = np.array([-tangent[1], tangent[0]])
        plus = LAP.project(float(x + 0.05 * left[0]), float(y + 0.05 * left[1]),
                           hint=index)
        minus = LAP.project(float(x - 0.05 * left[0]), float(y - 0.05 * left[1]),
                            hint=index)
        self.assertAlmostEqual(plus.offset, 0.05, delta=0.025)
        self.assertAlmostEqual(minus.offset, -0.05, delta=0.025)
        ahead = LAP.project(float(x + 0.02 * tangent[0]), float(y + 0.02 * tangent[1]),
                            hint=index)
        delta = (ahead.mileage - LAP.s[index] + 0.5 * LAP.lap_length) % LAP.lap_length \
            - 0.5 * LAP.lap_length
        self.assertAlmostEqual(delta, 0.02, delta=0.02)

    def test_segments(self):
        self.assertEqual(len(LAP.segments), len(LAP.checkpoint_indices))
        self.assertEqual(LAP.labels.shape, (len(LAP.route),))
        self.assertTrue(np.all((LAP.labels >= 0) & (LAP.labels < len(unity.SEGMENT_LABELS))))
        total = 0.0
        for segment in LAP.segments:
            self.assertIn(segment.label, unity.SEGMENT_LABELS)
            self.assertGreater(segment.min_speed, 0.0)
            self.assertLess(segment.min_speed, unity.MAX_SPEED + 1e-9)
            total += segment.length
        self.assertAlmostEqual(total, LAP.lap_length, delta=0.10 * LAP.lap_length)
        labels = {segment.label for segment in LAP.segments}
        self.assertTrue(any(label.startswith("ramp") for label in labels),
                        f"ramp segments expected, got {labels}")
        self.assertTrue(labels - {"ramp_up", "ramp_down"}, "flat/arc segments expected")
        for segment in LAP.segments:
            self.assertIs(LAP.segment_at(segment.start), segment)

    def test_vision_renderer_and_detector(self):
        detect = unity._detector()
        if detect is None:
            self.skipTest("wide_track_vision.py not available")
        straight = [int(i) for i in np.argsort(np.abs(LAP.kappa))
                    if abs(float(LAP.grade[i])) < 0.02][:40]
        self.assertTrue(straight, "no straight route point found")
        reference = None
        index = None
        for candidate in straight[::10]:
            x, y = LAP.route[candidate, :2]
            frame = unity.render_road_image(LAP, float(x), float(y),
                                            float(LAP.route[candidate, 2]),
                                            float(LAP.yaw_ref[candidate]))
            self.assertEqual(frame.size, unity.CAMERA_WIDTH * unity.CAMERA_HEIGHT_PX)
            reading = detect(frame.tobytes(), unity.CAMERA_WIDTH, unity.CAMERA_HEIGHT_PX)
            if reading is not None:
                reference, index = reading, candidate
                break
        if reference is None:
            self.skipTest("detector did not lock on any of the sampled straight frames")
        self.assertLess(abs(reference.error_px), 40.0,
                        "the lane centre should be near the image centre")

        x, y = LAP.route[index, :2]
        tangent = LAP.tangent[index]
        left = np.array([-tangent[1], tangent[0]])
        shifted = unity.render_road_image(
            LAP, float(x + 0.06 * left[0]), float(y + 0.06 * left[1]),
            float(LAP.route[index, 2]), float(LAP.yaw_ref[index]))
        other = detect(shifted.tobytes(), unity.CAMERA_WIDTH, unity.CAMERA_HEIGHT_PX)
        self.assertIsNotNone(other, "lane lost after a 6 cm lateral offset")
        self.assertGreater(other.error_px, reference.error_px,
                           "moving left must push the lane right in the image")
        self.assertLess(unity.camera_error(other.error_px), 0.0,
                        "a lane to the right is a negative (steer right) heading error")

    def test_report_is_json_ready(self):
        report = LAP.describe()
        self.assertIn("lap_length_m", report)
        self.assertIn("segments", report)
        for key, value in report.items():
            if isinstance(value, float):
                self.assertTrue(math.isfinite(value), key)


class TestAssetPath(unittest.TestCase):
    @needs_lap
    def test_loaded_file_is_the_requested_original(self):
        path = Path(LAP.path)
        self.assertEqual(path.name, unity.LAP_FILENAME)
        self.assertTrue(path.is_file())
        if REQUESTED_LAP:
            # A relative request may be resolved against rl_v1 / the asset root
            # instead of the cwd, but it must still decide the loaded file.
            variants = {candidate.resolve() for candidate in
                        unity._path_variants(REQUESTED_LAP) if candidate.is_file()}
            self.assertIn(path, variants,
                          "MICRODUCK_UNITY_LAP must be the file that gets loaded")

    def test_asset_root_is_not_roller_track(self):
        self.assertNotEqual(unity.APP_ROOT, unity.RL_V1.parent,
                            "APP_ROOT used to be one level up (roller_track)")
        asset = unity.APP_ROOT / unity.LAP_DIRNAME / unity.LAP_FILENAME
        self.assertTrue(asset.is_file(), f"original Unity asset missing: {asset}")


class TestLapResolution(unittest.TestCase):
    def test_handoff_relative_path_resolves(self):
        found = unity.find_lap_path("../../unity_track/unity_track0_lap.npz")
        self.assertTrue(found.is_file())
        self.assertEqual(found.name, unity.LAP_FILENAME)

    def test_missing_requested_file_raises(self):
        with self.assertRaises(FileNotFoundError):
            unity.find_lap_path("no-such-lap-asset.npz")

    def test_wrong_npz_is_rejected(self):
        geometry = unity.APP_ROOT / unity.LAP_DIRNAME / "unity_track0_geometry.npz"
        if not geometry.is_file():
            self.skipTest("geometry asset not available")
        with self.assertRaises(ValueError):
            unity.load_lap(geometry, use_cache=False)


@needs_lap
class TestCurriculum(unittest.TestCase):
    def test_monotone_and_bounded(self):
        previous = -1.0
        stages = []
        for step in (0, 1, 500_000, 1_000_000, 2_000_000, 3_000_000,
                     unity.FULL_STEPS, 2 * unity.FULL_STEPS):
            state = unity.curriculum(step)
            self.assertGreaterEqual(state.ceiling, previous - 1e-9)
            self.assertLessEqual(state.ceiling, unity.MAX_SPEED + 1e-9)
            previous = state.ceiling
            stages.append(state.stage)
        self.assertEqual(stages[0], "flat")
        self.assertEqual(stages[-1], "fast")
        self.assertLess(unity.curriculum(0).ceiling, unity.TARGET_LAP_SPEED)
        self.assertGreaterEqual(unity.curriculum(unity.FULL_STEPS).ceiling,
                                unity.TARGET_LAP_SPEED)
        self.assertFalse(unity.curriculum(0).full_lap)
        self.assertTrue(unity.curriculum(unity.FULL_STEPS).full_lap)

    def test_flat_stage_has_no_ramp(self):
        early = unity.curriculum(0)
        self.assertFalse(any(label.startswith("ramp") for label in early.allowed_labels))
        late = unity.curriculum(unity.FULL_STEPS)
        self.assertTrue(any(label.startswith("ramp") for label in late.allowed_labels))


@needs_lap
class TestSpawnPlan(unittest.TestCase):
    def test_deterministic_and_bounded(self):
        state = unity.curriculum(0)
        first, targets = unity.spawn_plan(LAP, state, 32, 0)
        again, targets_again = unity.spawn_plan(LAP, state, 32, 0)
        np.testing.assert_array_equal(first, again)
        np.testing.assert_allclose(targets, targets_again)
        self.assertTrue(np.all(first >= 0) and np.all(first < len(LAP.route)))
        self.assertTrue(np.all(targets >= unity.V_MIN - 1e-9))
        self.assertTrue(np.all(targets <= state.ceiling + 1e-6))
        different, _ = unity.spawn_plan(LAP, state, 32, 1)
        self.assertFalse(np.array_equal(first, different), "the epoch must change the plan")

    def test_segment_coverage(self):
        state = unity.curriculum(unity.FULL_STEPS * 0.2)   # arcs stage
        indices, _ = unity.spawn_plan(LAP, state, 64, 0)
        spawned = {LAP.segment_at(int(index)).label for index in indices}
        self.assertEqual(spawned, set(state.allowed_labels) & {
            segment.label for segment in LAP.segments},
            "every allowed segment label should appear for 64 envs")

    def test_full_lap_coverage(self):
        state = unity.curriculum(unity.FULL_STEPS)
        indices = np.concatenate([unity.spawn_plan(LAP, state, 64, epoch)[0]
                                  for epoch in range(3)])
        reached = {int(LAP.segment_at(int(index)).index) for index in indices}
        self.assertGreaterEqual(len(reached), len(LAP.checkpoint_indices) - 1,
                                "the full-lap stage must cover the checkpoints")


class TestFallAndBounds(unittest.TestCase):
    def test_fall_mask_is_terrain_relative(self):
        healthy = unity.fall_mask(np.array([0.13, 0.13]), np.array([0.95, 0.9]))
        self.assertFalse(bool(healthy.any()))
        low = unity.fall_mask(np.array([0.05, 0.13]), np.array([0.95, 0.95]))
        np.testing.assert_array_equal(low, np.array([True, False]))
        tipped = unity.fall_mask(np.array([0.13, 0.13]), np.array([0.2, 0.95]))
        np.testing.assert_array_equal(tipped, np.array([True, False]))
        nan = unity.fall_mask(np.array([np.nan, 0.13]), np.array([0.95, 0.95]))
        np.testing.assert_array_equal(nan, np.array([True, False]))

    @needs_lap
    def test_on_track_mask(self):
        on = LAP.on_track(LAP.route[:, 0], LAP.route[:, 1])
        self.assertTrue(bool(on.all()), "the route must be inside the drivable lane")
        off = np.argwhere(~LAP.drivable)[0]
        x = LAP.origin[0] + off[1] * LAP.step
        y = LAP.origin[1] + off[0] * LAP.step
        self.assertFalse(bool(LAP.on_track(x, y)))
        self.assertFalse(bool(LAP.on_track(np.array([x + 10.0]), np.array([y]))[0]))


class TestVisionGate(unittest.TestCase):
    def test_truth_is_unreachable_in_vision_mode(self):
        estimate = np.array([0.12, -0.08])
        alive = np.array([0, 1])
        out = unity.observed_heading(0.5, estimate, alive, vision=True)
        np.testing.assert_allclose(out, estimate)
        dead = np.array([unity.VISION_LOST_LIMIT, 0])
        out = unity.observed_heading(0.5, estimate, dead, vision=True)
        np.testing.assert_allclose(out, np.array([0.0, -0.08]))
        # A dead detector must yield zero, never the true heading error.
        self.assertFalse(bool(np.any(np.isclose(out, 0.5))))
        with self.assertRaises(ValueError):
            unity.observed_heading(0.5, None, None, vision=True)
        np.testing.assert_allclose(
            unity.observed_heading(0.5, None, None, vision=False), 0.5)

    def test_gate_returns_alive_mask(self):
        gated, alive = unity.vision_gate(np.array([0.1, 0.2]), np.array([0, 3]))
        np.testing.assert_allclose(gated, np.array([0.1, 0.0]))
        np.testing.assert_array_equal(alive, np.array([True, False]))


class TestJsonAsset(unittest.TestCase):
    @needs_lap
    def test_metadata_agrees_with_the_lap(self):
        path = Path(LAP.path).with_suffix(".json")
        if not path.is_file():
            self.skipTest("sidecar json missing")
        import json
        meta = json.loads(path.read_text(encoding="utf-8"))
        self.assertAlmostEqual(meta["lap_length_m"], LAP.lap_length,
                               delta=0.02 * LAP.lap_length)
        self.assertAlmostEqual(meta["ramp_height_m"],
                               float(LAP.height.max() - LAP.height.min()), delta=0.02)


# ------------------------------------------------------------------ part B ----
try:
    import roller_env                                 # noqa: F401
    HAS_ENV = True
except Exception as error:                            # pragma: no cover
    HAS_ENV = False
    ENV_ERROR = f"{type(error).__name__}: {error}"


@unittest.skipUnless(HAS_ENV, f"mjlab environment unavailable: {globals().get('ENV_ERROR', '')}")
class TestEnvironment(unittest.TestCase):
    """Build the real roller env on the Unity height field (needs the training venv)."""

    N = 2

    @classmethod
    def setUpClass(cls):
        import roller_env
        import torch
        from mjlab.envs import ManagerBasedRlEnv

        cls.N = 2
        cfg = roller_env.make_cfg(play=True, stage="angle")
        cfg.scene.num_envs = cls.N
        cfg.seed = 17
        unity.apply_unity(cfg, play=True)
        cls.cfg = cfg
        cls.env = ManagerBasedRlEnv(cfg, device="cuda:0" if torch.cuda.is_available()
                                    else "cpu")
        cls.env.reset()
        cls.term = cls.env.command_manager.get_term("roller")

    @classmethod
    def tearDownClass(cls):
        cls.env.close()

    def test_height_field_exists(self):
        model = self.env.sim.mj_model
        import mujoco
        names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i) or ""
                 for i in range(model.ngeom)]
        self.assertTrue(any(name.split("/")[-1] == unity.H_FIELD_GEOM for name in names),
                        f"height field geom missing: {names[:8]}")
        planes = [i for i in range(model.ngeom)
                  if model.geom_type[i] == mujoco.mjtGeom.mjGEOM_PLANE]
        self.assertFalse(planes, f"the flat terrain plane must be gone, still: {planes}")

    def test_four_passive_wheels_and_friction(self):
        import mujoco
        model = self.env.sim.mj_model
        names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j) or ""
                 for j in range(model.njnt)]
        wheels = [name for name in names
                  if name.startswith("passive_") and name.endswith("wheel")]
        self.assertEqual(len(wheels), 4, wheels)
        geoms = unity.wheel_geom_ids(model)
        self.assertGreaterEqual(len(geoms), 4)
        mu = self.env.unity.friction
        friction = self.env.sim.model.geom_friction
        for env_id in range(self.N):
            for geom in geoms:
                self.assertAlmostEqual(float(friction[env_id, geom, 0]),
                                       float(mu[env_id]), places=6)

    def test_surface_matches_raster(self):
        check = unity.check_surface(self.env)
        print("[surface]", check)
        if check.get("ok") is None:
            self.skipTest(f"surface ray-cast unavailable: {check.get('reason')}")
        self.assertTrue(check["ok"], check)
        self.assertLessEqual(check["max_error"], unity.H_FIELD_SURFACE_TOL)

    def test_state_and_spawn_on_track(self):
        state = self.env.unity
        self.assertIsInstance(state, unity.UnityTrackState)
        command_cls = unity.command_classes()[1]
        self.assertIsInstance(self.term, command_cls)
        self.assertEqual(self.term.control_source(), "truth")
        on = state.on_track(state.route[state.spawn, :2])
        self.assertTrue(bool(on.all()), "spawn points must be on the visible lane")
        self.assertFalse(bool(unity.unity_fallen(self.env).any()),
                         "a fresh world must not count as fallen")

    def test_command_and_reward_contract(self):
        import torch
        zeros = torch.zeros((self.N, 14), device=self.env.device)
        for _ in range(10):
            self.env.step(zeros)
        command = self.env.command_manager.get_command("roller")
        self.assertEqual(tuple(command.shape), (self.N, 3))
        self.assertTrue(bool(torch.isfinite(command).all()))
        self.assertTrue(bool((command[:, 0] >= 0).all()))
        self.assertLessEqual(float(command[:, 0].max()), unity.DRIVE_RANGE + 1e-5)
        self.assertLessEqual(float(command[:, 2].abs().max()), 0.5 + 1e-5)
        self.assertTrue(bool(torch.isfinite(self.env.unity.mileage).all()))
        self.assertTrue(bool((self.env.unity.idx >= 0).all()))
        self.assertTrue(bool((self.env.unity.idx < len(self.env.unity.route)).all()))
        self.assertTrue(bool(torch.isfinite(self.term.reward(self.env)).all()))

    def test_local_reset_is_isolated(self):
        import torch
        state = self.env.unity
        before = state.mileage.clone()
        before_epoch = state.epoch
        reset = getattr(self.env, "_reset_idx", None)
        if reset is None:
            self.skipTest("no per-world reset entry point on this env")
        reset(torch.tensor([0], device=self.env.device))
        self.assertTrue(torch.equal(state.mileage[1:], before[1:]),
                        "resetting world 0 changed world 1's progress")
        self.assertGreater(state.epoch, before_epoch)


if __name__ == "__main__":
    unittest.main(verbosity=2)
