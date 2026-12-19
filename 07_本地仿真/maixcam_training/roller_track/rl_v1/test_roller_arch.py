"""CPU-only tests for the ``ROLLER_ARCH=cascade`` opt-in integration in roller_env.

No simulator world is built, no training/evaluation/GPU is run.  The
integration tests use lightweight fake env/term objects and call the *real*
``RollerCourseCommand._update_command`` / ``inner_batch`` / ``reward`` /
``roller_reward`` methods plus the module-level pure helpers.  Old-mode
regression tests call the same methods with ``arch="heading_error"`` and check
the legacy obs[50]=clip(error,+-0.5) and old reward numbers are unchanged.

Run in WSL Ubuntu-22.04 from ``rl_v1/``::

    CUDA_VISIBLE_DEVICES="" ~/venvs/microduck_rl/bin/python -m unittest -v test_roller_arch

(``ROLLER_MODE=check`` for legacy + cascade is exercised by
``reports/team/arch/run_arch_tests.sh``; this file also tests
``arch_check_report()`` and ``make_cfg()`` summary fields directly.)
"""
from __future__ import annotations

import contextlib
import json
import math
import os
import subprocess
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
os.chdir(HERE)

# Same import paths as run_roller.sh, so this file also runs directly from rl_v1.
PROJECT = HERE.parents[3]
SRC = PROJECT / "12_复刻参考" / "microduck-replica" / "software" / "training" / "src"
APP = HERE.parents[1]
for _path in (str(SRC), str(APP), str(HERE)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import roller_control as rctl
import roller_course as rc
import rewards as old_rewards
import rewards_inner as ri

try:  # needs mjlab/mujoco on PYTHONPATH (CPU only; no env is instantiated here)
    import roller_env

    HAS_ENV = True
    ENV_IMPORT_ERROR = ""
except Exception as exc:  # pragma: no cover - environment without mjlab
    HAS_ENV = False
    ENV_IMPORT_ERROR = f"{type(exc).__name__}: {exc}"

N = 2


@contextlib.contextmanager
def env_vars(**kw):
    """Temporarily set/remove environment variables."""
    old = {k: os.environ.get(k) for k in kw}
    try:
        for k, v in kw.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


# --------------------------------------------------------------------------- #
# Lightweight fake env (no mjlab world): only the attributes roller_env reads.
# --------------------------------------------------------------------------- #
class FakeData:
    def __init__(self, n=N):
        self.root_link_pos_w = torch.zeros(n, 3)
        self.root_link_pos_w[:, 2] = 0.14  # above FALL_Z=0.075 (not fallen)
        self.root_link_quat_w = torch.tensor([[1.0, 0.0, 0.0, 0.0]]).repeat(n, 1)
        self.projected_gravity_b = torch.tensor([[0.0, 0.0, -1.0]]).repeat(n, 1)
        self.root_link_lin_vel_b = torch.zeros(n, 3)
        self.root_link_ang_vel_w = torch.zeros(n, 3)
        self.root_link_ang_vel_b = torch.zeros(n, 3)


class FakeScene(dict):
    def __init__(self, n=N):
        super().__init__(robot=SimpleNamespace(data=FakeData(n)))
        self.env_origins = torch.zeros(n, 3)
        # no `terrain` attribute: fallen_mask/_xy fall back to env_origins


class FakeEnv:
    def __init__(self, n=N, dt=0.02):
        self.device = "cpu"
        self.num_envs = n
        self.step_dt = dt
        self.scene = FakeScene(n)
        self.action_manager = SimpleNamespace(action=torch.zeros(n, 14), total_action_dim=14)
        self.term = None
        self.command_manager = SimpleNamespace(get_term=lambda name: self.term)


def _like(value, n=N):
    if isinstance(value, torch.Tensor):
        v = value.to(torch.float32)
        if v.ndim == 0:
            return v.expand(n).clone()
        return v
    return torch.full((n,), float(value), dtype=torch.float32)


def set_robot(env, *, yaw=None, x=None, y=None, z=None, vx=None, vy=None,
              yaw_rate=None, up=None, action=None):
    data = env.scene["robot"].data
    n = data.root_link_pos_w.shape[0]
    if yaw is not None:
        a = _like(yaw, n)
        zeros = torch.zeros(n)
        data.root_link_quat_w = torch.stack(
            (torch.cos(a / 2), zeros, zeros, torch.sin(a / 2)), dim=-1
        )
    if x is not None:
        data.root_link_pos_w[:, 0] = _like(x, n)
    if y is not None:
        data.root_link_pos_w[:, 1] = _like(y, n)
    if z is not None:
        data.root_link_pos_w[:, 2] = _like(z, n)
    if vx is not None:
        data.root_link_lin_vel_b[:, 0] = _like(vx, n)
    if vy is not None:
        data.root_link_lin_vel_b[:, 1] = _like(vy, n)
    if yaw_rate is not None:
        data.root_link_ang_vel_w[:, 2] = _like(yaw_rate, n)
    if up is not None:
        data.projected_gravity_b[:, 2] = -_like(up, n)
    if action is not None:
        if isinstance(action, torch.Tensor):
            a = action.to(torch.float32)
            if a.ndim == 0:
                a = a.expand(n, 14)
            elif a.ndim == 1:
                a = a.unsqueeze(0).expand(n, 14)
            env.action_manager.action = a.clone()
        else:
            env.action_manager.action = torch.full((n, 14), float(action))


def make_term(arch="heading_error", n=N, plan=None, tick=0, level=0.6):
    """Real RollerCourseCommand methods on a fake self/env (no __init__)."""
    assert HAS_ENV, ENV_IMPORT_ERROR
    env = FakeEnv(n=n)
    data = env.scene["robot"].data
    if plan is None:
        plan = rc.forced_plan(n, "cpu", mode="heading", profile="step",
                              amp_deg=15.0, sign=1.0, level=level)
    term = object.__new__(roller_env.RollerCourseCommand)
    term.env = env
    term.robot = env.scene["robot"]
    term.stage = "angle"
    term.vision = False
    term.dt = env.step_dt
    term.plan = plan
    term.forced = None
    term.forced_only_truth = False
    term.tick = (tick.to(torch.long).clone() if isinstance(tick, torch.Tensor)
                 else torch.full((n,), int(tick), dtype=torch.long))
    term.spawn_yaw = torch.zeros(n)
    term.prev_error = torch.zeros(n)
    term.prev_action = torch.zeros(n, 14)
    term.v0 = torch.zeros(n)
    term.decel = torch.zeros(n, dtype=torch.bool)
    term.path = torch.zeros(n)
    term.budget = torch.zeros(n)
    term.prev_xy = data.root_link_pos_w[:, :2].clone()
    term.episodes = 0
    term.cache = {}
    term.lost = torch.zeros(n, dtype=torch.long)
    term.prev_lost = torch.zeros(n, dtype=torch.long)
    term.obs_error = torch.zeros(n)
    term.vel_command_b = torch.zeros(n, 3)
    term.vel_command_w = torch.zeros(n, 3)
    term.arch = arch
    term.cascade = arch == "cascade"
    term.pid_params = rctl.YawPidParams() if term.cascade else None
    term.pid_state = rctl.YawPidState.zeros(n) if term.cascade else None
    term.nan_state = torch.zeros(n, dtype=torch.bool)
    term.capture_terms = True
    term.last_terms = None
    env.term = term
    return term, env


def cascade_heading(amp_deg=15.0, tick=150, n=N):
    plan = rc.forced_plan(n, "cpu", mode="heading", profile="step",
                          amp_deg=amp_deg, sign=1.0, level=0.6)
    term, env = make_term(arch="cascade", n=n, plan=plan, tick=tick)
    set_robot(env, yaw=0.0, x=0.0, y=0.0)
    return term, env


# --------------------------------------------------------------------------- #
# Architecture switch / check report
# --------------------------------------------------------------------------- #
class TestArchResolution(unittest.TestCase):
    def test_roller_arch_defaults_and_validation(self):
        if not HAS_ENV:
            self.skipTest(ENV_IMPORT_ERROR)
        with env_vars(ROLLER_ARCH=None):
            self.assertEqual(roller_env.roller_arch(), "heading_error")
        with env_vars(ROLLER_ARCH=""):
            self.assertEqual(roller_env.roller_arch(), "heading_error")
        with env_vars(ROLLER_ARCH="heading_error"):
            self.assertEqual(roller_env.roller_arch(), "heading_error")
        with env_vars(ROLLER_ARCH="cascade"):
            self.assertEqual(roller_env.roller_arch(), "cascade")
        with env_vars(ROLLER_ARCH=" CASCADE "):
            self.assertEqual(roller_env.roller_arch(), "cascade")
        with env_vars(ROLLER_ARCH="bogus"):
            with self.assertRaises(ValueError):
                roller_env.roller_arch()

    def test_settings_arch(self):
        import train_roller

        with env_vars(ROLLER_ARCH=None):
            s = train_roller.settings()
            self.assertEqual(s["arch"], "heading_error")
            self.assertEqual(s["stage"], "angle")
            self.assertEqual(s["mode"], "train")
        with env_vars(ROLLER_ARCH="cascade", ROLLER_MODE="check", ROLLER_STAGE="speed",
                      ROLLER_VISION="0", ROLLER_RUN="cascade-x"):
            s = train_roller.settings()
            self.assertEqual(s["arch"], "cascade")
            self.assertEqual(s["mode"], "check")
            self.assertEqual(s["stage"], "speed")
            self.assertEqual(s["run"], "cascade-x")

    def test_arch_check_report_old(self):
        if not HAS_ENV:
            self.skipTest(ENV_IMPORT_ERROR)
        before = (HERE / "course.json").read_bytes()
        with env_vars(ROLLER_ARCH=None):
            info = roller_env.arch_check_report("angle", False)
        self.assertEqual(set(info), {"arch", "wmax", "pid", "inner_weights", "obs_semantics"})
        self.assertEqual(info["arch"], "heading_error")
        self.assertIsNone(info["wmax"])
        self.assertIsNone(info["pid"])
        self.assertIsNone(info["inner_weights"])
        obs = info["obs_semantics"]
        self.assertEqual(obs["obs_dim"], 61)
        self.assertEqual(obs["obs48"], "drive (0-0.6, unchanged; not m/s, not vx)")
        self.assertEqual(obs["obs49"], 0.0)
        self.assertEqual(obs["obs50_clip"], 0.5)
        self.assertEqual(obs["obs50_units"], "rad")
        self.assertIn("heading", obs["obs50"])
        self.assertIn("+-0.5", obs["obs50"])
        self.assertIn("zero", obs["obs51_61"])
        self.assertFalse(obs["hardware_approved"])
        self.assertEqual((HERE / "course.json").read_bytes(), before)

    def test_arch_check_report_cascade(self):
        if not HAS_ENV:
            self.skipTest(ENV_IMPORT_ERROR)
        with env_vars(ROLLER_ARCH="cascade"):
            info = roller_env.arch_check_report("angle", False)
            self.assertEqual(set(info), {"arch", "wmax", "pid", "inner_weights", "obs_semantics"})
            self.assertEqual(info["arch"], "cascade")
            self.assertEqual(info["wmax"], 0.6)
            p = rctl.YawPidParams()
            pid = info["pid"]
            self.assertEqual(pid["dt"], 0.02)
            self.assertEqual(pid["wmax"], 0.6)
            self.assertEqual(pid["kp"], 2.0)
            self.assertEqual(pid["ki"], 0.0)
            self.assertEqual(pid["kd"], 0.03)
            self.assertEqual(pid["k_ff"], 1.0)
            self.assertEqual(pid["e_clip"], 0.6)
            self.assertEqual(pid["i_max"], 0.15)
            self.assertEqual(pid["anti_windup"], "conditional")
            self.assertEqual(info["pid"]["kp"], p.kp)
            self.assertEqual(info["inner_weights"], dict(ri.WEIGHTS))
            self.assertEqual(set(info["inner_weights"]), set(ri.WEIGHTS))
            obs = info["obs_semantics"]
            self.assertEqual(obs["obs50_clip"], 0.6)
            self.assertEqual(obs["obs50_clip"], rctl.OBS_WZ_LIMIT)
            self.assertEqual(obs["obs50_units"], "rad/s")
            self.assertIn("wz", obs["obs50"])
            self.assertIn("+-0.6", obs["obs50"])
            self.assertIn("world z", obs["yaw_rate_frame"])
            self.assertIn("body z", obs["yaw_rate_frame"])
            self.assertIn("discontinuity", obs["reset_mask"])
            self.assertIn("fallen", obs["reset_mask"])
            self.assertIn("reset", obs["reset_mask"])
            self.assertFalse(obs["hardware_approved"])
            json.dumps(info)  # JSON-serializable for ROLLER_MODE=check
            # cascade + vision is rejected this round (D5)
            with self.assertRaises(ValueError):
                roller_env.arch_check_report("angle", True)
        # old mode with vision still reports legacy (unchanged)
        with env_vars(ROLLER_ARCH=None):
            old = roller_env.arch_check_report("angle", True)
        self.assertEqual(old["arch"], "heading_error")

    def test_make_cfg_switch(self):
        if not HAS_ENV:
            self.skipTest(ENV_IMPORT_ERROR)
        old_env = dict(os.environ)
        try:
            os.environ.pop("ROLLER_DOMAIN", None)
            os.environ.pop("ROLLER_ACTION_RATE_WEIGHT", None)
            with env_vars(ROLLER_ARCH="cascade"):
                cfg = roller_env.make_cfg(False, "angle", False)
                self.assertEqual(cfg.commands["roller"].arch, "cascade")
                self.assertEqual(tuple(cfg.commands["roller"].ranges.ang_vel_z), (-0.6, 0.6))
                self.assertIn("roller", cfg.rewards)
                for name in roller_env.KEEP_REWARDS:
                    self.assertIn(name, cfg.rewards, name)
                self.assertNotIn("gait", cfg.rewards)  # gait only with ROLLER_DOMAIN
                for name in roller_env.CASCADE_METRICS:
                    self.assertIn(f"cascade_{name}", cfg.metrics)
                self.assertIn("mean_action_acc", cfg.metrics)
                # head/body remain zero padding -> obs[51:61] = 0 in both modes
                for group in ("actor", "critic"):
                    terms = cfg.observations[group].terms
                    self.assertEqual(terms["head_command"].params["dim"], 4)
                    self.assertEqual(terms["body_command"].params["dim"], 6)
            with env_vars(ROLLER_ARCH="cascade"):
                with self.assertRaises(ValueError):
                    roller_env.make_cfg(False, "angle", True)  # D5: casc+vision
            with env_vars(ROLLER_ARCH="heading_error"):
                old = roller_env.make_cfg(False, "angle", False)
                self.assertEqual(old.commands["roller"].arch, "heading_error")
                self.assertEqual(tuple(old.commands["roller"].ranges.ang_vel_z), (-0.5, 0.5))
                self.assertIn("roller", old.rewards)
                self.assertEqual(set(old.rewards), set(cfg.rewards))
                for name in roller_env.CASCADE_METRICS:
                    self.assertNotIn(f"cascade_{name}", old.metrics)
                self.assertIn("mean_action_acc", old.metrics)
            with env_vars(ROLLER_ARCH="bogus"):
                with self.assertRaises(ValueError):
                    roller_env.make_cfg(False, "angle", False)
        finally:
            os.environ.clear()
            os.environ.update(old_env)


# --------------------------------------------------------------------------- #
# Pure cascade step helper
# --------------------------------------------------------------------------- #
@unittest.skipUnless(HAS_ENV, f"mjlab env unavailable: {ENV_IMPORT_ERROR}")
class TestCascadeStepHelper(unittest.TestCase):
    def test_reset_mask_is_union(self):
        n = 3
        state = rctl.YawPidState(integral=torch.full((n,), 0.1))
        params = rctl.YawPidParams(kp=2.0, ki=0.3, kd=0.0, k_ff=0.0)
        out = dict(
            error=torch.zeros(n), yaw_ref_rate=torch.zeros(n),
            discontinuity=torch.tensor([False, True, False]),
        )
        fresh = torch.tensor([True, False, False])
        fallen = torch.tensor([False, False, True])
        step, obs = roller_env.cascade_pid_step(
            out, torch.zeros(n), fallen, fresh, state, params
        )
        self.assertEqual(step.reset.tolist(), [True, True, True])
        # reset clears the integral for those envs; no env survives here
        self.assertEqual(step.integral.tolist(), [0.0, 0.0, 0.0])
        self.assertEqual(obs.tolist(), [0.0, 0.0, 0.0])
        # only discontinuity on env1: env0/env2 keep their integral
        out["discontinuity"] = torch.tensor([False, True, False])
        step, obs = roller_env.cascade_pid_step(
            out, torch.zeros(n), torch.zeros(n, dtype=torch.bool),
            torch.zeros(n, dtype=torch.bool), state, params,
        )
        self.assertEqual(step.reset.tolist(), [False, True, False])
        self.assertAlmostEqual(float(step.integral[0]), 0.1, places=6)
        self.assertAlmostEqual(float(step.integral[1]), 0.0, places=6)
        self.assertAlmostEqual(float(step.integral[2]), 0.1, places=6)
        # no reset source -> integral remains (e=0, unsat)
        state = rctl.YawPidState(integral=torch.full((n,), 0.1))
        step, _ = roller_env.cascade_pid_step(
            out, torch.zeros(n), torch.zeros(n, dtype=torch.bool),
            torch.zeros(n, dtype=torch.bool), state, params,
        )
        self.assertEqual(step.reset.tolist(), [False, True, False])

    def test_to_obs_wz_default_limit_and_bounds(self):
        n = 2
        state = rctl.YawPidState.zeros(n)
        params = rctl.YawPidParams(kp=2.0, ki=0.0, kd=0.0, k_ff=0.0)
        out = dict(error=torch.full((n,), 0.4363), yaw_ref_rate=torch.zeros(n),
                   discontinuity=torch.zeros(n, dtype=torch.bool))
        step, obs = roller_env.cascade_pid_step(
            out, torch.zeros(n), torch.zeros(n, dtype=torch.bool),
            torch.zeros(n, dtype=torch.bool), rctl.YawPidState.zeros(n), params,
        )
        # 25 deg error: kp*e = 0.8727 -> controller clamps to +0.6
        self.assertAlmostEqual(float(step.wz_cmd[0]), 0.6, places=6)
        self.assertAlmostEqual(float(step.wz_unsat[0]), 2.0 * 0.4363, places=4)
        self.assertEqual(obs.tolist(), [float(obs[0]), float(obs[1])])
        self.assertLessEqual(float(obs.abs().max()), 0.6 + 1e-6)
        # if the controller is configured with a larger wmax, obs[50] still uses
        # to_obs_wz's default +-0.6 (no larger limit passed by the env)
        wide = rctl.YawPidParams(wmax=1.2, kp=2.0, ki=0.0, kd=0.0, k_ff=0.0)
        out2 = dict(error=torch.full((n,), 0.5), yaw_ref_rate=torch.zeros(n),
                    discontinuity=torch.zeros(n, dtype=torch.bool))
        step, obs = roller_env.cascade_pid_step(
            out2, torch.zeros(n), torch.zeros(n, dtype=torch.bool),
            torch.zeros(n, dtype=torch.bool), rctl.YawPidState.zeros(n), wide,
        )
        self.assertAlmostEqual(float(step.wz_cmd[0]), 1.0, places=6)
        self.assertAlmostEqual(float(obs[0]), 0.6, places=6)
        self.assertAlmostEqual(float(obs[1]), 0.6, places=6)


# --------------------------------------------------------------------------- #
# Fake-env integration: cascade obs/cache/log/reset/NaN
# --------------------------------------------------------------------------- #
@unittest.skipUnless(HAS_ENV, f"mjlab env unavailable: {ENV_IMPORT_ERROR}")
class TestCascadeCommand(unittest.TestCase):
    def test_update_command_cascade_obs_and_cache(self):
        term, env = cascade_heading(amp_deg=15.0, tick=150)
        term._update_command()
        c = term.cache
        # obs[48]=drive (0-0.6, not m/s), obs[49]=0, obs[50]=to_obs_wz(wz_cmd)
        self.assertAlmostEqual(float(term.vel_command_b[0, 0]), 0.6, places=6)
        self.assertEqual(float(term.vel_command_b[0, 1]), 0.0)
        self.assertAlmostEqual(float(term.vel_command_b[0, 2]), 2.0 * math.radians(15.0), places=5)
        self.assertAlmostEqual(float(c["wz_cmd"][0]), float(term.vel_command_b[0, 2]), places=7)
        self.assertAlmostEqual(float(c["obs50"][0]), float(c["wz_cmd"][0]), places=7)
        self.assertAlmostEqual(float(c["yaw_rate_cmd"][0]), float(c["wz_cmd"][0]), places=7)
        self.assertAlmostEqual(float(c["wz_cmd"][0]), float(rctl.to_obs_wz(c["wz_cmd"][0])), places=7)
        self.assertLessEqual(float(term.vel_command_b[:, 2].abs().max()), 0.6 + 1e-6)
        # e_yaw/target_yaw/ff/wz_unsat/integral diagnostics
        self.assertAlmostEqual(float(c["target_yaw"][0]), math.radians(15.0), places=5)
        self.assertAlmostEqual(float(c["e_yaw"][0]), math.radians(15.0), places=5)
        self.assertAlmostEqual(float(c["e_yaw"][0]), float(c["error"][0]), places=7)
        self.assertAlmostEqual(float(c["wz_unsat"][0]), float(c["wz_cmd"][0]), places=6)
        self.assertAlmostEqual(float(c["ff"][0]), 0.0, places=7)
        self.assertAlmostEqual(float(c["pid_integral"][0]), 0.0, places=7)
        self.assertFalse(bool(c["pid_saturated"][0]))
        self.assertFalse(bool(c["pid_frozen"][0]))
        self.assertFalse(bool(c["pid_reset"][0]))
        self.assertFalse(bool(c["pid_nonfinite"][0]))
        self.assertAlmostEqual(float(c["yaw_rate"][0]), 0.0, places=7)
        self.assertAlmostEqual(float(c["yaw_rate_err"][0]), float(c["wz_cmd"][0]), places=6)
        self.assertEqual(c["yaw_ref_rate"].tolist(), [0.0, 0.0])
        # old evaluator fields are all still present
        for key in ("error", "target", "speed_ref", "drive", "brake", "track",
                    "offset", "discontinuity", "yaw_ref_rate"):
            self.assertIn(key, c, key)
        # obs[50] is not the heading error: 15 deg = 0.2618 rad but the command is 0.5236 rad/s
        self.assertNotAlmostEqual(float(c["wz_cmd"][0]), float(c["error"][0]), places=3)
        # 25 deg step: kp*e = 0.8727 -> output saturated at +0.6
        term, env = cascade_heading(amp_deg=25.0, tick=150)
        term._update_command()
        c = term.cache
        self.assertAlmostEqual(float(term.vel_command_b[0, 2]), 0.6, places=6)
        self.assertAlmostEqual(float(c["wz_unsat"][0]), 2.0 * math.radians(25.0), places=4)
        self.assertTrue(bool(c["pid_saturated"][0]))
        self.assertAlmostEqual(float(c["e_yaw"][0]), math.radians(25.0), places=5)
        # 40 deg step: error exceeds e_clip=0.6 rad (numeric guard), obs still +0.6
        term, env = cascade_heading(amp_deg=40.0, tick=150)
        term._update_command()
        c = term.cache
        self.assertAlmostEqual(float(c["e_yaw"][0]), math.radians(40.0), places=5)
        self.assertAlmostEqual(float(c["pid_e"][0]), 0.6, places=6)
        self.assertTrue(bool(c["pid_e_clipped"][0]))
        self.assertAlmostEqual(float(term.vel_command_b[0, 2]), 0.6, places=6)

    def test_old_mode_obs50_clip_unchanged(self):
        # old heading_error: obs[50] = clip(error, +-0.5) rad (NOT wz, NOT +-0.6)
        for amp, expected in ((15.0, math.radians(15.0)), (25.0, math.radians(25.0)),
                              (40.0, 0.5)):
            plan = rc.forced_plan(N, "cpu", mode="heading", profile="step",
                                  amp_deg=amp, sign=1.0, level=0.6)
            term, env = make_term(arch="heading_error", plan=plan, tick=150)
            set_robot(env, yaw=0.0, x=0.0, y=0.0)
            term._update_command()
            self.assertAlmostEqual(float(term.vel_command_b[0, 2]), expected, places=6,
                                   msg=f"amp={amp}")
            self.assertAlmostEqual(float(term.cache["error"][0]), math.radians(amp), places=5)
            self.assertIsNone(term.pid_state)
            self.assertIsNone(term.pid_params)
            for key in ("wz_cmd", "wz_unsat", "pid_integral", "pid_reset", "e_yaw",
                        "target_yaw", "ff", "obs50"):
                self.assertNotIn(key, term.cache, f"legacy cache must not gain {key}")
            self.assertEqual(
                set(term.cache),
                {"drive", "brake", "target", "error", "yaw_ref_rate", "speed_ref",
                 "offset", "track", "discontinuity", "tangent"},
            )

    def test_episode_local_reset_and_discontinuity_flags(self):
        # episode/local reset: tick==0 -> fresh -> reset (and old/current error still used)
        term, env = cascade_heading(amp_deg=15.0, tick=0)
        term._update_command()
        self.assertTrue(bool(term.cache["pid_reset"][0]))
        self.assertAlmostEqual(float(term.cache["e_yaw"][0]), 0.0, places=6)  # t<t_hold -> target 0
        # heading hold start (t=2.0, tau=0) is a discontinuity -> reset
        term, env = cascade_heading(amp_deg=15.0, tick=100)
        term._update_command()
        self.assertTrue(bool(term.cache["discontinuity"][0]))
        self.assertTrue(bool(term.cache["pid_reset"][0]))
        self.assertAlmostEqual(float(term.cache["e_yaw"][0]), math.radians(15.0), places=5)
        # after the jump (tau=1.0): no discontinuity, no reset
        term, env = cascade_heading(amp_deg=15.0, tick=150)
        term._update_command()
        self.assertFalse(bool(term.cache["discontinuity"][0]))
        self.assertFalse(bool(term.cache["pid_reset"][0]))
        # local reset isolated: env0 fresh, env1 not -> only env0 resets/zeroes
        plan = rc.forced_plan(N, "cpu", mode="heading", profile="step",
                              amp_deg=15.0, sign=1.0, level=0.6)
        term, env = make_term(arch="cascade", plan=plan, tick=torch.tensor([0, 150]))
        set_robot(env, yaw=0.0, x=0.0, y=0.0)
        term._update_command()
        self.assertEqual(term.cache["pid_reset"].tolist(), [True, False])
        self.assertEqual(term.cache["e_yaw"][0].item(), 0.0)
        self.assertAlmostEqual(float(term.cache["e_yaw"][1]), math.radians(15.0), places=5)
        self.assertAlmostEqual(float(term.vel_command_b[0, 2]), 0.0, places=6)
        self.assertAlmostEqual(float(term.vel_command_b[1, 2]), 2.0 * math.radians(15.0), places=5)
        # fallen is also a reset source: tilt up<0.5 -> fallen_mask True -> reset
        term, env = cascade_heading(amp_deg=15.0, tick=150)
        set_robot(env, up=0.2)
        term._update_command()
        self.assertTrue(bool(roller_env.fallen_mask(env)[0]))
        self.assertTrue(bool(term.cache["pid_reset"][0]))
        self.assertAlmostEqual(float(term.vel_command_b[0, 2]), 2.0 * math.radians(15.0), places=5)

    def test_nan_state_fallback_finite_reward(self):
        cases = ("vx", "vy", "yaw_rate", "up", "action_delta", "speed_ref", "wz_cmd")

        def fresh_straight():
            plan = rc.forced_plan(N, "cpu", mode="straight", profile="step",
                                  amp_deg=0.0, sign=1.0, level=0.6)
            term, env = make_term(arch="cascade", plan=plan, tick=150)
            set_robot(env, yaw=0.0, vx=0.4, vy=0.0, up=1.0, action=0.0)
            term._update_command()
            return term, env

        # healthy control: finite 8.5 raw/step, no nan_state
        term, env = fresh_straight()
        r = term.reward(env)
        self.assertAlmostEqual(float(r[0]), 8.5, places=6)
        self.assertFalse(bool(term.nan_state[0]))
        self.assertTrue(bool(torch.isfinite(r).all()))
        self.assertEqual(float(roller_env.cascade_metric(env, "nan_state")[0]), 0.0)

        for case in cases:
            with self.subTest(case=case):
                term, env = fresh_straight()
                data = env.scene["robot"].data
                if case == "vx":
                    data.root_link_lin_vel_b[:, 0] = float("nan")
                elif case == "vy":
                    data.root_link_lin_vel_b[:, 1] = float("inf")
                elif case == "yaw_rate":
                    data.root_link_ang_vel_w[:, 2] = float("nan")
                elif case == "up":
                    data.projected_gravity_b[:, 2] = float("nan")
                elif case == "action_delta":
                    env.action_manager.action = torch.full((N, 14), float("nan"))
                elif case == "speed_ref":
                    term.cache["speed_ref"] = torch.full((N,), float("nan"))
                elif case == "wz_cmd":
                    term.cache["wz_cmd"] = torch.full((N,), float("nan"))
                r = term.reward(env)
                self.assertTrue(bool(torch.isfinite(r).all()), f"{case}: non-finite reward")
                # non-finite physical state is charged as a finite fall impulse -20/step
                self.assertAlmostEqual(float(r[0]) * env.step_dt, -20.0, places=4)
                self.assertTrue(bool(term.nan_state[0]), case)
                self.assertEqual(float(term.last_terms["fall"][0]), 1.0, case)
                for k, v in term.last_terms.items():
                    if k != "fall":
                        self.assertEqual(float(v[0]), 0.0, f"{case}: shaping {k} not zeroed")
                self.assertEqual(float(roller_env.cascade_metric(env, "nan_state")[0]), 1.0)
                self.assertTrue(bool(torch.isfinite(roller_env.cascade_metric(env, "wz_cmd")).all()))

    def test_real_fall_is_not_nan_state(self):
        plan = rc.forced_plan(N, "cpu", mode="straight", profile="step",
                              amp_deg=0.0, sign=1.0, level=0.6)
        term, env = make_term(arch="cascade", plan=plan, tick=150)
        set_robot(env, yaw=0.0, vx=0.4, up=0.2, action=0.0)  # up < 0.5 -> real fall
        term._update_command()
        self.assertTrue(bool(term.cache["pid_reset"][0]), "fallen must reset the PID")
        r = term.reward(env)
        self.assertAlmostEqual(float(r[0]) * env.step_dt, -20.0, places=4)
        self.assertEqual(float(term.last_terms["fall"][0]), 1.0)
        self.assertFalse(bool(term.nan_state[0]), "real fall must not be labelled nan_state")
        self.assertEqual(float(roller_env.cascade_metric(env, "nan_state")[0]), 0.0)

    def test_brake_and_discontinuity_in_inner_batch(self):
        # coast after t=2.0: brake True -> moving/idle False -> upright only (2 raw)
        plan = rc.forced_plan(N, "cpu", mode="coast", profile="step",
                              amp_deg=0.0, sign=1.0, level=0.6)
        term, env = make_term(arch="cascade", plan=plan, tick=110)  # t=2.2 s
        set_robot(env, yaw=0.0, x=0.0, y=0.0, vx=0.2, up=1.0)
        term._update_command()
        self.assertTrue(bool(term.cache["brake"][0]))
        self.assertTrue(bool(term.cache["discontinuity"][0]) is False)
        b = term.inner_batch(env)
        self.assertTrue(bool(b.brake[0]))
        self.assertTrue(bool(b.discontinuity[0]) is False)
        self.assertAlmostEqual(float(b.wz_cmd[0]), float(term.cache["wz_cmd"][0]), places=7)
        self.assertAlmostEqual(float(b.yaw_rate_cmd[0]), float(term.cache["wz_cmd"][0]), places=7)
        r = term.reward(env)
        self.assertAlmostEqual(float(r[0]), 2.0, places=6)
        self.assertEqual(float(term.last_terms["upright"][0]), 1.0)
        for k in ("speed", "progress", "yaw_rate", "stand", "fall"):
            self.assertEqual(float(term.last_terms[k][0]), 0.0, k)

        # discontinuity at the heading hold start zeroes effort_delta even with actions
        term, env = cascade_heading(amp_deg=15.0, tick=100)  # t=2.0 -> discontinuity
        set_robot(env, vx=0.4, up=1.0, action=0.1)
        term._update_command()
        self.assertTrue(bool(term.cache["discontinuity"][0]))
        term.reward(env)
        self.assertEqual(float(term.last_terms["effort_delta"][0]), 0.0)
        # same non-discontinuous step does pay the effort term
        term, env = cascade_heading(amp_deg=15.0, tick=150)
        set_robot(env, vx=0.4, up=1.0, action=0.1)
        term._update_command()
        self.assertFalse(bool(term.cache["discontinuity"][0]))
        term.reward(env)
        self.assertGreater(float(term.last_terms["effort_delta"][0]), 0.0)

    def test_action_delta_prev_action_updated_once(self):
        plan = rc.forced_plan(N, "cpu", mode="straight", profile="step",
                              amp_deg=0.0, sign=1.0, level=0.6)
        term, env = make_term(arch="cascade", plan=plan, tick=150)
        set_robot(env, yaw=0.0, vx=0.4, up=1.0, action=0.1)
        term._update_command()
        r1 = term.reward(env)
        # cost = 0.01 -> effort 0.01/(0.01+0.04) = 0.2 -> weighted -0.036
        self.assertAlmostEqual(float(term.last_terms["effort_delta"][0]), 0.2, places=6)
        self.assertAlmostEqual(float(r1[0]), 8.5 - 0.036, places=5)
        self.assertTrue(torch.allclose(term.prev_action, torch.full((N, 14), 0.1)))
        self.assertAlmostEqual(float(term.prev_error[0]), 0.0, places=7)
        # calling reward again with the same action: prev_action was updated once,
        # so action_delta is now 0 (no double update / no stale delta)
        r2 = term.reward(env)
        self.assertEqual(float(term.last_terms["effort_delta"][0]), 0.0)
        self.assertAlmostEqual(float(r2[0]), 8.5, places=6)
        self.assertTrue(torch.allclose(term.prev_action, torch.full((N, 14), 0.1)))

    def test_cascade_reward_tracks_obs50_yaw_cmd(self):
        term, env = cascade_heading(amp_deg=15.0, tick=150)
        set_robot(env, vx=0.4, up=1.0, yaw_rate=0.0)
        term._update_command()
        obs = term.cache["wz_cmd"].clone()
        self.assertGreater(abs(float(obs[0])), 0.02)
        # inner yaw_rate_cmd is the actual obs[50] value; if the measured yaw_rate
        # matches it, the yaw_rate term is 1.0
        set_robot(env, yaw_rate=obs)
        term.reward(env)
        self.assertEqual(set(term.last_terms), set(ri.WEIGHTS))
        self.assertAlmostEqual(float(term.last_terms["yaw_rate"][0]), 1.0, places=6)
        self.assertAlmostEqual(float(term.last_terms["yaw_rate"][0]), 1.0, places=6)
        self.assertEqual(list(term.last_terms["yaw_rate"].shape), [N])
        # term.batch() (old Batch) still works in cascade for gait/legacy callers
        b_old = term.batch(env)
        self.assertAlmostEqual(float(b_old.error[0]), math.radians(15.0), places=5)
        self.assertTrue(torch.isfinite(term.last_terms["yaw_rate"]).all())
        for v in term.last_terms.values():
            self.assertTrue(torch.isfinite(v).all())

    def test_to_obs_wz_default_limit_in_command(self):
        # env must call to_obs_wz with its default +-0.6 even if wmax is wider;
        # config default is +-0.6, here we widen only to prove the obs limit.
        term, env = cascade_heading(amp_deg=40.0, tick=150)
        term.pid_params = rctl.YawPidParams(wmax=1.2)
        term._update_command()
        c = term.cache
        self.assertAlmostEqual(float(c["e_yaw"][0]), math.radians(40.0), places=5)
        self.assertAlmostEqual(float(c["pid_e"][0]), 0.6, places=6)
        self.assertAlmostEqual(float(c["wz_cmd_raw"][0]), 1.2, places=5)
        self.assertAlmostEqual(float(c["wz_unsat"][0]), 1.2, places=5)
        self.assertAlmostEqual(float(c["wz_cmd"][0]), 0.6, places=6)
        self.assertAlmostEqual(float(term.vel_command_b[0, 2]), 0.6, places=6)
        self.assertLessEqual(float(term.vel_command_b[:, 2].abs().max()), 0.6 + 1e-6)
        # default config is still wmax=0.6
        self.assertEqual(rctl.YawPidParams().wmax, 0.6)

    def test_cascade_metrics(self):
        term, env = cascade_heading(amp_deg=15.0, tick=150)
        term._update_command()
        for name in roller_env.CASCADE_METRICS:
            value = roller_env.cascade_metric(env, name)
            self.assertEqual(tuple(value.shape), (N,), name)
            self.assertTrue(bool(torch.isfinite(value).all()), name)
            self.assertEqual(value.dtype, torch.float32, name)
        self.assertAlmostEqual(float(roller_env.cascade_metric(env, "e_yaw")[0]),
                               math.radians(15.0), places=5)
        self.assertAlmostEqual(float(roller_env.cascade_metric(env, "wz_cmd")[0]),
                               float(term.cache["wz_cmd"][0]), places=7)
        self.assertAlmostEqual(float(roller_env.cascade_metric(env, "wz_unsat")[0]),
                               float(term.cache["wz_unsat"][0]), places=7)
        self.assertEqual(float(roller_env.cascade_metric(env, "pid_reset")[0]), 0.0)
        self.assertEqual(float(roller_env.cascade_metric(env, "nan_state")[0]), 0.0)
        # non-finite values are hidden from the float metrics but counted by nan_state
        env.scene["robot"].data.root_link_lin_vel_b[:, 0] = float("nan")
        self.assertEqual(float(roller_env.cascade_metric(env, "nan_state")[0]), 1.0)


# --------------------------------------------------------------------------- #
# Fake-env integration: old mode regression + reward dispatch isolation
# --------------------------------------------------------------------------- #
@unittest.skipUnless(HAS_ENV, f"mjlab env unavailable: {ENV_IMPORT_ERROR}")
class TestOldModeRegression(unittest.TestCase):
    def test_old_reward_unchanged_with_fake_env(self):
        # straight, level 0.6, vx=speed_ref=0.4, yaw 0: old raw = 10.0
        plan = rc.forced_plan(N, "cpu", mode="straight", profile="step",
                              amp_deg=0.0, sign=1.0, level=0.6)
        term, env = make_term(arch="heading_error", plan=plan, tick=150)
        set_robot(env, yaw=0.0, vx=0.4, up=1.0, action=0.0)
        term._update_command()
        self.assertAlmostEqual(float(term.cache["speed_ref"][0]), 0.4, places=6)
        self.assertAlmostEqual(float(term.cache["drive"][0]), 0.6, places=6)
        self.assertAlmostEqual(float(term.vel_command_b[0, 2]), 0.0, places=7)
        r = term.reward(env)
        self.assertAlmostEqual(float(r[0]), 10.0, places=5)
        self.assertEqual(set(term.last_terms), set(old_rewards.WEIGHTS))
        self.assertAlmostEqual(float(term.last_terms["heading"][0]), 1.0, places=6)
        self.assertAlmostEqual(float(term.last_terms["progress"][0]), 1.0, places=6)
        self.assertAlmostEqual(float(term.last_terms["speed"][0]), 1.0, places=6)
        self.assertAlmostEqual(float(term.last_terms["upright"][0]), 1.0, places=6)

        # idle stand: old raw still 7.5 (free heading 3.5 is preserved in old mode)
        plan = rc.forced_plan(N, "cpu", mode="stand", profile="step",
                              amp_deg=0.0, sign=1.0, level=0.0)
        term, env = make_term(arch="heading_error", plan=plan, tick=150)
        set_robot(env, yaw=0.0, vx=0.0, up=1.0, action=0.0)
        term._update_command()
        r = term.reward(env)
        self.assertAlmostEqual(float(r[0]), 7.5, places=5)
        self.assertAlmostEqual(float(term.last_terms["heading"][0]), 1.0, places=6)
        self.assertAlmostEqual(float(term.last_terms["stand"][0]), 1.0, places=6)

    def test_roller_reward_dispatch(self):
        # old vs cascade for the same physical state, through roller_reward(env)
        def run(arch):
            plan = rc.forced_plan(N, "cpu", mode="straight", profile="step",
                                  amp_deg=0.0, sign=1.0, level=0.6)
            term, env = make_term(arch=arch, plan=plan, tick=150)
            set_robot(env, yaw=0.0, vx=0.4, up=1.0, action=0.0)
            term._update_command()
            r = roller_env.roller_reward(env)
            return term, env, r

        old_term, old_env, old_r = run("heading_error")
        cas_term, cas_env, cas_r = run("cascade")
        self.assertAlmostEqual(float(old_r[0]), 10.0, places=5)
        self.assertAlmostEqual(float(cas_r[0]), 8.5, places=6)
        self.assertEqual(set(old_term.last_terms), set(old_rewards.WEIGHTS))
        self.assertEqual(set(cas_term.last_terms), set(ri.WEIGHTS))
        # old mode: cascade-only terms absent from the reward terms; cascade: old-only absent
        for k in ("heading", "closing", "crossing", "damping", "center", "braking",
                  "coast_distance"):
            self.assertNotIn(k, cas_term.last_terms)
            self.assertIn(k, old_term.last_terms)
        self.assertNotIn("yaw_rate", old_term.last_terms)
        self.assertIn("yaw_rate", cas_term.last_terms)
        # both update prev_action once; old path uses prev_error, cascade keeps it too
        self.assertTrue(torch.allclose(old_term.prev_action, old_env.action_manager.action))
        self.assertTrue(torch.allclose(cas_term.prev_action, cas_env.action_manager.action))
        # cascade inner Batch gets yaw_rate_cmd == obs[50]; old Batch has no such field
        self.assertAlmostEqual(float(cas_term.cache["wz_cmd"][0]), 0.0, places=7)
        self.assertFalse(hasattr(old_term.batch(old_env), "yaw_rate_cmd"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
