"""CPU-only tests for R2-METRIC-02 additive metrics in evaluate_roller.py.

No simulator, no mjlab env construction, no GPU: synthetic numpy traces are
passed directly to evaluate_roller.metrics()/summarise()/cell_entry().  Run in
the WSL training venv with CUDA_VISIBLE_DEVICES="":

    CUDA_VISIBLE_DEVICES="" python -m unittest -v test_evaluate_metrics

The legacy stand/straight5m/speed03 gate formulas are asserted unchanged.
"""
from __future__ import annotations

import json
import math
import os
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

import evaluate_roller as er

DT = 0.02
LEGACY_COLS = 13
NEW_COLS = 19  # 13 legacy + yaw_rate_w, yaw_rate_b, yaw_ref_rate, wz_cmd, wz_unsat, target


def make_trace(T=120, N=2, cols=LEGACY_COLS):
    """Synthetic zero trace with the legacy 13 columns (plus optional extras)."""
    trace = np.zeros((T, N, cols), dtype=float)
    trace[:, :, 2] = 0.14          # z
    trace[:, :, 9] = 0.55          # drive (not used by new metrics except context)
    trace[:, :, 13:] = np.nan      # optional columns default missing
    return trace


def clone(trace, **updates):
    out = trace.copy()
    for key, value in updates.items():
        out[:, :, int(key)] = value
    return out


class TestCommonMetrics(unittest.TestCase):
    def test_common_metrics_from_legacy_trace(self):
        trace = make_trace(T=20, N=3)
        trace[:, :, 4] = np.array([0.2, 0.1, 0.0])       # vx
        trace[:, :, 8] = np.array([0.2, 0.2, 0.3])       # speed_ref
        trace[:, :, 6] = np.array([0.1, -0.05, 0.0])     # error (rad)
        trace[:, :, 7] = np.array([0.01, -0.02, 0.03])   # offset (m)
        out = er.metrics({"family": "custom"}, trace, DT)

        np.testing.assert_allclose(out["speed_err"], [0.0, 0.1, 0.3])
        np.testing.assert_allclose(out["vx_mean"], [0.2, 0.1, 0.0])
        np.testing.assert_allclose(out["heading_err"], [0.1, 0.05, 0.0])
        np.testing.assert_allclose(out["heading_err_deg"], np.degrees([0.1, 0.05, 0.0]))
        np.testing.assert_allclose(out["lateral_drift_final"], [0.01, 0.02, 0.03])
        np.testing.assert_allclose(out["lateral_drift_p95"], [0.01, 0.02, 0.03])
        self.assertIsNone(out["yaw_rate_err"])
        self.assertIsNone(out["yaw_rate_err_ref"])
        self.assertIsNone(out["yaw_rate_err_step_p95"])
        self.assertIsNone(out["wz_sat_frac"])
        self.assertIsNone(out["wz_unsat_over_wmax_frac"])
        self.assertIsNone(out["wz_cmd_at_limit_frac"])
        self.assertIsNone(out["heading_err_post"])
        self.assertEqual(out["arch"], "heading_error")
        self.assertEqual(out["trials"], 3)
        self.assertEqual(out["falls"], 0)

    def test_missing_trace_fields_are_null_and_do_not_crash(self):
        # A legacy 13-column trace under cascade still must not crash or invent
        # yaw-rate numbers; missing optional trace fields are JSON null.
        trace = make_trace(T=20, N=2)
        out = er.metrics({"family": "custom"}, trace, DT, arch="cascade")
        self.assertIsNone(out["yaw_rate_err"])
        self.assertIsNone(out["yaw_rate_err_ref"])
        self.assertIsNone(out["yaw_rate_err_step_p95"])
        self.assertIsNone(out["wz_sat_frac"])
        self.assertIsNone(out["wz_unsat_over_wmax_frac"])
        self.assertIsNone(out["wz_cmd_at_limit_frac"])
        # Partial optional columns (19 cols) but non-finite wz also -> null.
        trace19 = make_trace(T=20, N=2, cols=NEW_COLS)
        out2 = er.metrics({"family": "custom"}, trace19, DT, arch="cascade")
        self.assertIsNone(out2["yaw_rate_err"])
        entry = er.cell_entry("x", "custom", out2)
        self.assertIsNone(entry["summary"]["yaw_rate_err"])
        json.dumps(entry, allow_nan=False)  # no NaN in additive JSON


class TestLegacyGatesUnchanged(unittest.TestCase):
    def test_stand_gate_unchanged(self):
        trace = make_trace(T=20, N=2)
        trace[0, 0, 0] = 0.0
        trace[-1, 0, 0] = 0.01   # 1 cm drift -> pass
        trace[0, 1, 0] = 0.0
        trace[-1, 1, 0] = 0.06   # 6 cm drift -> fail
        out = er.metrics({"family": "stand"}, trace, DT)
        np.testing.assert_allclose(out["drift_cm"], [1.0, 6.0])
        np.testing.assert_allclose(out["yaw_drift_deg"], [0.0, 0.0])
        self.assertEqual(out["pass"], [True, False])
        # new additive fields exist but must not affect pass
        self.assertIn("speed_err", out)
        self.assertIn("heading_err", out)
        self.assertNotIn("yaw_rate_err", [k for k, v in out.items() if v is not None])

    def test_straight5m_gate_unchanged(self):
        trace = make_trace(T=20, N=2)
        trace[0, :, 0] = 0.0
        trace[-1, 0, 0] = 5.1   # >= 5 m -> pass
        trace[-1, 1, 0] = 4.9   # < 5 m -> fail
        out = er.metrics({"family": "progress", "goal_m": 5.0}, trace, DT)
        np.testing.assert_allclose(out["forward_m"], [5.1, 4.9])
        self.assertEqual(out["pass"], [True, False])

    def test_speed_gate_unchanged_and_new_metrics_do_not_enter_pass(self):
        # T=200 -> speed03 tail is the last 3 s.  Constant vx per trial.
        trace = make_trace(T=200, N=3)
        trace[:, :, 4] = np.array([0.29, -0.29, 0.20])  # vx
        trace[:, :, 8] = 0.30                           # speed_ref
        out = er.metrics({"family": "speed", "target": 0.3, "reachable": True}, trace, DT)
        np.testing.assert_allclose(out["mean_speed"], [0.29, 0.29, 0.20])
        # abs(vx) legacy gate: a backwards 0.29 still passes; this is the
        # documented legacy semantics and is deliberately NOT changed here.
        self.assertEqual(out["pass"], [True, True, False])
        np.testing.assert_allclose(out["mean_speed_signed"], [0.29, -0.29, 0.20])
        np.testing.assert_allclose(out["speed_err"], [0.01, 0.59, 0.10])
        np.testing.assert_allclose(out["speed_err_tail"], [0.01, 0.59, 0.10])
        np.testing.assert_allclose(out["reverse_fraction"], [0.0, 1.0, 0.0])
        self.assertTrue(out["pass"][1])  # new speed_err=.59 must not gate it

    def test_yaw_rate_metrics_are_cascade_only(self):
        trace = make_trace(T=30, N=2, cols=NEW_COLS)
        trace[:, :, 4] = 0.2
        trace[:, :, 8] = 0.2
        trace[:, :, 13] = np.array([0.30, -0.20])   # yaw_rate_w
        trace[:, :, 14] = np.array([0.35, -0.25])   # yaw_rate_b (must not be primary)
        trace[:, :, 15] = 0.0                      # yaw_ref_rate
        trace[:, :, 16] = np.array([0.25, 0.20])   # wz_cmd
        trace[:, :, 17] = np.array([0.80, 0.20])   # wz_unsat
        trace[:, :, 18] = 0.0                      # target
        cell = {"family": "custom"}

        casc = er.metrics(cell, trace, DT, arch="cascade")
        np.testing.assert_allclose(casc["yaw_rate_err"], [0.05, 0.40])
        np.testing.assert_allclose(casc["yaw_rate_err_ref"], [0.30, 0.20])
        np.testing.assert_allclose(casc["yaw_rate_err_step_p95"], [0.05, 0.40])
        np.testing.assert_allclose(casc["wz_sat_frac"], [1.0, 0.0])
        np.testing.assert_allclose(casc["wz_unsat_over_wmax_frac"], [1.0, 0.0])
        np.testing.assert_allclose(casc["wz_cmd_at_limit_frac"], [0.0, 0.0])
        self.assertEqual(casc["arch"], "cascade")

        old = er.metrics(cell, trace, DT, arch="heading_error")
        self.assertIsNone(old["yaw_rate_err"])
        self.assertIsNone(old["yaw_rate_err_step_p95"])
        self.assertIsNone(old["wz_sat_frac"])
        self.assertIsNone(old["wz_unsat_over_wmax_frac"])
        self.assertIsNone(old["wz_cmd_at_limit_frac"])
        # old mode still gets the reference-rate error when trace has the cols
        np.testing.assert_allclose(old["yaw_rate_err_ref"], [0.30, 0.20])


class TestHeadingMetrics(unittest.TestCase):
    def test_heading_gate_and_new_heading_err(self):
        T, N = 300, 2
        onset = int(round(er.rc.STEP_HOLD_S / DT))  # 100
        trace = make_trace(T=T, N=N)
        trace[:, :, 4] = 0.2
        trace[:, :, 8] = 0.2
        step_rad = math.radians(15.0)
        # trial 0: target reached after 0.5 s; trial 1: target never reached
        trace[:onset, :, 6] = 0.0
        trace[onset:onset + 25, 0, 6] = step_rad
        trace[onset + 25:, 0, 6] = 0.0
        trace[onset:, 1, 6] = step_rad
        cell = {"family": "heading", "profile": "step", "step_deg": 15.0}
        out = er.metrics(cell, trace, DT)
        self.assertEqual(out["pass"], [True, False])
        np.testing.assert_allclose(out["entry_s"], [0.5, 6.0])
        # new heading_err is all-horizon mean |err|; post is from STEP_HOLD_S.
        np.testing.assert_allclose(
            out["heading_err"], [math.radians(15.0) * 0.5 / 6.0,
                                 math.radians(15.0) * 4.0 / 6.0], rtol=1e-6)
        np.testing.assert_allclose(
            out["heading_err_post"], [math.radians(15.0) * 0.5 / 4.0,
                                      math.radians(15.0)], rtol=1e-6)
        self.assertNotIn("yaw_rate_err", [k for k, v in out.items() if v is not None])

    def test_heading_err_is_abs_wrapped_error(self):
        trace = make_trace(T=20, N=2)
        trace[:, :, 4] = 0.2
        trace[:, :, 8] = 0.2
        trace[:, :, 6] = np.array([-0.2, 0.2])
        out = er.metrics({"family": "custom"}, trace, DT)
        np.testing.assert_allclose(out["heading_err"], [0.2, 0.2])
        np.testing.assert_allclose(out["heading_err_deg"], [np.degrees(0.2)] * 2)


class TestSummariseAndCells(unittest.TestCase):
    def _speed_rows(self):
        trace = make_trace(T=200, N=3)
        trace[:, :, 4] = np.array([0.29, 0.29, 0.20])
        trace[:, :, 8] = 0.30
        return er.metrics({"family": "speed", "target": 0.3, "reachable": True}, trace, DT)

    def test_summarise_keeps_gate_formula_and_adds_p50_p95(self):
        row = self._speed_rows()
        verdict = er.summarise([row], "speed")
        # Old gate formula, recomputed independently from rows:
        rate = float(np.mean(np.asarray(row["pass"], dtype=float)))
        self.assertAlmostEqual(verdict["pass_rate"], rate)
        self.assertEqual(verdict["falls"], 0)
        self.assertEqual(
            verdict["passed"],
            bool(rate >= er.GATES["min_pass_rate"] and 0 <= er.GATES["max_falls"]))
        self.assertFalse(verdict["passed"])  # 2/3 pass < 0.9
        # Old mean values remain exactly the mean of the old vectors.
        self.assertAlmostEqual(verdict["metrics"]["mean_speed"], 0.26)
        self.assertAlmostEqual(verdict["metrics"]["pass"], rate)
        self.assertEqual(verdict["cells"], 1)
        # New additive summaries.
        self.assertIn("speed_err", verdict["metrics"])
        for key in ("speed_err", "mean_speed", "heading_err"):
            self.assertIn(key, verdict["metrics_p50"])
            self.assertIn(key, verdict["metrics_p95"])
            self.assertIn(key, verdict["metrics_max"])
        self.assertAlmostEqual(
            verdict["metrics_p95"]["mean_speed"],
            float(np.percentile([0.29, 0.29, 0.20], 95)))

    def test_cell_entry_is_json_safe_and_keeps_nullable_fields(self):
        row = self._speed_rows()
        row["cell"] = "speed03"
        entry = er.cell_entry("speed03", "speed", row)
        self.assertEqual(entry["cell"], "speed03")
        self.assertEqual(entry["group"], "speed")
        self.assertEqual(entry["trials"], 3)
        self.assertEqual(entry["falls"], 0)
        self.assertAlmostEqual(entry["pass_rate"], 2.0 / 3.0)
        self.assertNotIn("pass", entry["values"])
        self.assertIn("speed_err", entry["values"])
        self.assertIn("speed_err", entry["summary"])
        self.assertIsNone(entry["summary"]["yaw_rate_err"])
        self.assertIn("speed_err", entry["summary"])
        self.assertIn("p95", entry["summary"]["speed_err"])
        self.assertTrue(entry["legacy_metric_note"])
        json.dumps(entry, allow_nan=False)

    def test_legacy_json_core_fields_remain(self):
        row = self._speed_rows()
        verdict = er.summarise([row], "speed")
        for key in ("group", "pass_rate", "falls", "min_pass_rate",
                    "max_falls", "passed", "metrics", "cells"):
            self.assertIn(key, verdict)
        self.assertEqual(verdict["group"], "speed")
        self.assertEqual(verdict["min_pass_rate"], er.GATES["min_pass_rate"])
        self.assertEqual(verdict["max_falls"], er.GATES["max_falls"])
        self.assertEqual(verdict["cells"], 1)
        # Legacy group metrics keys/values stay available alongside new ones.
        self.assertIn("mean_speed", verdict["metrics"])
        self.assertIn("pass", verdict["metrics"])
        self.assertAlmostEqual(verdict["metrics"]["mean_speed"], 0.26)


class TestTraceExtractionHelpers(unittest.TestCase):
    def test_cache_or_nan_accepts_wz_cmd_or_yaw_rate_cmd_alias(self):
        t = er.torch.tensor([0.25, -0.20])
        got = er._cache_or_nan(
            {"yaw_rate_cmd": t}, ("wz_cmd", "yaw_rate_cmd"), 2, "cpu")
        self.assertTrue(er.torch.allclose(got, t))
        missing = er._cache_or_nan({}, ("wz_cmd", "yaw_rate_cmd"), 2, "cpu")
        self.assertTrue(er.torch.isnan(missing).all())
        scalar = er._cache_or_nan({"wz_cmd": 0.3}, ("wz_cmd",), 2, "cpu")
        self.assertTrue(er.torch.allclose(scalar, er.torch.tensor([0.3, 0.3])))


class TestArchDetection(unittest.TestCase):
    def test_detect_arch_attrs_and_env(self):
        self.assertEqual(er.detect_arch(SimpleNamespace(arch="cascade")), "cascade")
        self.assertEqual(er.detect_arch(SimpleNamespace(arch="heading_error")),
                         "heading_error")
        self.assertEqual(er.detect_arch(SimpleNamespace(cfg=SimpleNamespace(arch="cascade"))),
                         "cascade")
        with mock.patch.dict(os.environ, {"ROLLER_ARCH": "cascade"}):
            self.assertEqual(er.detect_arch(None), "cascade")
        with mock.patch.dict(os.environ, {"ROLLER_ARCH": ""}):
            self.assertEqual(er.detect_arch(None), "heading_error")


class TestWzSaturationFields(unittest.TestCase):
    def test_ff_only_and_unsat_saturation_distinguished(self):
        # trial 0: FF-only at limit (wz_unsat==0.6, wz_cmd==0.6) -> old
        #          |wz_unsat|>0.6 says 0, new at-limit field says 1.
        # trial 1: wz_unsat=0.8 clipped to wz_cmd=0.6 -> both 1.
        # trial 2: normal 0.3 -> both 0.
        trace = make_trace(T=10, N=3, cols=NEW_COLS)
        trace[:, :, 4] = 0.2
        trace[:, :, 8] = 0.2
        trace[:, :, 13] = 0.3                  # yaw_rate_w
        trace[:, :, 15] = 0.0                  # yaw_ref_rate
        trace[:, :, 16] = np.array([0.6, 0.6, 0.3])
        trace[:, :, 17] = np.array([0.6, 0.8, 0.3])
        out = er.metrics({"family": "custom"}, trace, DT, arch="cascade")
        np.testing.assert_allclose(out["wz_sat_frac"], [0.0, 1.0, 0.0])
        np.testing.assert_allclose(out["wz_unsat_over_wmax_frac"], [0.0, 1.0, 0.0])
        np.testing.assert_allclose(out["wz_cmd_at_limit_frac"], [1.0, 1.0, 0.0])
        self.assertEqual(out["wz_unsat_over_wmax_frac"], out["wz_sat_frac"])
        old = er.metrics({"family": "custom"}, trace, DT, arch="heading_error")
        for key in ("wz_sat_frac", "wz_unsat_over_wmax_frac",
                    "wz_cmd_at_limit_frac"):
            self.assertIsNone(old[key])


class TestProfileGuard(unittest.TestCase):
    @staticmethod
    def _row(cell, passes, falls=0):
        n = len(passes)
        return {
            "cell": cell,
            "family": "heading",
            "trials": n,
            "falls": falls,
            "pass": passes,
            "overshoot_deg": [1.0] * n,
            "arch": "cascade",
        }

    def test_guard_file_loads_with_source_hash_and_sine15(self):
        guard = er.load_profile_guard()
        self.assertTrue(guard["available"], guard.get("error"))
        self.assertEqual(guard["wmax"], 0.6)
        self.assertIn("sine_15", guard["rejected_cells"])
        self.assertEqual(len(guard["hash"]), 64)
        self.assertIn("profile_guard.json", guard["source"])
        sine = guard["cells_by_name"]["sine_15"]
        self.assertFalse(sine["accepted"])
        self.assertAlmostEqual(sine["peak_rate_rad_s"], 0.8224670334, places=6)
        self.assertGreater(sine["peak_rate_rad_s"], guard["wmax"])

    def test_guard_marks_only_sine15_in_cascade_and_keeps_raw_gate(self):
        guard = er.load_profile_guard()
        # sine_15 fails raw, ramp_15 passes raw: raw 1/2=0.5 (<0.9) but the
        # guarded 1-cell diagnostic is 1.0.  Raw passed must stay False.
        sine = er.apply_profile_guard(
            self._row("sine_15", [False] * 20), "sine_15", "cascade", guard)
        ramp = er.apply_profile_guard(
            self._row("ramp_15", [True] * 20), "ramp_15", "cascade", guard)
        self.assertTrue(sine["not_verified"])
        self.assertFalse(ramp["not_verified"])
        self.assertTrue(ramp["guarded_available"])
        self.assertIsNone(ramp["not_verified_reason"])
        self.assertIn("peak", sine["not_verified_reason"])
        self.assertIn("wmax", sine["not_verified_reason"])
        verdict = er.summarise([sine, ramp], "angle")
        # Raw 2-cell gate (unchanged formula, includes sine_15).
        self.assertAlmostEqual(verdict["pass_rate"], 0.5)
        self.assertFalse(verdict["passed"])
        self.assertEqual(verdict["cells"], 2)
        self.assertEqual(verdict["falls"], 0)
        # Guarded diagnostic (separate; never written into passed above).
        self.assertEqual(verdict["not_verified_cells"], ["sine_15"])
        self.assertEqual(verdict["guarded_cells"], 1)
        self.assertAlmostEqual(verdict["guarded_pass_rate"], 1.0)
        self.assertTrue(verdict["guarded_passed"])
        # Guard report has the required fields and cascade applies it.
        report = er.profile_guard_report(guard, "cascade")
        for key in ("applicable", "available", "wmax", "rejected_cells",
                    "not_verified_cells", "source", "hash"):
            self.assertIn(key, report)
        self.assertTrue(report["applicable"])
        self.assertEqual(report["not_verified_cells"], ["sine_15"])
        self.assertIn("sine_15", report["rejected_cells"])
        self.assertTrue(report["guarded_is_diagnostic_only"])

    def test_old_heading_error_does_not_apply_guard(self):
        guard = er.load_profile_guard()
        sine = er.apply_profile_guard(
            self._row("sine_15", [True] * 20), "sine_15", "heading_error", guard)
        self.assertFalse(sine["not_verified"])
        self.assertTrue(sine["guarded_available"])
        self.assertIsNone(sine["not_verified_reason"])
        verdict = er.summarise([sine], "angle")
        self.assertEqual(verdict["not_verified_cells"], [])
        self.assertEqual(verdict["guarded_cells"], 1)
        self.assertAlmostEqual(verdict["pass_rate"], 1.0)
        self.assertAlmostEqual(verdict["guarded_pass_rate"], 1.0)
        self.assertTrue(verdict["passed"])
        self.assertTrue(verdict["guarded_passed"])
        report = er.profile_guard_report(guard, "heading_error")
        self.assertFalse(report["applicable"])
        self.assertEqual(report["not_verified_cells"], [])
        # The file's rejected list is still visible for reference, but not applied.
        self.assertIn("sine_15", report["rejected_cells"])
        # Old gate formulas are untouched by the guard annotation.
        tr = make_trace(T=20, N=1)
        tr[0, :, 0] = 0.0
        tr[-1, :, 0] = 5.1
        legacy = er.metrics({"family": "progress", "goal_m": 5.0}, tr, DT)
        self.assertEqual(legacy["pass"], [True])

    def test_missing_guard_file_falls_back_without_crashing(self):
        guard = er.load_profile_guard(Path("__missing_profile_guard__.json"))
        self.assertFalse(guard["available"])
        self.assertIsNotNone(guard["error"])
        self.assertEqual(guard["rejected_cells"], [])
        report = er.profile_guard_report(guard, "cascade")
        self.assertTrue(report["applicable"])
        self.assertFalse(report["available"])
        self.assertEqual(report["not_verified_cells"], [])
        row = er.apply_profile_guard(
            self._row("sine_15", [True] * 20), "sine_15", "cascade", guard)
        self.assertFalse(row["not_verified"])
        self.assertFalse(row["guarded_available"])
        self.assertIn("unavailable", row["not_verified_reason"])
        verdict = er.summarise([row], "angle")
        # Raw result is still reported; guarded diagnostic is unavailable (None),
        # never silently equal to raw.
        self.assertAlmostEqual(verdict["pass_rate"], 1.0)
        self.assertTrue(verdict["passed"])
        self.assertEqual(verdict["not_verified_cells"], [])
        self.assertEqual(verdict["guarded_cells"], 0)
        self.assertIsNone(verdict["guarded_pass_rate"])
        self.assertIsNone(verdict["guarded_passed"])
        # Old mode with a missing guard still behaves as raw/no-guard.
        row_old = er.apply_profile_guard(
            self._row("sine_15", [True] * 20), "sine_15", "heading_error", guard)
        v_old = er.summarise([row_old], "angle")
        self.assertEqual(v_old["guarded_cells"], 1)
        self.assertAlmostEqual(v_old["guarded_pass_rate"], 1.0)

    def test_cell_entry_includes_guard_annotation(self):
        guard = er.load_profile_guard()
        row = er.apply_profile_guard(
            self._row("sine_15", [True] * 20), "sine_15", "cascade", guard)
        entry = er.cell_entry("sine_15", "angle", row)
        self.assertTrue(entry["not_verified"])
        self.assertTrue(entry["guarded_available"])
        self.assertEqual(entry["not_verified_cells"], ["sine_15"])
        self.assertEqual(entry["guarded_cells"], 0)
        self.assertIsNone(entry["guarded_pass_rate"])
        self.assertIsNone(entry["guarded_passed"])
        self.assertIn("peak", entry["not_verified_reason"])
        self.assertEqual(entry["guard"]["accepted"], False)
        json.dumps(entry, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
