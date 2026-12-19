"""CPU-only digest for R3-EVAL-02 cascade model_99 full + angle evaluation.

Reads the task-25 guard-aware evaluator outputs and writes
reports/eval/cascade_model99_digest.json.  Never touches the simulator/GPU or
the source JSON/log files.

Checks performed:
  - arch == cascade, metrics_version == r2-metric-02b
  - profile_guard applicable/available/hash matches profile_guard.json sha256
  - raw 14-cell vs guarded 13-cell separation (sine_15 not_verified)
  - yaw_rate_err / wz saturation fields non-null (cascade)
  - gate thresholds equal course.json (unchanged)
  - old model_4563 angle pass rates are attached ONLY as a clearly-labelled
    reference (different arch/obs semantics; not mixed into cascade verdicts)
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EVAL = ROOT / "reports" / "eval"

GROUP_KEEP = (
    "drift_cm", "yaw_drift_deg", "forward_m", "mean_speed", "mean_speed_signed",
    "speed_err", "speed_err_tail", "reverse_fraction", "heading_err",
    "heading_err_deg", "heading_err_post", "yaw_rate_err", "yaw_rate_err_ref",
    "yaw_rate_err_step_p95", "wz_sat_frac", "wz_unsat_over_wmax_frac",
    "wz_cmd_at_limit_frac", "lateral_drift_final", "lateral_drift_p95",
    "lateral_drift_max", "entry_s", "overshoot_deg", "rms_deg", "mae_final_deg",
    "travel_m", "peak_deg",
)


def load(path: Path):
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def num(v, nd=6):
    return None if v is None else round(float(v), nd)


def summarise_report(r: dict, course: dict, guard_sha: str) -> dict:
    pg = r.get("profile_guard") or {}
    out = dict(
        checkpoint=r.get("checkpoint"), seed=r.get("seed"), trials=r.get("trials"),
        arch=r.get("arch"), metrics_version=r.get("metrics_version"),
        stopped_at=r.get("stopped_at"), scope=r.get("scope"),
        vision=r.get("vision"), hardware_approved=r.get("hardware_approved"),
        gates_match_course_json=(r.get("gates") == course["gates"]),
        speed_map=r.get("speed_map"),
        profile_guard={k: pg.get(k) for k in (
            "applicable", "available", "wmax", "wmax_rad_s", "rejected_cells",
            "not_verified_cells", "source", "hash", "generated_at_utc",
            "n_cells", "n_accepted", "n_rejected", "guarded_is_diagnostic_only")},
        guard_file_sha256=guard_sha,
        guard_hash_matches_file=(pg.get("hash") == guard_sha),
        not_verified_top=r.get("not_verified"),
    )
    groups = {}
    for g, v in (r.get("groups") or {}).items():
        if "pass_rate" not in v:
            groups[g] = v
            continue
        m = v.get("metrics") or {}
        p50 = v.get("metrics_p50") or {}
        p95 = v.get("metrics_p95") or {}
        groups[g] = {k: v.get(k) for k in (
            "group", "pass_rate", "falls", "cells", "passed", "min_pass_rate",
            "max_falls", "not_verified_cells", "guarded_cells",
            "guarded_pass_rate", "guarded_falls", "guarded_passed")}
        groups[g]["metrics_mean"] = {k: num(m.get(k)) for k in GROUP_KEEP}
        groups[g]["metrics_p50"] = {k: num(p50.get(k)) for k in GROUP_KEEP}
        groups[g]["metrics_p95"] = {k: num(p95.get(k)) for k in GROUP_KEEP}
    out["groups"] = groups

    cells = []
    for c in r.get("cells", []):
        cells.append(dict(
            cell=c.get("cell"), group=c.get("group"), family=c.get("family"),
            trials=c.get("trials"), falls=c.get("falls"), pass_rate=c.get("pass_rate"),
            arch=c.get("arch"), not_verified=c.get("not_verified"),
            not_verified_cells=c.get("not_verified_cells"),
            not_verified_reason=c.get("not_verified_reason"),
            guarded_cells=c.get("guarded_cells"),
            guarded_pass_rate=c.get("guarded_pass_rate"),
            guarded_passed=c.get("guarded_passed"),
            guard=c.get("guard"),
            summary={k: ({sk: num(sv) for sk, sv in val.items()}
                         if isinstance(val, dict) else val)
                     for k, val in (c.get("summary") or {}).items()},
        ))
    out["cells"] = cells
    # explicit non-null checks for cascade metrics
    def nonnull(cell, key):
        s = next(x for x in cells if x["cell"] == cell)["summary"].get(key)
        return isinstance(s, dict) and s.get("mean") is not None

    out["checks"] = dict(
        arch_is_cascade=(r.get("arch") == "cascade"),
        metrics_version_ok=(r.get("metrics_version") == "r2-metric-02b"),
        guard_applicable=(pg.get("applicable") is True),
        guard_available=(pg.get("available") is True),
        guard_hash_matches=(pg.get("hash") == guard_sha),
        not_verified_is_sine15=(r.get("not_verified") == ["sine_15"]),
        all_cells_have_yaw_rate_err=all(
            nonnull(c["cell"], "yaw_rate_err") for c in cells),
        all_cells_have_wz_cmd_at_limit_frac=all(
            nonnull(c["cell"], "wz_cmd_at_limit_frac") for c in cells),
        all_cells_have_wz_unsat_over_wmax_frac=all(
            nonnull(c["cell"], "wz_unsat_over_wmax_frac") for c in cells),
    )
    return out


def angle_split(r: dict) -> dict:
    g = (r.get("groups") or {}).get("angle") or {}
    cells = r.get("cells", [])
    raw_rates = [float(c["pass_rate"]) for c in cells if c.get("pass_rate") is not None]
    guarded = [c for c in cells if not c.get("not_verified")]
    guarded_rates = [float(c["pass_rate"]) for c in guarded
                     if c.get("pass_rate") is not None]
    n = len(cells)
    return dict(
        raw_cells=len(cells),
        raw_pass_rate_mean_of_cells=(sum(raw_rates) / len(raw_rates)) if raw_rates else None,
        raw_passed_trials=sum(int(round(c["pass_rate"] * c["trials"])) for c in cells),
        raw_total_trials=sum(int(c["trials"]) for c in cells),
        raw_falls=sum(int(c.get("falls", 0)) for c in cells),
        raw_group_pass_rate=g.get("pass_rate"),
        raw_group_passed=g.get("passed"),
        guarded_cells=len(guarded),
        guarded_pass_rate_mean_of_cells=(sum(guarded_rates) / len(guarded_rates))
        if guarded_rates else None,
        guarded_passed_trials=sum(int(round(c["pass_rate"] * c["trials"])) for c in guarded),
        guarded_total_trials=sum(int(c["trials"]) for c in guarded),
        guarded_falls=sum(int(c.get("falls", 0)) for c in guarded),
        guarded_group_pass_rate=g.get("guarded_pass_rate"),
        guarded_group_passed=g.get("guarded_passed"),
        not_verified_cells=g.get("not_verified_cells"),
    )


def main() -> None:
    course = json.loads((ROOT / "course.json").read_text(encoding="utf-8"))
    guard_raw = (ROOT / "reports" / "team" / "arch" / "profile_guard.json").read_bytes()
    guard_sha = hashlib.sha256(guard_raw).hexdigest()

    full = load(EVAL / "cascade_model99_full.json")
    angle = load(EVAL / "cascade_model99_angle.json")
    old = load(EVAL / "r1_4563_digest.json")

    digest = dict(
        generated_at=__import__("time").strftime("%Y-%m-%d %H:%M:%S"),
        scope="R3-EVAL-02 cascade model_99 diagnostic; CPU-only parse",
        guard_file_sha256=guard_sha,
        evaluator_sha256=hashlib.sha256(
            (ROOT / "evaluate_roller.py").read_bytes()).hexdigest(),
        full=summarise_report(full, course, guard_sha) if full else None,
        angle=dict(summary=summarise_report(angle, course, guard_sha),
                   split=angle_split(angle)) if angle else None,
        old_4563_reference_only=None,
    )

    if old is not None:
        oc = (old.get("angle_diagnostic") or {}).get("cells") or {}
        digest["old_4563_reference_only"] = dict(
            note=("model_4563 is the old heading_error baseline (obs[50]=heading_error); "
                  "NOT cascade. Listed only as a descriptive reference; do not mix "
                  "its numbers into cascade verdicts."),
            raw_14_pass_rate=((old.get("angle_diagnostic") or {}).get("summary") or {}).get(
                "groups", {}).get("angle", {}).get("pass_rate"),
            cells={k: v.get("pass_rate_reconstructed") for k, v in oc.items()},
            guarded_13_pass_rate=0.70,
        )

    out = EVAL / "cascade_model99_digest.json"
    out.write_text(json.dumps(digest, indent=2, ensure_ascii=False), encoding="utf-8")
    print("wrote", out)

    for tag, part in (("FULL", digest["full"]),
                      ("ANGLE", (digest["angle"] or {}).get("summary"))):
        if not part:
            print(tag, "MISSING")
            continue
        print(f"--- {tag} ---")
        print("arch=", part["arch"], "version=", part["metrics_version"],
              "stopped_at=", part["stopped_at"], "gates_ok=",
              part["gates_match_course_json"], "guard_hash_ok=",
              part["guard_hash_matches_file"])
        print("checks=", part["checks"])
        for g, v in part["groups"].items():
            if "pass_rate" in v:
                m = v["metrics_mean"]
                print(" GROUP", g, "pass_rate=", v["pass_rate"], "falls=", v["falls"],
                      "passed=", v["passed"], "cells=", v["cells"],
                      "not_verified=", v["not_verified_cells"],
                      "guarded_cells=", v["guarded_cells"],
                      "guarded_pass_rate=", v["guarded_pass_rate"],
                      "guarded_passed=", v["guarded_passed"])
                keys = [k for k in ("forward_m", "drift_cm", "yaw_drift_deg",
                                    "mean_speed", "speed_err", "yaw_rate_err",
                                    "yaw_rate_err_step_p95", "wz_cmd_at_limit_frac",
                                    "wz_unsat_over_wmax_frac", "lateral_drift_final",
                                    "heading_err_deg", "entry_s", "overshoot_deg",
                                    "rms_deg") if m.get(k) is not None]
                print("  mean:", {k: m[k] for k in keys})
            else:
                print(" GROUP", g, v)
        if tag == "ANGLE":
            print(" split=", digest["angle"]["split"])

    if digest["angle"]:
        print("--- ANGLE per-cell (raw pass_rate; * = not_verified) ---")
        for c in digest["angle"]["summary"]["cells"]:
            s = c["summary"]
            def m(k):
                v = s.get(k)
                return None if not isinstance(v, dict) else v.get("p50")
            print((" *" if c["not_verified"] else "  ") + f"{c['cell']:<12}",
                  "pass=", c["pass_rate"], "falls=", c["falls"],
                  "entry_p50=", m("entry_s"), "over_p50=", m("overshoot_deg"),
                  "rms_p50=", m("rms_deg"), "travel_p50=", m("travel_m"),
                  "h_err_deg=", m("heading_err_deg"),
                  "yaw_err=", m("yaw_rate_err"), "wz_lim=", m("wz_cmd_at_limit_frac"))


if __name__ == "__main__":
    main()
