"""CPU-only digest for R3-EVAL-03: cascade speed model_298 vs model_99 vs 4563.

Reads:
  - reports/eval/cascade_speed_model298_{full,angle}.json   (this task)
  - reports/eval/cascade_model99_{full,angle}.json          (R3-EVAL-02 baseline)
  - reports/eval/r1_4563_digest.json                        (old heading_error baseline)
Writes reports/eval/cascade_speed_model298_digest.json.  No simulator/GPU.

Old 4563 is kept in a clearly separated "reference_only" block: different
architecture (obs[50]=heading_error), training, and reward; never mixed into
cascade verdicts.  model_99 vs model_298 are both cascade, so comparing them is
legitimate (same env/gates/evaluator), though both remain diagnostic.
"""
from __future__ import annotations

import hashlib
import json

import r3_cascade_digest as base

ROOT = base.ROOT
EVAL = base.EVAL


def cell_of(part: dict, name: str):
    for c in (part or {}).get("cells", []):
        if c["cell"] == name:
            return c
    return None


def mean_of(cell: dict, key: str):
    if not cell:
        return None
    v = (cell.get("summary") or {}).get(key)
    return None if not isinstance(v, dict) else v.get("mean")


def stat_of(cell: dict, key: str, stat: str):
    if not cell:
        return None
    v = (cell.get("summary") or {}).get(key)
    return None if not isinstance(v, dict) else v.get(stat)


def full_brief(part: dict) -> dict:
    if not part:
        return None
    g = part.get("groups", {})
    stand = cell_of(part, "stand")
    straight = cell_of(part, "straight5m")
    speed = cell_of(part, "speed03")
    return dict(
        stopped_at=part.get("stopped_at"),
        groups={k: (dict(pass_rate=v["pass_rate"], falls=v["falls"],
                         passed=v["passed"], cells=v.get("cells"))
                    if "pass_rate" in v else v)
                for k, v in g.items()},
        stand=dict(pass_rate=(g.get("stand") or {}).get("pass_rate"),
                   falls=(g.get("stand") or {}).get("falls"),
                   drift_cm_mean=mean_of(stand, "drift_cm"),
                   drift_cm_p95=stat_of(stand, "drift_cm", "p95"),
                   drift_cm_max=stat_of(stand, "drift_cm", "max"),
                   yaw_drift_deg_mean=mean_of(stand, "yaw_drift_deg"),
                   yaw_drift_deg_max=stat_of(stand, "yaw_drift_deg", "max"),
                   yaw_rate_err_mean=mean_of(stand, "yaw_rate_err")),
        straight=dict(pass_rate=(g.get("straight") or {}).get("pass_rate"),
                      falls=(g.get("straight") or {}).get("falls"),
                      forward_m_mean=mean_of(straight, "forward_m"),
                      forward_m_p50=stat_of(straight, "forward_m", "p50"),
                      forward_m_p95=stat_of(straight, "forward_m", "p95"),
                      forward_m_max=stat_of(straight, "forward_m", "max"),
                      vx_mean=mean_of(straight, "vx_mean"),
                      speed_err_mean=mean_of(straight, "speed_err"),
                      heading_err_deg_mean=mean_of(straight, "heading_err_deg"),
                      lateral_drift_final_mean=mean_of(straight, "lateral_drift_final"),
                      yaw_rate_err_mean=mean_of(straight, "yaw_rate_err"),
                      yaw_rate_err_step_p95_mean=mean_of(straight, "yaw_rate_err_step_p95")),
        speed03=dict(pass_rate=(g.get("speed") or {}).get("pass_rate"),
                     mean_speed=mean_of(speed, "mean_speed"),
                     mean_speed_signed=mean_of(speed, "mean_speed_signed"),
                     speed_err_tail=mean_of(speed, "speed_err_tail")),
    )


def angle_brief(part: dict, split: dict) -> dict:
    if not part:
        return None
    g = (part.get("groups") or {}).get("angle") or {}
    m = g.get("metrics_mean") or {}
    p95 = g.get("metrics_p95") or {}
    per = {}
    for c in part.get("cells", []):
        s = c.get("summary") or {}
        per[c["cell"]] = dict(
            pass_rate=c.get("pass_rate"), falls=c.get("falls"),
            not_verified=c.get("not_verified"),
            entry_s_p50=(s.get("entry_s") or {}).get("p50"),
            overshoot_deg_p50=(s.get("overshoot_deg") or {}).get("p50"),
            rms_deg_p50=(s.get("rms_deg") or {}).get("p50"),
            travel_m_p50=(s.get("travel_m") or {}).get("p50"),
            heading_err_deg_mean=(s.get("heading_err_deg") or {}).get("mean"),
            yaw_rate_err_mean=(s.get("yaw_rate_err") or {}).get("mean"),
            yaw_rate_err_step_p95_mean=(s.get("yaw_rate_err_step_p95") or {}).get("mean"),
            wz_sat_frac_mean=(s.get("wz_sat_frac") or {}).get("mean"),
            wz_unsat_over_wmax_frac_mean=(s.get("wz_unsat_over_wmax_frac") or {}).get("mean"),
            wz_cmd_at_limit_frac_mean=(s.get("wz_cmd_at_limit_frac") or {}).get("mean"),
        )
    return dict(
        split=split,
        raw_pass_rate=g.get("pass_rate"), raw_passed=g.get("passed"),
        guarded_pass_rate=g.get("guarded_pass_rate"),
        guarded_passed=g.get("guarded_passed"),
        not_verified_cells=g.get("not_verified_cells"),
        group_metrics=dict(
            yaw_rate_err_mean=m.get("yaw_rate_err"),
            yaw_rate_err_p95=p95.get("yaw_rate_err"),
            yaw_rate_err_step_p95_mean=m.get("yaw_rate_err_step_p95"),
            wz_sat_frac_mean=m.get("wz_sat_frac"),
            wz_unsat_over_wmax_frac_mean=m.get("wz_unsat_over_wmax_frac"),
            wz_cmd_at_limit_frac_mean=m.get("wz_cmd_at_limit_frac"),
            heading_err_deg_mean=m.get("heading_err_deg"),
            speed_err_mean=m.get("speed_err"),
            entry_s_mean=m.get("entry_s"), overshoot_deg_mean=m.get("overshoot_deg"),
            rms_deg_mean=m.get("rms_deg"), travel_m_mean=m.get("travel_m"),
            travel_m_p50=(g.get("metrics_p50") or {}).get("travel_m"),
            mae_final_deg_mean=m.get("mae_final_deg"),
        ),
        cells=per,
    )


def main() -> None:
    course = json.loads((ROOT / "course.json").read_text(encoding="utf-8"))
    guard_sha = hashlib.sha256(
        (ROOT / "reports" / "team" / "arch" / "profile_guard.json").read_bytes()
    ).hexdigest()

    new_full = base.load(EVAL / "cascade_speed_model298_full.json")
    new_angle = base.load(EVAL / "cascade_speed_model298_angle.json")
    m99_full = base.load(EVAL / "cascade_model99_full.json")
    m99_angle = base.load(EVAL / "cascade_model99_angle.json")
    old = base.load(EVAL / "r1_4563_digest.json")

    nf = base.summarise_report(new_full, course, guard_sha) if new_full else None
    na = base.summarise_report(new_angle, course, guard_sha) if new_angle else None
    n9f = base.summarise_report(m99_full, course, guard_sha) if m99_full else None
    n9a = base.summarise_report(m99_angle, course, guard_sha) if m99_angle else None

    digest = dict(
        generated_at=__import__("time").strftime("%Y-%m-%d %H:%M:%S"),
        scope="R3-EVAL-03 cascade speed model_298 diagnostic; CPU-only parse",
        guard_file_sha256=guard_sha,
        evaluator_sha256=hashlib.sha256(
            (ROOT / "evaluate_roller.py").read_bytes()).hexdigest(),
        model_298=dict(
            full=nf,
            angle=dict(summary=na, split=base.angle_split(new_angle)) if new_angle else None,
        ),
        model_99=dict(
            full=n9f,
            angle=dict(summary=n9a, split=base.angle_split(m99_angle)) if m99_angle else None,
        ),
        comparison=dict(
            full=dict(model_298=full_brief(nf), model_99=full_brief(n9f),
                      old_4563_reference_only=None),
            angle=dict(
                model_298=angle_brief(na, base.angle_split(new_angle)) if na else None,
                model_99=angle_brief(n9a, base.angle_split(m99_angle)) if n9a else None,
                old_4563_reference_only=None,
            ),
        ),
    )

    # old 4563 heading_error baseline (reference only, NOT cascade)
    if old is not None:
        fg = old.get("full_gate") or {}
        fcells = fg.get("cells") or {}
        stars = fcells.get("straight5m", {}).get("metrics", {}).get("forward_m", {})
        stand_m = fcells.get("stand", {}).get("metrics", {})
        old_full = dict(
            stopped_at=(fg.get("summary") or {}).get("stopped_at"),
            stand_pass_rate=(fg.get("summary") or {}).get("groups", {}).get("stand", {}).get("pass_rate"),
            stand_drift_cm_mean=(stand_m.get("drift_cm") or {}).get("mean"),
            stand_yaw_drift_deg_mean=(stand_m.get("yaw_drift_deg") or {}).get("mean"),
            straight_pass_rate=(fg.get("summary") or {}).get("groups", {}).get("straight", {}).get("pass_rate"),
            straight_forward_m_mean=stars.get("mean"),
            straight_forward_m_p95=stars.get("p95"),
            straight_forward_m_max=stars.get("max"),
            speed03_mean_speed=(fg.get("summary") or {}).get("groups", {}).get("speed", {}).get("metrics", {}).get("mean_speed"),
        )
        oc = (old.get("angle_diagnostic") or {}).get("cells") or {}
        old_cells = {k: v.get("pass_rate_reconstructed") for k, v in oc.items()}
        old_guarded = [v for k, v in old_cells.items()
                       if k != "sine_15" and v is not None]
        old_angle = dict(
            raw_14_pass_rate=((old.get("angle_diagnostic") or {}).get("summary") or {}).get("groups", {}).get("angle", {}).get("pass_rate"),
            guarded_13_pass_rate=(sum(old_guarded) / len(old_guarded)) if old_guarded else None,
            cells=old_cells,
        )
        digest["comparison"]["full"]["old_4563_reference_only"] = old_full
        digest["comparison"]["angle"]["old_4563_reference_only"] = old_angle

    out = EVAL / "cascade_speed_model298_digest.json"
    out.write_text(json.dumps(digest, indent=2, ensure_ascii=False), encoding="utf-8")
    print("wrote", out)

    for tag, part in (("FULL", nf),
                      ("ANGLE", na)):
        if not part:
            print(tag, "MISSING")
            continue
        print(f"--- {tag} checks ---")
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
                keys = [k for k in ("drift_cm", "yaw_drift_deg", "forward_m", "vx_mean",
                                    "mean_speed", "speed_err", "yaw_rate_err",
                                    "yaw_rate_err_step_p95", "wz_cmd_at_limit_frac",
                                    "wz_unsat_over_wmax_frac", "lateral_drift_final",
                                    "heading_err_deg", "entry_s", "overshoot_deg",
                                    "rms_deg") if m.get(k) is not None]
                print("  mean:", {k: m[k] for k in keys})
            else:
                print(" GROUP", g, v)
        if tag == "ANGLE":
            print(" split=", digest["model_298"]["angle"]["split"])

    print("--- COMPARISON full (298 vs 99 vs 4563 ref) ---")
    cmp_full = digest["comparison"]["full"]
    for k in ("model_298", "model_99"):
        print(k, json.dumps(cmp_full[k], ensure_ascii=False))
    print("old_4563_reference_only", json.dumps(cmp_full.get("old_4563_reference_only"), ensure_ascii=False))
    ca = digest["comparison"]["angle"]
    if ca.get("model_298"):
        for k in ("model_298", "model_99"):
            x = ca[k]
            if x:
                print("ANGLE", k, "raw=", x["raw_pass_rate"], "guarded=", x["guarded_pass_rate"],
                      "split=", x["split"], "gm=", {kk: x["group_metrics"][kk] for kk in (
                          "yaw_rate_err_mean", "yaw_rate_err_step_p95_mean",
                          "wz_cmd_at_limit_frac_mean", "heading_err_deg_mean",
                          "entry_s_mean", "rms_deg_mean", "travel_m_mean")})
        print("old_4563 angle ref:", {k: v for k, v in (ca.get("old_4563_reference_only") or {}).items() if k != "cells"})
        if digest["model_298"]["angle"]:
            print("--- model_298 angle per-cell ---")
            for c in digest["model_298"]["angle"]["summary"]["cells"]:
                s = c["summary"]
                def m(k):
                    v = s.get(k)
                    return None if not isinstance(v, dict) else v.get("p50")
                print((" *" if c["not_verified"] else "  ") + f"{c['cell']:<12}",
                      "pass=", c["pass_rate"], "falls=", c["falls"],
                      "entry_p50=", m("entry_s"), "over_p50=", m("overshoot_deg"),
                      "rms_p50=", m("rms_deg"), "travel_p50=", m("travel_m"),
                      "yaw_err=", m("yaw_rate_err"), "wz_lim=", m("wz_cmd_at_limit_frac"))


if __name__ == "__main__":
    main()
