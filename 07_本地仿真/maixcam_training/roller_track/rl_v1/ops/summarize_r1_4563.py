"""CPU-only digest for R1-EVAL-01 / R1-SPEED-01 outputs (no simulator, no GPU).

Reads the new / existing evaluation artifacts and writes
reports/eval/r1_4563_digest.json. It never modifies the source JSON/logs.

Why a parser: evaluate_roller.py prints per-cell metric vectors to stdout but
deliberately excludes the per-trial ``pass`` array, and its JSON only stores
group aggregates. For cells with falls == 0 the per-trial pass flag is exactly
reconstructable from the printed metrics + course.json gate thresholds. For
cells with falls > 0 only an upper bound is reconstructable (which trial fell is
not printed); the authoritative group pass_rate is kept from the JSON.
"""
from __future__ import annotations

import ast
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
EVAL = ROOT / "reports" / "eval"
SPEED = ROOT / "reports" / "team" / "speed"

ANGLE_CELLS = (
    [f"step_{side}_{deg}" for deg in (3, 5, 10, 15, 25) for side in ("L", "R")]
    + ["reverse_15", "ramp_15", "sine_15", "s_curve_15"]
)
PATTERN_CELLS = {"reverse_15", "ramp_15", "sine_15", "s_curve_15"}
FAMILY = {"stand": "stand", "straight5m": "progress", "speed03": "speed"}
for c in ANGLE_CELLS:
    FAMILY[c] = "pattern" if c in PATTERN_CELLS else "heading"

# course.json gate constants (read from file below, not hard-coded silently)
COURSE = json.loads((ROOT / "course.json").read_text(encoding="utf-8"))
GATES = COURSE["gates"]
SETTLE_BAND = float(GATES["settle_band_deg"])
SETTLE_S = float(GATES["settle_s"])
OVERSHOOT = float(GATES["overshoot_deg"])
PATTERN_RMS = 4.0 * SETTLE_BAND
MOVED = 0.10


def parse_log(path: Path) -> dict:
    """Return {cell: printed dict} for every evaluate cell line in the log."""
    out = {}
    if not path.exists():
        return out
    rx = re.compile(r"^([A-Za-z0-9_]+) (\{.*\})\s*$")
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        m = rx.match(line.strip())
        if not m or m.group(1) not in FAMILY:
            continue
        try:
            d = ast.literal_eval(m.group(2))
        except Exception:
            try:
                d = ast.literal_eval(m.group(2).replace("nan", "None"))
            except Exception:
                continue
        out[m.group(1)] = d
    return out


def stats(values) -> dict:
    import numpy as np
    a = np.asarray(values, dtype=float)
    return dict(n=int(a.size), mean=round(float(a.mean()), 4),
                median=round(float(np.median(a)), 4),
                p95=round(float(np.percentile(a, 95)), 4),
                min=round(float(a.min()), 4), max=round(float(a.max()), 4))


def cell_pass(cell: str, d: dict) -> dict:
    """Reconstruct per-trial pass from printed metrics; exact iff falls == 0."""
    fam = FAMILY[cell]
    falls = int(d.get("falls", 0))
    trials = int(d.get("trials", 0))
    if fam == "stand":
        drift = [float(v) for v in d["drift_cm"]]
        yaw = [float(v) for v in d["yaw_drift_deg"]]
        ok = [dr < 5.0 and yw < 12.0 for dr, yw in zip(drift, yaw)]
        rule = "no_fall & drift<5cm & yaw_drift<12deg"
        detail = dict(n_drift_ok=sum(dr < 5.0 for dr in drift),
                      n_yaw_ok=sum(yw < 12.0 for yw in yaw))
    elif fam == "progress":
        fwd = [float(v) for v in d["forward_m"]]
        ok = [f >= 5.0 - 1e-6 for f in fwd]
        rule = "no_fall & forward_m>=5.0"
        detail = dict(n_forward_ok=sum(ok))
    elif fam == "speed":
        sp = [float(v) for v in d["mean_speed"]]
        ok = [s >= 0.30 - 0.02 for s in sp]
        rule = "no_fall & mean_speed>=0.28 (target 0.30-0.02)"
        detail = dict(n_speed_ok=sum(ok))
    elif fam == "heading":
        moved = [float(v) for v in d["travel_m"]]
        entry = [float(v) for v in d["entry_s"]]
        over = [float(v) for v in d["overshoot_deg"]]
        ok = [mv > MOVED and en <= SETTLE_S and ov <= OVERSHOOT
              for mv, en, ov in zip(moved, entry, over)]
        rule = (f"no_fall & moved>{MOVED} & entry<={SETTLE_S}s "
                f"& overshoot<={OVERSHOOT}deg")
        detail = dict(n_moved_ok=sum(mv > MOVED for mv in moved),
                      n_entry_ok=sum(en <= SETTLE_S for en in entry),
                      n_overshoot_ok=sum(ov <= OVERSHOOT for ov in over))
    else:  # pattern
        moved = [float(v) for v in d["travel_m"]]
        rms = [float(v) for v in d["rms_deg"]]
        ok = [mv > MOVED and r <= PATTERN_RMS for mv, r in zip(moved, rms)]
        rule = (f"no_fall & moved>{MOVED} & rms<={PATTERN_RMS:g}deg "
                f"(provisional assumption, no course.json gate)")
        detail = dict(n_moved_ok=sum(mv > MOVED for mv in moved),
                      n_rms_ok=sum(r <= PATTERN_RMS for r in rms))

    if falls == 0:
        pass_rate = float(sum(ok)) / trials if trials else None
        exact = True
    else:
        pass_rate = None
        exact = False
    upper = float(sum(ok)) / trials if trials else None
    metrics = {}
    for k, v in d.items():
        if k in ("cell", "family", "falls", "trials", "reachable", "gate"):
            continue
        if isinstance(v, list) and v and isinstance(v[0], (int, float)):
            metrics[k] = stats(v)
    return dict(cell=cell, family=fam, trials=trials, falls=falls,
                rule=rule, pass_rate_reconstructed=pass_rate,
                pass_rate_exact=exact,
                pass_rate_upper_bound_if_falls=upper if not exact else None,
                criteria_counts=detail, metrics=metrics,
                gate_note=d.get("gate"))


def group_view(report: dict) -> dict:
    if not report:
        return None
    groups = {}
    for name, g in report.get("groups", {}).items():
        if "pass_rate" in g:
            groups[name] = dict(pass_rate=g.get("pass_rate"),
                                falls=g.get("falls"),
                                passed=g.get("passed"),
                                cells=g.get("cells"),
                                metrics=g.get("metrics"))
        else:
            groups[name] = g
    return dict(checkpoint=report.get("checkpoint"), seed=report.get("seed"),
                trials=report.get("trials"), stopped_at=report.get("stopped_at"),
                speed_map=report.get("speed_map"), gates=report.get("gates"),
                hardware_approved=report.get("hardware_approved"),
                vision=report.get("vision"), groups=groups)


def load_json(path: Path):
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    full = load_json(EVAL / "gate_low_4563_full.json")
    speed_existing = load_json(EVAL / "gate_low_4563_speed.json")
    angle = load_json(EVAL / "gate_low_4563_angle.json")
    curve = load_json(SPEED / "speed_curve_4563.json")
    full_log = parse_log(EVAL / "gate_low_4563_full.log")
    speed_log = parse_log(EVAL / "gate_low_4563_speed.log")
    angle_log = parse_log(EVAL / "gate_low_4563_angle.log")

    # gate thresholds / course unchanged check (compare JSON gates to course.json)
    threshold_ok = {}
    for tag, rep in (("full", full), ("speed_existing", speed_existing),
                     ("angle", angle)):
        threshold_ok[tag] = None if rep is None else (rep.get("gates") == GATES)

    digest = dict(
        generated_at=__import__("time").strftime("%Y-%m-%d %H:%M:%S"),
        scope="R1-EVAL-01 + R1-SPEED-01 digest; CPU-only parse of existing logs",
        course_json_gates=GATES,
        gates_match_course_json=threshold_ok,
        full_gate=dict(
            summary=group_view(full),
            cells={c: cell_pass(c, d) for c, d in full_log.items()},
        ),
        speed_gate_existing=dict(
            summary=group_view(speed_existing),
            cells={c: cell_pass(c, d) for c, d in speed_log.items()},
        ),
        angle_diagnostic=dict(
            summary=group_view(angle),
            cells={c: cell_pass(c, d) for c, d in angle_log.items()},
            note=("--groups angle is a DIAGNOSTIC run: it does not check the "
                  "stand/straight prerequisites and cannot replace the default "
                  "full ladder."),
        ),
        speed_curve=curve,
        not_run=[
            "full-gate 'track' group (ladder stopped at speed)",
            "full-gate 'angle' group inside the ladder (skipped_prereq at speed; "
            "measured separately only as --groups angle diagnostic)",
            "vision channel (--vision) / track / arc",
            "slick/ice DR bands, dry/wet mix, band-sampled DR (play=True pins low at midpoint)",
            "deterministic push recovery, accelerate cell, Unity lap, 2 m/s, real hardware",
        ],
    )
    out = EVAL / "r1_4563_digest.json"
    out.write_text(json.dumps(digest, indent=2, ensure_ascii=False), encoding="utf-8")
    print("wrote", out)
    for tag, view in (("full_gate", digest["full_gate"]),
                      ("speed_existing", digest["speed_gate_existing"]),
                      ("angle_diagnostic", digest["angle_diagnostic"])):
        s = view["summary"]
        print(tag, "stopped_at=", None if s is None else s.get("stopped_at"))
        if s:
            for g, v in s["groups"].items():
                print(" ", g, v if "pass_rate" not in v else
                      dict(pass_rate=v["pass_rate"], falls=v["falls"],
                           passed=v["passed"], cells=v["cells"],
                           mean_speed=(v.get("metrics") or {}).get("mean_speed")))
    if curve:
        for r in curve["levels"]:
            print("curve drive=%.2f mean=%.4f p50=%.4f p95=%.4f falls=%d pass_rate=%.2f" % (
                r["drive"], r["mean_speed"], r["p50_speed"], r["p95_speed"],
                r["falls"], r["pass_rate"]))


if __name__ == "__main__":
    main()
