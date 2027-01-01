"""R23C H5 portable balance branch. Only the train command updates the controller."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace

from common import ROOT, read, save, sha
import h5_assets
import h5_progress as progress
from h5_progress import AUDIT, BUNDLE, EXPORT, HEAD, RESET, RUNS, SELECTED, WORK
from v12.robust import quiet

SHARE = .10


def check_package():
    records = (ROOT / "SHA256SUMS").read_text("utf8").splitlines()
    for record in records:
        expected, name = record.split("  ", 1)
        path = ROOT / name
        if (not path.resolve().is_relative_to(ROOT) or path.is_symlink()
                or not path.is_file() or sha(path) != expected):
            raise ValueError(f"Package checksum failed: {name}")
    print("PACKAGE OK", len(records), "files")


def parity(folder, bundle, pace):
    from v12.robust import active_parity as ap
    w = ap.read_weights(folder / "balance.json", "balance")
    result = ap.verify("balance", w, bundle, pace)
    if result["frames"] != 562 or result["active"] == 0:
        raise ValueError("Incomplete parity test")
    print("PARITY OK", result["frames"], "frames, max goal error",
          f"{result['max_goal_rad']:.3g} rad")
    return result


def check(probe=False):
    from v12.robust import relief, verify_relief, active_runtime
    from v12.robust.active_policy import read_weights, SHAPE
    import numpy as np
    reset = read(RESET)
    pace = quiet.Budget(SHARE)
    parity(SELECTED, BUNDLE, pace)
    session = relief.ReliefSession(pace)
    m = session.sim.m
    if (session.hashes != reset["hashes"] or verify_relief.robot(m) != reset["robot"]
            or (m.nu, m.nmesh, m.nhfielddata) != (14, 22, 6561)):
        raise ValueError("BAM, R23C geometry or terrain differs")
    print("MODEL OK 14 actuators, 22 contact meshes, 81x81 height field")
    if not probe:
        return
    case = relief.case("reset", 83)
    row = session.roll(case, np.zeros(SHAPE), observe=relief.FootTape(), raw_base=True)
    if row != reset["trials"][0]:
        raise ValueError("Fixed 3050 simulation differs from the archived replay. Check the runtime.")
    print("REPLAY OK 3050", row["motion_sha"])
    w = read_weights(SELECTED / "balance.json", "balance")
    actor = active_runtime.Combined(BUNDLE, "balance", w)
    h3 = active_runtime.audit_roll(session, case, w, actor, observe=relief.FootTape())
    if h3["pair"] != row["pair"]:
        raise ValueError("Replay pair changed")
    for name, result in (("3050", row), ("H3", h3)):
        print(name, "one reset case only, pass", result["passed"],
              "strict", result["strict"], "max drift (m)", result["max_drift_m"])


def export():
    from v12.robust import active_export, active_runtime
    if progress.status()["status"] != "complete":
        raise ValueError("H5 has not reached 128 verified pairs")
    if not EXPORT.exists():
        with tempfile.TemporaryDirectory(dir=RUNS) as temp:
            folder = Path(temp) / "onnx"
            orig = sys.argv
            try:
                sys.argv = ["active_export", "--fit", str(WORK), "--out", str(folder)]
                active_export.main()
            finally:
                sys.argv = orig
            parity(WORK, folder, quiet.Budget(SHARE))
            folder.rename(EXPORT)
    else:
        parity(WORK, EXPORT, quiet.Budget(SHARE))
    for task in ("rise", "balance"):
        w = active_export.read_weights(WORK / (task + ".json"), task)
        active_runtime.Combined(EXPORT, task, w)
    print("EXPORT OK runs/onnx")


def audit():
    from v12.robust import steady_audit
    export()
    summaries = {}
    for group in ("standard", "uneven"):
        report = AUDIT / (group + ".json")
        done = report.exists() and read(report)["status"] == "complete"
        args = SimpleNamespace(group=group, fit=SELECTED, bundle=BUNDLE, more_fit=WORK,
                               more_bundle=EXPORT, out=AUDIT, share=SHARE, prior=None,
                               check=done, resume=report.exists() and not done)
        steady_audit.run(args)
        if not done:
            args.check, args.resume = True, False
            steady_audit.run(args)
        summaries[group] = read(report)["summary"]
    result = dict(scope="balance-only development comparison", groups=summaries,
                  blockers=steady_audit.blockers(summaries),
                  source={g: sha(AUDIT / (g + ".json")) for g in summaries})
    save(AUDIT / "balance_summary.json", result)
    print("BALANCE ONLY runs/audit/balance_summary.json  blockers:", result["blockers"])


def long_test():
    from v12.robust import handoff
    export()
    report = AUDIT / "rise_to_balance.json"
    orig = sys.argv
    try:
        sys.argv = ["handoff", "--fit", str(WORK), "--bundle", str(EXPORT),
                    "--out", str(report), "--share", str(SHARE)]
        if report.exists():
            sys.argv += ["--check" if read(report)["status"] == "complete" else "--resume"]
        handoff.main()
    finally:
        sys.argv = orig


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", nargs="?", default="status", choices=(
        "setup", "check", "probe", "status", "train", "export", "audit", "handoff", "pack", "restore"))
    p.add_argument("archive", nargs="?", type=Path, help="H5 progress ZIP for restore")
    p.add_argument("--base", type=Path, help="setup only: local path to Pollen model_2999.pt")
    a = p.parse_args()
    if (a.command == "restore") != bool(a.archive) or (a.base and a.command != "setup"):
        p.error("Use setup [--base PATH] or restore ZIP. Other commands have no arguments.")
    quiet.SHARED_PC = True
    check_package()
    if a.command == "status":
        progress.status()
        return
    with progress.exclusive():
        if a.command == "pack":
            progress.pack()
            return
        if a.command == "restore":
            progress.restore(a.archive)
            return
        h5_assets.ensure(install=a.command == "setup", path=a.base)
        quiet.restrict()
        if a.command in ("setup", "check", "probe"):
            check(a.command == "probe")
            progress.status()
            print("READY. No training started.")
        elif a.command == "train":
            check()
            progress.train(SHARE)
        elif a.command == "export":
            export()
        elif a.command == "audit":
            audit()
        elif a.command == "handoff":
            long_test()


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, InterruptedError):
        print("STOPPED. Last complete pair is retained. No background job.", file=sys.stderr)
        sys.exit(130)
    except Exception as exc:
        print(type(exc).__name__ + ": " + str(exc), file=sys.stderr)
        sys.exit(1)
