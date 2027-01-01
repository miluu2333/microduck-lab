"""Public R23C H4 entry point. Defaults to read-only verification, CPU only."""
import argparse
import os
import shutil
import sys
import tempfile
import zipfile
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

from common import MODEL, ROOT, read, sha

import numpy as np

from actor import RecurrentDuck
from world import HD, Sim
from v12.robust import quiet, retry_fit
from v12.robust.base import AXES, V11_SHA, check_stop
from v12.robust.native import V11
from v12.robust.protocol import BASE_SHA, DT
from v12.robust.quiet_fit import Session
from v12.robust.r23c import replay_model

HEAD = ROOT / "v12/robust/head_v2"
SEED = HEAD / "paused_h4"
RUNS = ROOT / "runs"
WORK = RUNS / "h4"
START = 103
TOTAL = 149


def require(ok, message):
    if not ok:
        raise ValueError(message)


def check_files():
    for line in (ROOT / "SHA256SUMS").read_text("utf-8").splitlines():
        digest, rel = line.split("  ", 1)
        path = ROOT / rel
        require(path.resolve().is_relative_to(ROOT) and path.is_file()
                and sha(path) == digest, f"Missing or changed file: {rel}")


def settings(out=WORK, share=0.10):
    return SimpleNamespace(fit=HEAD/"selected", hips=HEAD/"hips", rescue=HEAD/"rescue",
                           seed=8772, fresh=120, out=out, share=share, resume=True, check=False)


def verify(folder):
    """Reconstruct recorded updates only. Does not call fit, roll or write model data."""
    args = settings(folder)
    meta, initial = retry_fit.setup(args)
    base = read(SEED / "updates.json")
    doc = read(folder / "updates.json")
    count = len(doc["episodes"])
    require(len(base["episodes"]) == START and len(meta["order"]) == TOTAL
            and meta["order"][START] == 172602 and len(base["history"]) == 6,
            "Unexpected source revision")
    require(START <= count <= TOTAL and doc["episodes"][:START] == base["episodes"]
            and doc["history"][:6] == base["history"], "Progress is not from this H4 run")
    require(doc["status"] in ("running", "complete"), "Invalid checkpoint status")
    final = doc["status"] == "complete"
    w, batch, used = retry_fit.verify(meta, initial, doc, folder, final=final)
    if final:
        retry_fit.write_pick(folder, args.fit, w, meta, True)
    return doc, meta, used, [r["block"] for r in batch]


def report(state):
    doc, meta, used, pending = state
    n = len(doc["episodes"])
    print(f"OK  H4 {n}/{TOTAL}  updates={len(doc['history'])}  eligible={used}  pending={pending}")
    if n < TOTAL:
        print(f"NEXT  start={n+1}  block={meta['order'][n]}")
    else:
        print("COMPLETE" if doc["status"] == "complete" else "Run resume to finalize the saved results.")


class RiseSession(Session):
    """Only instantiate the controller used by retry_fit.rollout. No balance calls."""
    def __init__(self, pace, search=False):
        require(not search, "Only native H4 replay is supported")
        self.pace = pace
        self.pace.check()
        require(sha(V11) == V11_SHA, "V11R SHA-256 mismatch")
        self.sim = Sim(fast=False, source="scene", compiled=replay_model())
        rise = RecurrentDuck(V11)
        self.teachers = {"rise": rise}
        # Keep the historical experiment signature. The velstand field is an
        # inherited config ID, not a local file check. Only V11R runs in H4.
        self.hashes = {p.name: sha(p) for p in (MODEL/"robot.xml", MODEL/"scene.xml", HD)}
        self.hashes.update(v11r=V11_SHA, velstand=BASE_SHA)
        require(tuple(self.sim.names) == tuple(rise.joints) == AXES
                and self.sim.m.nu == 14 and self.sim.m.nmesh == 22
                and np.isclose(self.sim.m.opt.timestep * 4, DT), "R23C model mismatch")
        self.pace.check()


def check_model(meta):
    # Compile the collision model and test a single inference. No physics steps.
    # A stop marker prohibits training; it need not prevent reading a checkpoint.
    s = RiseSession(SimpleNamespace(check=lambda: None))
    require(meta["hashes"] == s.hashes, "Unexpected source or model identity")
    u = s.teachers["rise"](s.sim)
    require(u.shape == (14,) and np.isfinite(u).all(), "Invalid V11R inference")
    print("OK  CPU / native BAM / V11R / 22 meshes / 14 axes / 50 Hz. No training.")


def file_list(doc):
    names = ["updates.json"] + [f"rise_{i+1:04d}.json" for i in range(len(doc["history"]))]
    if doc["status"] == "complete":
        names += ["rise.json", "balance.json", "hips.json", "rescue.json"]
    return names


@contextmanager
def exclusive():
    # OS lock is automatically released when the terminal exits.
    RUNS.mkdir(exist_ok=True)
    with (RUNS / ".h4.lock").open("a+b") as handle:
        handle.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as e:
            raise RuntimeError("H4 is busy. Stop the other process before importing or exporting.") from e
        yield


def prepare(archive=None):
    require(not WORK.exists(), "runs/h4 already exists. Use a fresh extraction to restore progress.")
    with tempfile.TemporaryDirectory(dir=RUNS) as temp:
        folder = Path(temp)/"h4"
        if archive is None:
            shutil.copytree(SEED, folder)
        else:
            folder.mkdir()
            with zipfile.ZipFile(archive) as z:
                entries = z.infolist()
                require(len(entries) <= 32 and len(set(z.namelist())) == len(entries)
                        and sum(i.file_size for i in entries) <= 8*1024*1024, "Invalid progress archive")
                allowed = set(file_list(read(SEED / "updates.json")))
                allowed.update(f"rise_{i:04d}.json" for i in range(7, 26))
                allowed.update(("rise.json", "balance.json", "hips.json", "rescue.json"))
                require(set(z.namelist()) <= allowed, "Only H4 progress JSON files are allowed")
                for item in entries:
                    (folder/item.filename).write_bytes(z.read(item))
        state = verify(folder)
        require(set(file_list(state[0])) == {p.name for p in folder.iterdir()}, "Incomplete progress archive")
        folder.rename(WORK)
        report(state)


def pack():
    folder = WORK if WORK.exists() else SEED
    state = verify(folder)
    doc = state[0]
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    dest = ROOT / f"R23C-progress-{len(doc['episodes'])}-{stamp}.zip"
    with zipfile.ZipFile(dest, "x", zipfile.ZIP_DEFLATED) as z:
        for name in file_list(doc):
            z.write(folder/name, name)
    with zipfile.ZipFile(dest) as z:
        require(z.testzip() is None and all(z.read(n) == (folder/n).read_bytes()
                                           for n in file_list(doc)), "Backup mismatch")
    report(state)
    print("BACKUP", dest, "\nSHA256", sha(dest))


def resume(args):
    check_stop()
    if args.shared_pc:
        quiet.SHARED_PC = True
        share = 0.10
        print("Shared PC: one CPU world, 10% of one logical core; no temperature telemetry.")
    else:
        quiet.SENSOR = args.sensor.resolve()
        require(quiet.thermal() is not None, "Missing, invalid or stale temperature sensor")
        share = 0.25
    if not WORK.exists():
        prepare()
    state = verify(WORK)
    if state[0]["status"] == "complete":
        report(state)
        return
    # Select the rise-only runtime without changing the byte-checked optimizer.
    original = retry_fit.Session
    try:
        retry_fit.Session = RiseSession
        retry_fit.fit(settings(share=share))
    finally:
        retry_fit.Session = original
    report(verify(WORK))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="command")
    sub.add_parser("check", help="verify the saved state and load V11R, without training")
    sub.add_parser("prepare", help="copy the seed to runs/h4, without training")
    sub.add_parser("pack", help="zip verified progress only")
    sub.add_parser("restore", help="restore a progress zip into a fresh folder").add_argument("zip", type=Path)
    choice = sub.add_parser("resume", help="explicitly continue H4 in a single CPU world")
    guard = choice.add_mutually_exclusive_group(required=True)
    guard.add_argument("--shared-pc", action="store_true", help="no sensor, cap at 10%% of one core")
    guard.add_argument("--sensor", type=Path, help="fresh CPU temperature text file")
    args = cli.parse_args()
    check_files()
    if args.command in (None, "check"):
        state = verify(WORK if WORK.exists() else SEED)
        report(state)
        check_model(state[1])
        return
    with exclusive():
        if args.command == "pack":
            pack()
        elif args.command in ("restore", "prepare"):
            prepare(getattr(args, "zip", None))
        elif args.command == "resume":
            resume(args)


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, InterruptedError):
        sys.exit("Stopped. The last complete draw remains saved. Use check, then pack.")
    except (ValueError, RuntimeError, OSError, KeyError, zipfile.BadZipFile) as exc:
        sys.exit(f"H4: {exc}")
