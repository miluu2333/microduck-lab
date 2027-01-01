"""Single-writer, verified continuation of H5. Backups contain data only."""
from contextlib import contextmanager
from datetime import datetime
from hashlib import sha256
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import zipfile

from common import ROOT, read, save, sha
from h5_assets import HEAD
from v12.robust import relief, steady_fit as fit
from v12.robust.active_policy import digest, read_weights

SELECTED = HEAD / "selected"
BUNDLE = HEAD / "onnx"
RESET = HEAD / "grid_reset.json"
RUNS = ROOT / "runs"
WORK = RUNS / "h5"
STATE = WORK / "steady.json"
AUDIT = RUNS / "audit"
EXPORT = RUNS / "onnx"


@contextmanager
def exclusive():
    RUNS.mkdir(exist_ok=True)
    with (RUNS / ".h5.lock").open("a+b") as f:
        f.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as e:
            raise RuntimeError("Another command is active. Wait for it to finish.") from e
        yield  # Closing releases the OS lock, including on Ctrl+C.


def parent():
    start = read_weights(SELECTED / "balance.json", "balance")
    reset = read(RESET)
    if reset["trials"][0] != reset["trials"][2] or not reset["trials"][0]["max_contact_offset_mm"]:
        raise ValueError("Bad replay reference")
    fields = dict(
        status_source="balance-refinement-native-BAM", split="train", worlds=1,
        offset=relief.START["fit"], samples=fit.N, batch=fit.BATCH, noise_seed=fit.SEED,
        parent=digest(start), reset_sha=sha(RESET),
        preserved={k: sha(SELECTED / k) for k in fit.PRESERVE},
        hashes=reset["hashes"], code=fit.signature(),
    )
    return start, fields


def initial():
    return dict(**parent()[1], episodes=[], history=[], status="running", runtime={})


def validate(doc):
    start, meta = parent()
    if doc.get("status") not in ("running", "complete") or not isinstance(doc.get("runtime"), dict):
        raise ValueError("Unrecognized training record")
    return fit.verify(doc, meta, start, doc["status"] == "complete")


def status():
    if STATE.is_file():
        doc = read(STATE)
    else:
        if WORK.exists() and any(p.name != "steady.json.part" for p in WORK.iterdir()):
            raise ValueError("Found results without steady.json. Preserve the folder before continuing.")
        doc = initial()
    w = validate(doc)
    if doc["status"] == "complete":
        fit.output(WORK, SELECTED, w, True)
    print(f"H5 {doc['status'] if STATE.exists() else 'not started'}  "
          f"{len(doc['episodes'])}/{fit.N} pairs  {len(doc['history'])}/{fit.N // fit.BATCH} updates")
    return doc


def train(share):
    doc = status()
    if doc["status"] == "complete":
        print("Already complete. Use audit for the independent comparison.")
        return
    if not STATE.is_file():
        WORK.mkdir(exist_ok=True)
        save(STATE, doc)
    print("One CPU world. Ctrl+C keeps the last complete +/- pair. Rerun train to continue.", flush=True)
    fit.train(SimpleNamespace(fit=SELECTED, reset=RESET, out=WORK, share=share, resume=True, check=False))
    status()


def inspect_backup(filename):
    if Path(filename).stat().st_size > 32 * 1024 * 1024:
        raise ValueError("Archive too large")
    with zipfile.ZipFile(filename) as z:
        if (sorted(z.namelist()) != ["SHA256SUMS", "steady.json"]
                or z.getinfo("steady.json").file_size > 32 * 1024 * 1024
                or z.getinfo("SHA256SUMS").file_size > 100):
            raise ValueError("Expected an H5 progress archive with exactly two files")
        raw = z.read("steady.json")
        if z.read("SHA256SUMS") != (sha256(raw).hexdigest() + "  steady.json\n").encode("ascii"):
            raise ValueError("Progress checksum failed")
    record = json.loads(raw)
    w = validate(record)
    return record, w, raw


def pack():
    if not STATE.is_file():
        raise FileNotFoundError("No H5 training progress yet")
    doc = status()
    data = STATE.read_bytes()
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    final = ROOT / f"R23C-H5-progress-{len(doc['episodes']):03d}-{stamp}.zip"
    with zipfile.ZipFile(final, "x", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        z.writestr("steady.json", data)
        z.writestr("SHA256SUMS", sha256(data).hexdigest() + "  steady.json\n")
    if inspect_backup(final)[2] != data:
        raise ValueError("Backup verification failed")
    print("BACKUP OK", final.name, sha(final))
    return final


def restore(filename):
    if any(p.exists() for p in (WORK, EXPORT, AUDIT)):
        raise FileExistsError("Restore into a fresh setup. Existing work is never overwritten.")
    doc, w, raw = inspect_backup(filename)
    with tempfile.TemporaryDirectory(dir=RUNS) as temp:
        part = Path(temp) / "h5"
        part.mkdir()
        (part / "steady.json").write_bytes(raw)
        if doc["status"] == "complete":
            fit.output(part, SELECTED, w, False)
        validate(read(part / "steady.json"))
        part.rename(WORK)
    status()
    print("RESTORED. No training started.")
