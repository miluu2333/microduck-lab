"""Portable subset of the R23C native runtime. No workstation paths, CAD or hardware access."""
import ctypes
import hashlib
import json
import math
import os
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "model"
SRC = ROOT  # The supplied model/1910_m6.json is mandatory. Never search the host.
if not (MODEL / "1910_m6.json").is_file():
    raise FileNotFoundError("Missing model/1910_m6.json. Extract the full H5 package.")


def one():
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                 "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = "1"
    if os.name == "nt":
        kernel = ctypes.windll.kernel32
        process = ctypes.c_void_p(-1)
        allowed, system = ctypes.c_size_t(), ctypes.c_size_t()
        if not kernel.GetProcessAffinityMask(process, ctypes.byref(allowed), ctypes.byref(system)) or not allowed.value:
            raise RuntimeError("Cannot read eligible CPU cores")
        mask = 16 if allowed.value & 16 else allowed.value & -allowed.value
        if not kernel.SetProcessAffinityMask(process, ctypes.c_size_t(mask)) or not kernel.SetPriorityClass(process, 0x40):
            raise RuntimeError("Cannot apply single-core, idle priority limit")
    elif hasattr(os, "sched_getaffinity"):
        os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
        if os.nice(0) < 10:
            os.nice(10 - os.nice(0))


one()


def read(path):
    return json.loads(Path(path).read_text("utf-8-sig"))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, data):
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".part")
    text = json.dumps(data, ensure_ascii=False, indent=1, allow_nan=False,
                      default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x))
    temp.write_text(text, encoding="utf-8")
    for attempt in range(16):
        try:
            temp.replace(path)
            return
        except PermissionError:
            if attempt == 15:
                raise
            time.sleep(min(.25, .015 * (attempt+1)))


def Pace(*args, **kwargs):
    from v12.robust.quiet import Budget
    return Budget(*args, **kwargs)
