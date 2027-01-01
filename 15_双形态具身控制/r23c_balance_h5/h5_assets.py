"""Restore the project's 3050 and H3 files from a pinned, independently acquired base.
Only ZIP_STORED tensor bytes are read. No torch.load, pickle or GitHub access is needed.
"""
from __future__ import annotations

import hashlib
import io
import os
from pathlib import Path
import struct
import tempfile
import urllib.request
import zipfile

from common import ROOT, read, sha
import numpy as np

CKPT = ROOT / "v12" / "checkpoints"
HEAD = ROOT / "v12" / "robust" / "head_v2"
MAN = read(CKPT / "allterrain_mud_manifest.json")
INIT = MAN["initialization"]
RUN = MAN["training"]
H3 = read(HEAD / "onnx" / "manifest.json")["balance"]
BASE = ROOT / "inputs" / "model_2999.pt"
PATCH = CKPT / "r23c_update_2999_3050.npz"
URL = ("https://huggingface.co/pollen-robotics/microduck-training/resolve/"
       "f6514b130383bca68e1ff456e398e0915849364f/"
       "bundles/velstand/j3tf601c_2999/model_2999.pt")
SIZE = 4843445
TARGETS = {
    ROOT / "v12" / RUN["checkpoint"]: RUN["checkpoint_sha256"],
    ROOT / "v12" / RUN["onnx"]: RUN["onnx_sha256"],
    HEAD / "onnx" / H3["file"]: H3["sha256"],
}
BASE_SHA = INIT["checkpoint_sha256"]


def check_bytes(blob, expected, name):
    if hashlib.sha256(blob).hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch: {name}")


def atomic(path, data, expected):
    """Install a verified file, never replacing a different checkpoint."""
    path = Path(path)
    check_bytes(data, expected, path.name)
    path.parent.mkdir(exist_ok=True, parents=True)
    if path.exists() or path.is_symlink():
        if path.is_symlink() or sha(path) != expected:
            raise FileExistsError(f"Preserve and move conflicting file first: {path.name}")
        return
    with tempfile.NamedTemporaryFile(prefix=".restore-", dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        f.write(data)
    try:
        if os.name == "nt":
            os.rename(tmp, path)  # Windows refuses an existing destination
        else:
            os.link(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def base_bytes(path):
    if path is not None or BASE.is_file():
        p = Path(path) if path is not None else BASE
        if p.stat().st_size != SIZE:
            raise ValueError("Wrong 2999 checkpoint length")
        data = p.read_bytes()
    else:
        print("Fetching Pollen j3tf601c_2999 from huggingface.co ...", flush=True)
        try:
            with urllib.request.urlopen(URL, timeout=60) as f:
                data = f.read(SIZE + 1)
        except (OSError, EOFError) as exc:
            raise RuntimeError(
                f"Base download failed ({type(exc).__name__}). Copy verified model_2999.pt "
                "to inputs/ and run setup again. See README.md."
            ) from None
    check_bytes(data, BASE_SHA, "official model_2999.pt")
    return data


def locations(blob, name):
    """Ordered offsets of this specific PyTorch archive's uncompressed storages."""
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        for j in range(76):
            item = z.getinfo(f"model_{name}/data/{j}")
            if item.compress_type != zipfile.ZIP_STORED:
                raise ValueError("unexpected checkpoint compression")
            offset = item.header_offset
            offset += 30 + sum(struct.unpack_from("<HH", blob, offset + 26))
            yield offset, item.file_size


def exported_tensors(blob):
    # First 9 ONNX tensors map to trained storage. The last is variance + epsilon.
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        if z.testzip():
            raise ValueError("checkpoint CRC mismatch")
        def data(j):
            return z.read(f"model_3050/data/{j}")
        for j in (0, 5, 6, 7, 8, 9, 10, 11, 12):
            yield data(j)
        yield (np.frombuffer(data(2), dtype="<f4") + np.float32(.01)).tobytes()


def reconstruct(base, patch=PATCH):
    check_bytes(base, BASE_SHA, "model_2999.pt")
    with np.load(patch, allow_pickle=False) as update:
        pt = bytearray(base)
        np.frombuffer(pt, dtype="u1")[update["meta_at"]] = update["meta_new"]
        for j, (start, size) in enumerate(locations(base, 2999)):
            kind = "<i8" if j in (3, 16) else "<f4"
            a = np.frombuffer(base[start:start + size], dtype=kind)
            delta = update[f"d{j}"]
            if delta.shape != a.shape:
                raise ValueError(f"bad update shape at {j}")
            b = np.asarray(a + delta, dtype=kind)
            if f"ix{j}" in update:
                pos = update[f"ix{j}"]
                bits = b.view("<u4")
                bits[pos] = (bits[pos].astype("<i8") + update[f"err{j}"]).astype("<u4")
            pt[start:start + size] = b.tobytes()
        check_bytes(pt, RUN["checkpoint_sha256"], "3050 checkpoint")
        outputs = [bytes(pt)]
        tensors = list(exported_tensors(pt))
        for i in (1, 2):
            graph = bytearray(update[f"graph{i}"].tobytes())
            for loc, tensor in zip(update[f"at{i}"], tensors, strict=True):
                start = int(loc)
                end = start + len(tensor)
                if start < 0 or end > len(graph) or any(graph[start:end]):
                    raise ValueError("graph template differs")
                graph[start:end] = tensor
            outputs.append(bytes(graph))
    for (p, digest), data in zip(TARGETS.items(), outputs, strict=True):
        check_bytes(data, digest, p.name)
    return outputs


def ensure(install=False, path=None):
    missing = []
    for p, expected in TARGETS.items():
        if p.is_symlink() or (p.exists() and sha(p) != expected):
            raise FileExistsError(f"Conflicting file, not overwritten: {p.name}")
        if not p.is_file():
            missing.append(p.name)
    if missing:
        if not install:
            raise FileNotFoundError("Run R23C.cmd setup first. Missing: " + ", ".join(missing))
        blobs = reconstruct(base_bytes(path))
        for (p, expected), data in zip(TARGETS.items(), blobs, strict=True):
            atomic(p, data, expected)
    for p, expected in TARGETS.items():
        if sha(p) != expected:
            raise ValueError(f"Readback mismatch: {p.name}")
        print(f"SHA256 OK  {p.name}  {expected[:16]}")
