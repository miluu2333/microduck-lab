"""Bound temporary host allocations when compiling the entire R23C terrain grid.

Applies to one reviewed version of MuJoCo Warp in the local MJLab process.
The installed module, NumPy, the simulator kernels and the pair ordering stay
unchanged. Only the MJLab constructor sees the short-lived module view.
"""

from __future__ import annotations

import inspect
import textwrap
from contextlib import contextmanager
from hashlib import sha256
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

SOURCE_SHA = "4d08a58c2d6d481a2863acc6e04b878173d81f00de79c0d71db1f082ded5299a"
BATCH = 65536


def pairs(n, classify, limit=BATCH):
    """Generate i < j in NumPy upper-triangle order, using Warp vec2i storage."""
    count = n * (n - 1) // 2
    if n < 0 or count > np.iinfo(np.int32).max or limit < 1:
        raise ValueError("invalid pair count or batch size")
    geom = np.empty((count, 2), np.int32)
    ids = np.full_like(geom, -1)
    cols = np.arange(n, dtype=np.int32)
    offset = 0
    for i in range(n - 1):
        end = offset + n - i - 1
        geom[offset:end, 0] = i
        geom[offset:end, 1] = cols[i + 1 :]
        offset = end
    for pos in range(0, count, limit):
        block = slice(pos, pos + limit)
        ids[block, 0] = classify(*geom[block].T)
    return geom, ids


def reviewed(source):
    return sha256(source.encode()).hexdigest() == SOURCE_SHA


def rewrite(source):
    """Use the installed filter verbatim on slices. Fail closed on source changes."""
    if not reviewed(source):
        raise ValueError("unverified Warp put_model version")
    start = source.index("  geom1, geom2 = np.triu_indices")
    filt = source.index("  bodyid1 = ", start)
    end = source.index("  # contact pairs", filt)
    # The library's explicit contact pairs and collision sensors still write
    # to the same upper-triangular indices through the two column views.
    code = (
        source[:start]
        + "  def _r23c_mask(geom1, geom2):\n"
        + textwrap.indent(source[filt:end], "  ")
        + "    return nxn_pairid_contact\n"
        + "  m.nxn_geom_pair, m.nxn_pairid = _r23c_pairs(mjm.ngeom, _r23c_mask)\n"
        + "  geom1, geom2 = m.nxn_geom_pair.T\n"
        + "  nxn_pairid_contact, nxn_pairid_collision = m.nxn_pairid.T\n"
        + source[end:]
    )
    lines = code.splitlines(keepends=True)
    for tag in ("  nxn_pairid_collision = -1", "  m.nxn_pairid = np.hstack("):
        (old,) = [s for s in lines if s.startswith(tag)]
        lines.remove(old)
    return "".join(lines).replace(
        "for i in np.arange(len(geom1)) if nxn_include[i]",
        "for i in np.flatnonzero(nxn_include)",
    )


def local_builder(original, source, info):
    def build(n, classify):
        geom, ids = pairs(n, classify)
        info.update(
            geoms=int(n),
            count=len(geom),
            batch=BATCH,
            table_bytes=geom.nbytes + ids.nbytes,
        )
        print("PAIR_BUDGET", info, flush=True)
        return geom, ids

    # The whole source is pinned before compiling. No paths, CLI text or
    # model metadata can supply fragments of the function.
    code = rewrite(source)
    scope = dict(original.__globals__, _r23c_pairs=build)
    exec(compile(code, "<r23c-local-warp>", "exec", dont_inherit=True), scope)
    return scope["put_model"]


@contextmanager
def scoped(enabled):
    """None selects the reviewed implementation when available. True requires it."""
    info = {}
    if enabled is False:
        yield info
        return
    from mjlab.sim import sim

    original = sim.mjwarp.put_model
    try:
        source = inspect.getsource(original)
    except (TypeError, OSError):
        source = ""
    if not reviewed(source):
        if enabled:
            raise RuntimeError(
                "Warp API changed, use --no-bounded-pairs for the stock implementation"
            )
        print("PAIR_BUDGET unsupported version, keeping stock Warp", flush=True)
        yield info
        return
    view = SimpleNamespace(**vars(sim.mjwarp))
    info["source"] = SOURCE_SHA
    view.put_model = local_builder(original, source, info)
    with patch.object(sim, "mjwarp", view):
        yield info
