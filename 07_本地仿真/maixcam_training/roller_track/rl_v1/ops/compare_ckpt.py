#!/usr/bin/env python3
"""CPU-only checkpoint comparison: freshness, keys, and actor weight drift."""
from pathlib import Path
import sys
import torch

root = Path(__file__).resolve().parents[1]


def load(p):
    d = torch.load(p, map_location="cpu", weights_only=False)
    return d


def flat_state(d):
    out = {}
    for k in ("actor_state_dict", "critic_state_dict"):
        for kk, v in d.get(k, {}).items():
            if torch.is_tensor(v) and v.is_floating_point():
                out[f"{k}.{kk}"] = v.float().reshape(-1)
    return out


def diff(a, b):
    fa, fb = flat_state(a), flat_state(b)
    common = sorted(set(fa) & set(fb))
    if not common:
        return {"common": 0}
    da = torch.cat([fa[k] for k in common])
    db = torch.cat([fb[k] for k in common])
    return {
        "common": len(common),
        "max_abs": float((da - db).abs().max()),
        "mean_abs": float((da - db).abs().mean()),
        "l2": float((da - db).norm()),
        "rel": float((da - db).norm() / (da.norm() + 1e-12)),
        "a_norm": float(da.norm()),
        "b_norm": float(db.norm()),
    }


paths = sys.argv[1:]
loaded = []
for p in paths:
    d = load(p)
    loaded.append((p, d))
    print("FILE", p)
    print("  top keys:", sorted(d.keys()))
    print("  iter:", d.get("iter"))
    print("  actor keys:", len(d.get("actor_state_dict", {})), "critic keys:", len(d.get("critic_state_dict", {})))
    infos = d.get("infos")
    if isinstance(infos, dict):
        print("  infos keys:", sorted(infos.keys()))
        print("  env_state:", infos.get("env_state"))
for i in range(len(loaded)):
    for j in range(i + 1, len(loaded)):
        print("DIFF", Path(loaded[i][0]).name, "vs", Path(loaded[j][0]).name, diff(loaded[i][1], loaded[j][1]))
