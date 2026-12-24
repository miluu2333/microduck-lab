"""Convert a trained torch checkpoint's actor to a small NumPy file for native MuJoCo tests."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("out", type=Path)
    a = ap.parse_args()
    ck = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    sd = ck["actor_state_dict"]
    out = {
        "mean": sd["obs_normalizer._mean"].reshape(-1).cpu().numpy().astype(np.float32),
        "std": sd["obs_normalizer._std"].reshape(-1).cpu().numpy().astype(np.float32),
        "w0": sd["mlp.0.weight"].cpu().numpy().astype(np.float32),
        "b0": sd["mlp.0.bias"].cpu().numpy().astype(np.float32),
        "w1": sd["mlp.2.weight"].cpu().numpy().astype(np.float32),
        "b1": sd["mlp.2.bias"].cpu().numpy().astype(np.float32),
        "w2": sd["mlp.4.weight"].cpu().numpy().astype(np.float32),
        "b2": sd["mlp.4.bias"].cpu().numpy().astype(np.float32),
        "w3": sd["mlp.6.weight"].cpu().numpy().astype(np.float32),
        "b3": sd["mlp.6.bias"].cpu().numpy().astype(np.float32),
        "iter": np.array(int(ck.get("iter", -1))),
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(a.out, **out)
    print(f"{a.out}: iter={int(out['iter'])} obs={out['mean'].shape[0]} actions={out['w3'].shape[0]}")


if __name__ == "__main__":
    main()
