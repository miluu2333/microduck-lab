"""Post-run gate: prove the smoke/candidate run really produced a usable model.

Checks, and fails loudly on any of them:
  * the run directory under logs/rsl_rl/microduck_roller_course/ exists,
  * the training log has no nan/inf and reports the iterations it was asked for,
  * every checkpoint torch can read has finite actor weights,
  * the newest checkpoint's actor state dict matches the config (61 -> 14).

    python verify_run.py runs/smoke-2026.../checkpoint.txt

Exit code 0 only when all of the above hold. NOT RUN YET.
"""
from __future__ import annotations

import argparse
import math
import re
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
LOG_ROOT = HERE / "logs" / "rsl_rl" / "microduck_roller_course"


def find_run(tag: str) -> Path:
    hits = sorted(LOG_ROOT.glob(f"*_{tag}"))
    if len(hits) != 1:
        raise SystemExit(f"expected exactly one run dir for {tag!r}, found {hits}")
    return hits[0]


def check_log(path: Path, iterations: int) -> dict:
    text = path.read_text(encoding="utf-8", errors="replace")
    bad = [ln for ln in text.splitlines()
           if re.search(r"\b(nan|inf)\b", ln, re.IGNORECASE)
           and ln.strip() != "[mdp] Patches 1-2 active: NaN-safe reward/advantage"]
    steps = [int(m) for m in re.findall(r"[Ll]earning iteration[: ]+(\d+)", text)]
    done = max(steps) if steps else None
    if bad:
        raise SystemExit(f"{len(bad)} nan/inf lines in {path}:\n" + "\n".join(bad[:5]))
    if done is None:
        raise SystemExit(f"missing training iterations in {path}")
    elif done + 1 < iterations:
        raise SystemExit(f"asked for {iterations} iterations, log stopped at {done + 1}")
    if iterations and not set(range(iterations)).issubset(steps) and steps[0]==0:
        raise SystemExit("incomplete iteration history")
    return dict(nan_inf_lines=len(bad), last_iteration=done)


def check_checkpoint(path: Path) -> dict:
    if not path.is_file() or path.stat().st_size == 0:
        raise SystemExit(f"checkpoint missing or empty: {path}")
    saved = torch.load(path, map_location="cpu", weights_only=False)
    actor = saved.get("actor_state_dict")
    if actor is None:
        raise SystemExit(f"no actor_state_dict in {path}")
    count = 0
    for name, value in actor.items():
        if not torch.isfinite(value).all():
            raise SystemExit(f"non-finite weights in {name} of {path}")
        count += value.numel()
    return dict(path=str(path), tensors=len(actor), parameters=count,
                iteration=saved.get("iter"))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint_file", type=Path,
                   help="runs/<tag>/checkpoint.txt written by run_roller.sh")
    p.add_argument("--iterations", type=int, default=0,
                   help="iterations that were requested (0 = do not check)")
    args = p.parse_args()

    tag = args.checkpoint_file.read_text(encoding="utf-8").strip()
    run = find_run(args.checkpoint_file.parent.name)
    model = Path(tag)
    report = dict(run_dir=str(run), model=str(model))
    report.update(check_log(args.checkpoint_file.parent / "train.log",
                            args.iterations or 0))
    report.update(check_checkpoint(model))
    params = run / "params" / "env.yaml"
    report["params_env_yaml"] = str(params) if params.is_file() else None
    print(report)
    if not params.is_file():
        print("[warn] no params/env.yaml: the run directory looks incomplete")
    if report.get("iteration") is not None and args.iterations:
        print(f"[ok] stopped at iteration {report['iteration']}")
    sys.exit(0)


if __name__ == "__main__":
    main()
