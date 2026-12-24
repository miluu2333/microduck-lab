"""Run mjlab train/export against the local HD1910 training source.

Usage (GPU interpreter):
    D:\\MicroDuckSim\\GPU_3070\\python3070.cmd launch.py train <task> [flags]
    D:\\MicroDuckSim\\GPU_3070\\python3070.cmd launch.py export <task> [flags]
"""

from __future__ import annotations

import runpy
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
TRAINING = ROOT / "12_复刻参考/microduck-replica/software/training"
SRC = TRAINING / "src"

sys.path.insert(0, str(SRC))


def main() -> int:
    if len(sys.argv) < 2 or sys.argv[1] not in ("train", "export"):
        print(__doc__)
        return 2
    mode = sys.argv[1]
    sys.argv = [sys.argv[0], *sys.argv[2:]]
    if mode == "train":
        from mjlab_microduck.train_cli import main as train_main
        return train_main() or 0
    runpy.run_path(str(TRAINING / "scripts/export.py"), run_name="__main__")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
