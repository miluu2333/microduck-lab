"""Local train entry for the V12 all-terrain + random-mud task.

Usage is the same as mjlab's train; the task id is registered here:
  quiet3070.cmd -u v12/train_v12_mud.py Mjlab-VelStand-AllTerrainMud-Backlash-MicroDuck ...
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import mjlab_microduck.tasks  # noqa: F401,E402  (populate official registry)
import all_terrain_mud_task as v12_task  # noqa: E402

v12_task.register_v12_task()

from mjlab.scripts.train import main  # noqa: E402


if __name__ == "__main__":
    main()
