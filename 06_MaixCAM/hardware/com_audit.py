"""Center-of-mass audit for the MaixCAM build using MuJoCo's own mass model."""
import json
import sys
from pathlib import Path

import mujoco as mj
import numpy as np

ROOT = Path(r'D:\资料\MicroDuck\07_本地仿真\maixcam_training')


def com(model_path):
    m = mj.MjModel.from_xml_path(str(model_path))
    d = mj.MjData(m)
    mj.mj_forward(m, d)
    mass = m.body_mass.reshape(-1, 1)
    world_com = d.xipos  # body com in world
    total = float(mass.sum())
    cog = (mass * world_com).sum(0) / total
    rows = []
    for i in range(m.nbody):
        rows.append(dict(body=mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, i) or f'body{i}',
                         mass_g=round(float(m.body_mass[i]) * 1000, 1),
                         com_world_mm=[round(float(x) * 1000, 1) for x in d.xipos[i]]))
    return dict(model=Path(model_path).name, total_mass_g=round(total * 1000, 1),
                cog_world_mm=[round(float(x) * 1000, 2) for x in cog], bodies=rows)


if __name__ == '__main__':
    out = {}
    for p in sys.argv[1:]:
        try:
            out[Path(p).name] = com(p)
        except Exception as exc:  # noqa: BLE001
            out[Path(p).name] = dict(error=str(exc))
    print(json.dumps(out, ensure_ascii=False, indent=1))
