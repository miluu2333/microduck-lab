"""Build and step the V12 all-terrain+mud env once before training."""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import torch  # noqa: E402

import all_terrain_mud_task as task  # noqa: E402
task.register_v12_task()

from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.tasks.registry import load_env_cfg  # noqa: E402

cfg = load_env_cfg(task.TASK_ID, play=False)
cfg.scene.num_envs = 32
env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
env.reset()
obs = env.observation_manager.compute()
print("obs", obs["actor"].shape, obs["critic"].shape, "action_dim", env.action_manager.total_action_dim)
print("terrain", env.scene.terrain.terrain_types.tolist())
print("rows", env.scene.terrain.terrain_levels.tolist())
print("unique_cols", torch.unique(env.scene.terrain.terrain_types).tolist())
print("mud_count", int((env.scene.terrain.terrain_types == task.MUD_COLUMN).sum()))
print("reset_terms", env.event_manager.active_terms["reset"])
print("mud_state_after_reset", {k: float(v.max()) for k, v in env._v12_mud_state.items()} if hasattr(env, "_v12_mud_state") else None)
robot = env.scene["robot"]
print("root_body", robot.body_names[0], "nbody", robot.num_bodies, "xfrc?", hasattr(robot.data.data, "xfrc_applied"))
action = torch.zeros(
    env.num_envs, env.action_manager.total_action_dim, device="cuda:0"
)
env.extras = {"log": {}}
for i in range(4):
    obs, rew, term, trunc, extras = env.step(action)
    print(i, "rew", float(rew.mean()), "term", int(term.sum()), "trunc", int(trunc.sum()))
print("mud_state_after_steps", {k: float(v.max()) for k, v in env._v12_mud_state.items()})
ids = (env.scene.terrain.terrain_types == task.MUD_COLUMN).nonzero(as_tuple=False).flatten()
print("mud_ids", ids.tolist())
if ids.numel() and hasattr(robot.data.data, "xfrc_applied"):
    vals = robot.data.body_external_wrench[ids, 0, 0:3]
    print("mud root xfrc", vals[:4].tolist())
    print("mud state", {k: v[ids].tolist() for k, v in env._v12_mud_state.items()})
print("finite", bool(torch.isfinite(obs["actor"]).all()))
env.close()
