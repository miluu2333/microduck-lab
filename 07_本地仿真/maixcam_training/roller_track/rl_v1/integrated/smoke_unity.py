"""Short real test: build the roller env on the Unity track and step it.

Run inside the training environment (WSL, microduck_rl venv)::

    python team/unity/smoke_unity.py --steps 60 --envs 2

It does not train and writes no checkpoint: the roller config from
``roller_env.make_cfg`` is patched by ``unity.apply_unity``, the env is reset and
stepped with zero actions, and one JSON summary is printed with the command
contract, progress, cross-track, fall/off-track counters, friction and the
ray-cast surface check.  A non-zero exit means construction or a step failed.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for extra in (HERE, HERE.parents[1]):        # this dir, then rl_v1
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--envs", type=int, default=2)
    parser.add_argument("--device", default=None)
    parser.add_argument("--vision", action="store_true")
    args = parser.parse_args(argv)

    import torch

    import roller_env
    import unity
    from mjlab.envs import ManagerBasedRlEnv

    cfg = roller_env.make_cfg(play=True, stage="angle")
    cfg.scene.num_envs = int(args.envs)
    cfg.seed = 7
    unity.apply_unity(cfg, play=True, vision=bool(args.vision), episode_s=30.0)

    device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    env = ManagerBasedRlEnv(cfg, device=device)
    env.reset()
    if args.envs > 1:
        keep=env.scene["robot"].data.root_link_pos_w[1:].clone()
        mileage=env.unity.mileage[1:].clone()
        env._reset_idx(torch.tensor([0],device=env.device,dtype=torch.long))
        torch.testing.assert_close(env.scene["robot"].data.root_link_pos_w[1:],keep,rtol=0,atol=0)
        torch.testing.assert_close(env.unity.mileage[1:],mileage,rtol=0,atol=0)
        print('partial reset isolated',flush=True)
        env.reset()
    term = env.command_manager.get_term("roller")
    dim = int(getattr(env.action_manager, "total_action_dim", 14))
    action = torch.zeros((int(args.envs), dim), device=device)

    fallen_frames = 0
    off_track_frames = 0
    command_max = 0.0
    for _ in range(int(args.steps)):
        env.step(action)
        fallen_frames += int(unity.unity_fallen(env).sum())
        off_track_frames += int(unity.unity_off_track(env).sum())
        command = env.command_manager.get_command("roller")
        command_max = max(command_max, float(command[:, 0].abs().max()))

    state = env.unity
    obs = env.observation_manager.compute_group("actor")
    summary = dict(
        steps=int(args.steps), envs=int(args.envs), device=str(device),
        vision=bool(args.vision), control=term.control_source(),
        surface=state.surface_check,
        wheel_geoms=len(state.wheel_geoms),
        friction=[round(float(v), 3) for v in state.friction.tolist()],
        spawn=[int(v) for v in state.spawn.tolist()],
        progress=[round(float(v), 4) for v in state.progress.tolist()],
        offset=[round(float(v), 4) for v in state.offset.tolist()],
        mileage=[round(float(v), 4) for v in state.mileage.tolist()],
        command_max=round(command_max, 4),
        fallen_frames=fallen_frames, off_track_frames=off_track_frames,
        obs_shape=list(obs.shape), obs_finite=bool(torch.isfinite(obs).all()))
    print(json.dumps(summary, indent=2))
    env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
