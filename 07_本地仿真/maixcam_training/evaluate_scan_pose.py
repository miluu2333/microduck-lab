"""Paired, policy-only camera posture evaluation; not a real-camera acceptance test."""
import argparse
import json
import math
from dataclasses import asdict
from pathlib import Path

import torch
from evaluate import (ManagerBasedRlEnv, RslRlVecEnvWrapper, WarmStartRunner,
                      configure_torch_backends, make_cfg, runner_cfg)

JOINTS = ('neck_pitch', 'head_pitch', 'head_yaw', 'head_roll')
# Commands not used as exact targets in the training table.
VIEWS = {'overhead': (25,-46,0,0), 'floor': (-18,23,0,0),
         'overhead_left': (24,-46,8,0), 'overhead_right': (24,-46,-8,0),
         'left': (20,18,40,0), 'right': (20,18,-40,0)}
TRIALS = 6
SLEW = math.radians(.8)


def evaluate(env, wrapper, actor, seed):
    env.seed(seed)
    wrapper.reset()
    robot = env.scene['robot']
    terms = [env.command_manager.get_term(name) for name in ('twist','body_pose','head_pose')]
    twist, body, head = terms
    for term in terms:
        term.time_left.fill_(10000)
    twist.vel_command_b.zero_()
    twist.height_target.zero_()
    twist.is_world_env.fill_(False)
    twist.is_standing_env.fill_(False)
    body.command.zero_()
    head.command.zero_()
    ids = [robot.joint_names.index(name) for name in JOINTS]
    zero = robot.data.default_joint_pos[:,ids]
    views = torch.tensor(list(VIEWS.values()), device=env.device, dtype=torch.float32)
    target = torch.deg2rad(views.repeat_interleave(TRIALS,dim=0))
    origin = robot.data.root_link_pos_w[:,:2].clone()
    done = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    drift = torch.zeros_like(done,dtype=torch.float32)
    worst_up = torch.ones_like(drift)
    error, support, recovery = [], [], []
    for t in range(300):
        desired = target-zero if 50<=t<200 else torch.zeros_like(zero)
        head.command.add_((desired-head.command).clamp(-SLEW,SLEW))
        obs = env.observation_manager.compute_group('actor')
        _, _, ended, _ = wrapper.step(actor.mlp(actor.obs_normalizer(obs)))
        done |= ended.bool()
        if t==49:
            origin = robot.data.root_link_pos_w[:,:2].clone()
        if t>=50:
            drift = torch.maximum(drift,(robot.data.root_link_pos_w[:,:2]-origin).norm(dim=1))
            worst_up = torch.minimum(worst_up,-robot.data.projected_gravity_b[:,2])
        position = robot.data.joint_pos[:,ids]
        if 150<=t<200:
            error.append(torch.rad2deg((position-target).abs().amax(dim=1)))
            support.append((env.scene['feet_ground_contact'].data.found.reshape(env.num_envs,2)>0).all(dim=1))
        if 250<=t:
            recovery.append(torch.rad2deg((position-zero).abs().amax(dim=1)))
    head_error = torch.stack(error).quantile(.9,dim=0)
    return_error = torch.stack(recovery).quantile(.9,dim=0)
    contact = torch.stack(support).float().mean(dim=0)
    passed = (~done & (worst_up>=.90) & (drift<=.08) & (contact>=.80)
              & (head_error<=5) & (return_error<=5))
    return [
        dict(view=view, seed=seed, trial=j, passed=bool(passed[i]), terminated=bool(done[i]),
             peak_drift_cm=float(drift[i]*100), min_up=float(worst_up[i]),
             joint_error_p90_deg=float(head_error[i]), neutral_error_p90_deg=float(return_error[i]),
             dual_support_fraction=float(contact[i]))
        for k, view in enumerate(VIEWS) for j in range(TRIALS) for i in [k*TRIALS+j]
    ]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoints', nargs='+', type=Path)
    p.add_argument('--out', required=True, type=Path)
    a = p.parse_args()
    torch.set_num_threads(2)
    configure_torch_backends()
    cfg = make_cfg(play=True)
    cfg.scene.num_envs = len(VIEWS)*TRIALS
    env = ManagerBasedRlEnv(cfg,device='cuda:0')
    agent = runner_cfg()
    wrapper = RslRlVecEnvWrapper(env,clip_actions=agent.clip_actions)
    runner = WarmStartRunner(wrapper,asdict(agent),device=env.device)
    report = {}
    try:
        with torch.inference_mode():
            for path in a.checkpoints:
                weights = torch.load(path,map_location=env.device,weights_only=False)
                actor = runner.alg.actor
                actor.load_state_dict(weights['actor_state_dict'])
                actor.eval()
                rows = [r for seed in (6203,7211) for r in evaluate(env,wrapper,actor,seed)]
                report[str(path)] = dict(passed=sum(r['passed'] for r in rows),total=len(rows),trials=rows)
                print(path,report[str(path)]['passed'],len(rows),flush=True)
                a.out.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    finally:
        env.close()


if __name__=='__main__':
    main()
