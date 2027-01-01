"""Optional local PPO learner. No upload, auto-start, action ownership or file writes on import."""

import os
from dataclasses import asdict

import numpy as np
import torch
from mjlab.rl.config import RslRlOnPolicyRunnerCfg
from rsl_rl.algorithms import PPO

from .base import check_stop
from .driver import MAX_CORRECTION
from .protocol import BASE_SHA, TASKS, indices
from .scoring import score

WINDOW = 50


def build_ppo(driver):
    cfg = RslRlOnPolicyRunnerCfg(num_steps_per_env=WINDOW, logger="tensorboard", upload_model=False)
    cfg.actor.hidden_dims = (64, 32)
    cfg.critic.hidden_dims = (96, 64)
    cfg.actor.obs_normalization = cfg.critic.obs_normalization = True
    cfg.actor.distribution_cfg["init_std"] = 0.14
    cfg.algorithm.num_learning_epochs = 3
    cfg.algorithm.num_mini_batches = 2
    cfg.algorithm.learning_rate = 0.0002
    cfg.algorithm.schedule = "fixed"
    cfg.algorithm.entropy_coef = 0.0003
    params = asdict(cfg)
    params["multi_gpu"] = None
    for net in ("actor", "critic"):
        for opt in ("cnn_cfg", "rnn_type", "rnn_hidden_dim", "rnn_num_layers"):
            params[net].pop(opt, None)
    alg = PPO.construct_algorithm(driver.get_observations(), driver, params, driver.device)
    # The deterministic starting policy is the frozen base plus exactly zero on the legs.
    last = [m for m in alg.actor.mlp.modules() if isinstance(m, torch.nn.Linear)][-1]
    with torch.no_grad():
        last.weight.zero_()
        last.bias.zero_()
    return alg


def load_agent(alg, path, device, contract, full=False):
    obj = torch.load(path, map_location=device, weights_only=True)
    if (obj.get("schema"), obj.get("base"), obj.get("limit")) != (
        3,
        BASE_SHA,
        MAX_CORRECTION,
    ) or obj.get("controller") != contract:
        raise ValueError("residual model and parent contract differ")
    fields = None if full else {"actor": True, "critic": False, "iteration": False, "optimizer": False}
    alg.load(obj["agent"], fields, strict=True)
    return obj


def save_agent(alg, path, level, next_block, samplers, tasks, n, contract, reward_profile=None):
    from .profile import defaults, validate

    saved = {
        "schema": 3,
        "controller": contract,
        "reward_profile": defaults() if reward_profile is None else validate(reward_profile),
        "base": BASE_SHA,
        "limit": MAX_CORRECTION,
        "agent": alg.save(),
        "level": level,
        "next_block": next_block,
        "rates": {task: s.rate.tolist() for task, s in samplers.items()},
        "tasks": tuple(tasks),
        "n": n,
    }
    part = path.with_suffix(".part")
    torch.save(saved, part)
    os.replace(part, path)


def train_block(d, alg, sampler, moving):
    """Only this explicitly selected path takes gradients. Updates use a fixed episode."""
    assert d.p.split == "train" and d.p.task in TASKS and d.p.steps % WINDOW == 0
    alg.train_mode()
    values = []
    for _ in range(d.p.steps // WINDOW):
        with torch.no_grad():
            for j in range(WINDOW):
                if j % 10 == 0:
                    check_stop()
                action = alg.act(d.get_observations())
                obs, reward = d.step(action)
                if not (torch.isfinite(reward).all() and obs.isfinite().all()):
                    raise FloatingPointError("invalid transition")
                done = torch.full_like(reward, int(d.tick == d.p.steps), dtype=torch.long)
                alg.process_env_step(obs, reward, done, {})
            alg.compute_returns(d.get_observations())
        losses = alg.update()
        if not np.isfinite(list(losses.values())).all():
            raise FloatingPointError("invalid PPO update")
        values.append(losses)
    data = d.checked_trace()
    passed = np.array(
        [score(d.p, data, i, moving, d.start_tilt[i], d.home)["passed"] for i in range(d.num_envs)]
    )
    sampler.update(indices(d.p), passed, "train")
    return values, int(passed.sum())
