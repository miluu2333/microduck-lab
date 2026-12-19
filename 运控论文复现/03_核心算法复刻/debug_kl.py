"""定位 KL 异常：真实采集一小批数据，做一次 PPO 更新，前后对比 log_prob 与 std。"""
import os
import copy
import sys

import numpy as np
import torch

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)

from env_a1 import A1Env, build_torque_model, NUM_OBS, NUM_ACT  # noqa: E402
from ppo import PPO, RolloutStorage, RunningMeanStd  # noqa: E402

N_ENV, N_STEP = 16, 24
xml = build_torque_model(os.path.join(here, "assets", "unitree_a1", "a1.xml"))
envs = [A1Env(xml, seed=i) for i in range(N_ENV)]
obs = np.stack([e.reset() for e in envs])
norm = RunningMeanStd(NUM_OBS)
norm.update(obs)
obs_n = np.clip((obs - norm.mean) / norm.std, -5.0, 5.0).astype(np.float32)

ppo = PPO(NUM_OBS, NUM_ACT, torch.device("cpu"), lr=3e-4, adaptive_lr=False)
st = RolloutStorage(N_STEP, N_ENV, NUM_OBS, NUM_ACT, torch.device("cpu"))

for t in range(N_STEP):
    a, lp, v = ppo.act(obs_n)
    dones = np.zeros(N_ENV)
    next_obs = np.zeros_like(obs)
    for i, e in enumerate(envs):
        o, r, term, trunc = e.step(a[i])
        if term or trunc:
            o = e.reset()
            dones[i] = float(term)
        next_obs[i] = o
    obs = next_obs
    st.add(torch.as_tensor(obs_n, dtype=torch.float32), torch.as_tensor(a, dtype=torch.float32),
           torch.as_tensor(np.zeros(N_ENV), dtype=torch.float32),
           torch.as_tensor(dones, dtype=torch.float32),
           torch.as_tensor(v, dtype=torch.float32),
           torch.as_tensor(lp, dtype=torch.float32))
    obs_n = np.clip((obs - norm.mean) / norm.std, -5.0, 5.0).astype(np.float32)

before = copy.deepcopy(ppo.ac.state_dict())
print("old log_prob mean:", float(st.log_probs.mean()))
print("std before:", float(ppo.ac.log_std.exp().mean()))

stats = ppo.update(st, torch.zeros(N_ENV, device=torch.device("cpu")))

after = copy.deepcopy(ppo.ac.state_dict())
print("std after:", float(torch.exp(after["log_std"]).mean()))
print("log_std delta:", (after["log_std"] - before["log_std"]).numpy().round(4))
print("actor.0.weight |delta|max:", float((after["actor.0.weight"] - before["actor.0.weight"]).abs().max()))
print("stats:", stats)

o = st.obs.reshape(-1, NUM_OBS)
a = st.actions.reshape(-1, NUM_ACT)
ppo.ac.load_state_dict(before)
l_before, _, _ = ppo.ac.evaluate(o, a)
ppo.ac.load_state_dict(after)
l_after, _, _ = ppo.ac.evaluate(o, a)
d = (l_after - l_before).detach().numpy()
print("logprob: before mean %.3f, after mean %.3f, delta mean %.3f, delta min %.3f max %.3f"
      % (float(l_before.mean()), float(l_after.mean()), float(d.mean()), float(d.min()), float(d.max())))
