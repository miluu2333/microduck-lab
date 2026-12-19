"""冒烟测试：确认模型能加载、观测维度正确、单环境速度够用。"""
import os
import sys
import time

import numpy as np

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)

from env_a1 import A1Env, build_torque_model, NUM_OBS  # noqa: E402

xml = build_torque_model(os.path.join(here, "assets", "unitree_a1", "a1.xml"))
env = A1Env(xml, seed=0)
obs = env.reset()
assert obs.shape == (NUM_OBS,), f"观测维度应为 {NUM_OBS}，实际 {obs.shape}"
print("obs shape:", obs.shape, f"(expect {NUM_OBS}) OK")
print("初始高度:", round(float(env.data.qpos[2]), 3), "脚底 z:", np.round(env._foot_heights(), 3))

n = 200
t0 = time.time()
for i in range(n):
    a = np.zeros(12) if i < 50 else np.random.uniform(-0.5, 0.5, 12)
    obs, r, term, trunc = env.step(a)
    if term or trunc:
        env.reset()
dt = time.time() - t0
print(f"{n} 控制步耗时 {dt:.2f}s -> {n / dt:.0f} 控制步/秒（单环境）")
print("末态高度:", round(float(env.data.qpos[2]), 3), "力矩范围:",
      round(float(env.data.ctrl.min()), 2), round(float(env.data.ctrl.max()), 2))
