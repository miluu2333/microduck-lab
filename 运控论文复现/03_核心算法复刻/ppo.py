"""
ppo.py —— 与 legged_gym/rsl_rl 对齐的 PPO 实现

对应官方代码：
  02_官方代码/rsl_rl/rsl_rl/algorithms/ppo.py        -> PPO 更新、自适应学习率
  02_官方代码/rsl_rl/rsl_rl/modules/actor_critic.py   -> 策略/价值网络（[256,128,64] + ELU）
  02_官方代码/rsl_rl/rsl_rl/storage/rollout_storage.py-> GAE 优势估计
  02_官方代码/rsl_rl/rsl_rl/utils/utils.py            -> EmpiricalNormalization 观测归一化

论文里"massively parallel"改变的是数据吞吐（一台机器 4096 个环境），
不是算法本身；这里的 PPO 数学形式和官方实现保持一致。
"""
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim


class RunningMeanStd:
    """观测归一化：论文里叫 empirical normalization，训练稳定性关键之一。"""

    def __init__(self, shape, epsilon=1e-4):
        self.mean = np.zeros(shape, dtype=np.float64)
        self.var = np.ones(shape, dtype=np.float64)
        self.count = epsilon

    def update(self, x):
        batch_mean = np.mean(x, axis=0)
        batch_var = np.var(x, axis=0)
        batch_count = x.shape[0]
        delta = batch_mean - self.mean
        total = self.count + batch_count
        self.mean = self.mean + delta * batch_count / total
        m2 = self.var * self.count + batch_var * batch_count + delta ** 2 * self.count * batch_count / total
        self.var = m2 / total
        self.count = total

    @property
    def std(self):
        # 下限 0.1：样本少时某些观测维几乎不变，方差→0，标准化后会被放大成天文数字，
        # 直接把网络输出打爆（实测 log_prob 从 -17 掉到 -1222）。这是小规模训练的典型坑。
        return np.maximum(np.sqrt(self.var + 1e-4), 0.1)


class ActorCritic(nn.Module):
    def __init__(self, num_obs, num_act, hidden=(256, 128, 64), init_noise_std=0.5):
        # init_noise_std：官方默认 1.0，但那是建立在 4096 并行环境的数据量上；
        # 小规模训练时 std=1.0 的动作（±0.25 rad）足以让机器人一上来就摔，
        # 采到的全是失败样本，所以降到 0.5。
        super().__init__()
        def mlp(out_dim):
            layers = []
            last = num_obs
            for h in hidden:
                layers += [nn.Linear(last, h), nn.ELU()]
                last = h
            layers.append(nn.Linear(last, out_dim))
            return nn.Sequential(*layers)
        self.actor = mlp(num_act)
        self.critic = mlp(1)
        # 可学习的高斯策略标准差（rsl_rl 的 std 参数）
        self.log_std = nn.Parameter(torch.ones(num_act) * float(np.log(init_noise_std)))
        # 小初始化，避免初期动作过大
        for m in list(self.actor.modules()) + list(self.critic.modules()):
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=1.0)
                nn.init.zeros_(m.bias)

    def forward(self, obs):
        mean = self.actor(obs)
        std = self.log_std.exp().expand_as(mean)
        value = self.critic(obs).squeeze(-1)
        return mean, std, value

    @torch.no_grad()
    def act(self, obs):
        mean, std, value = self.forward(obs)
        dist = torch.distributions.Normal(mean, std)
        action = dist.sample()
        log_prob = dist.log_prob(action).sum(-1)
        return action, log_prob, value

    def evaluate(self, obs, action):
        mean, std, value = self.forward(obs)
        dist = torch.distributions.Normal(mean, std)
        log_prob = dist.log_prob(action).sum(-1)
        entropy = dist.entropy().sum(-1)
        return log_prob, entropy, value


class RolloutStorage:
    def __init__(self, num_steps, num_envs, num_obs, num_act, device):
        self.obs = torch.zeros(num_steps, num_envs, num_obs, device=device)
        self.actions = torch.zeros(num_steps, num_envs, num_act, device=device)
        self.rewards = torch.zeros(num_steps, num_envs, device=device)
        self.dones = torch.zeros(num_steps, num_envs, device=device)
        self.values = torch.zeros(num_steps, num_envs, device=device)
        self.log_probs = torch.zeros(num_steps, num_envs, device=device)
        self.step = 0

    def add(self, obs, action, reward, done, value, log_prob):
        self.obs[self.step] = obs
        self.actions[self.step] = action
        self.rewards[self.step] = reward
        self.dones[self.step] = done
        self.values[self.step] = value
        self.log_probs[self.step] = log_prob
        self.step += 1

    def clear(self):
        self.step = 0


class PPO:
    def __init__(self, num_obs, num_act, device, lr=1e-3, gamma=0.99, lam=0.95,
                 clip=0.2, entropy_coef=0.01, value_coef=1.0,
                 num_learning_epochs=5, num_mini_batches=4,
                 desired_kl=0.01, max_lr=1e-2, min_lr=1e-5, adaptive_lr=True):
        self.device = device
        self.gamma, self.lam, self.clip = gamma, lam, clip
        self.entropy_coef, self.value_coef = entropy_coef, value_coef
        self.num_learning_epochs = num_learning_epochs
        self.num_mini_batches = num_mini_batches
        self.desired_kl = desired_kl
        self.max_lr, self.min_lr = max_lr, min_lr
        self.adaptive_lr = adaptive_lr

        self.ac = ActorCritic(num_obs, num_act).to(device)
        self.optimizer = optim.Adam(self.ac.parameters(), lr=lr, eps=1e-5)
        self.lr = lr

    @torch.no_grad()
    def act(self, obs_np):
        obs = torch.as_tensor(obs_np, dtype=torch.float32, device=self.device)
        action, log_prob, value = self.ac.act(obs)
        return action.cpu().numpy(), log_prob.cpu().numpy(), value.cpu().numpy()

    def update(self, storage, last_values):
        """GAE + 裁剪目标 + 自适应学习率"""
        num_steps, num_envs = storage.rewards.shape
        adv = torch.zeros_like(storage.rewards)
        last_gae = torch.zeros(num_envs, device=self.device)
        for t in reversed(range(num_steps)):
            if t == num_steps - 1:
                next_values = last_values
            else:
                next_values = storage.values[t + 1]
            next_nonterminal = 1.0 - storage.dones[t]
            delta = storage.rewards[t] + self.gamma * next_values * next_nonterminal - storage.values[t]
            last_gae = delta + self.gamma * self.lam * next_nonterminal * last_gae
            adv[t] = last_gae
        returns = adv + storage.values
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        obs = storage.obs.reshape(-1, storage.obs.shape[-1])
        actions = storage.actions.reshape(-1, storage.actions.shape[-1])
        old_log_probs = storage.log_probs.reshape(-1)
        adv_flat = adv.reshape(-1)
        returns_flat = returns.reshape(-1)

        batch_size = obs.shape[0]
        mini_batch_size = batch_size // self.num_mini_batches
        mean_kl, mean_surrogate, mean_value_loss = 0.0, 0.0, 0.0

        for _ in range(self.num_learning_epochs):
            perm = torch.randperm(batch_size, device=self.device)
            for i in range(self.num_mini_batches):
                idx = perm[i * mini_batch_size:(i + 1) * mini_batch_size]
                log_prob, entropy, value = self.ac.evaluate(obs[idx], actions[idx])
                ratio = torch.exp(log_prob - old_log_probs[idx])
                surrogate = torch.max(
                    -adv_flat[idx] * ratio,
                    -adv_flat[idx] * torch.clamp(ratio, 1 - self.clip, 1 + self.clip))
                surrogate = surrogate.mean()

                value_clipped = storage.values.reshape(-1)[idx] + torch.clamp(
                    value - storage.values.reshape(-1)[idx], -self.clip, self.clip)
                value_loss = torch.max((value - returns_flat[idx]) ** 2,
                                       (value_clipped - returns_flat[idx]) ** 2).mean()

                loss = surrogate + self.value_coef * value_loss - self.entropy_coef * entropy.mean()

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.ac.parameters(), 1.0)
                self.optimizer.step()

                with torch.no_grad():
                    # approx KL = mean((ratio-1) - log ratio)；ratio 可能下溢/上溢，先夹住再取对数
                    kl_est = torch.mean((ratio - 1) - torch.log(torch.clamp(ratio, 1e-6, 1e6)))
                    mean_kl += kl_est.item()
                    mean_surrogate += surrogate.item()
                    mean_value_loss += value_loss.item()

        # 自适应学习率：只在 KL 明显偏离目标时按 sqrt 比例调整，且单次调整不超过 2 倍
        # （rsl_rl 用 1.5 倍固定系数；这里因为并行规模小、KL 噪声大，改成更温和的规则）
        if self.adaptive_lr and np.isfinite(mean_kl) and mean_kl > 0:
            if mean_kl > self.desired_kl * 2.0:
                factor = max(0.7, float(np.sqrt(self.desired_kl / mean_kl)))
                self.lr = max(self.min_lr, self.lr * factor)
            elif mean_kl < self.desired_kl / 2.0 and self.lr < self.max_lr:
                factor = min(1.5, float(np.sqrt(self.desired_kl / max(mean_kl, 1e-6))))
                self.lr = min(self.max_lr, self.lr * factor)
        for g in self.optimizer.param_groups:
            g["lr"] = self.lr

        n = self.num_learning_epochs * self.num_mini_batches
        return dict(kl=mean_kl / n, surrogate=mean_surrogate / n, value_loss=mean_value_loss / n)
