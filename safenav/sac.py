"""Soft Actor-Critic (Haarnoja et al., 2018) with an optional Lagrangian cost critic (SAC-Lag)."""
import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

LOG_STD_MIN, LOG_STD_MAX = -5.0, 2.0


def mlp(inp, out, hidden=256, depth=2):
    layers, d = [], inp
    for _ in range(depth):
        layers += [nn.Linear(d, hidden), nn.ReLU()]
        d = hidden
    layers.append(nn.Linear(d, out))
    return nn.Sequential(*layers)


class Actor(nn.Module):
    def __init__(self, obs_dim, act_dim, act_scale, hidden=256):
        super().__init__()
        self.net = mlp(obs_dim, 2 * act_dim, hidden)
        self.register_buffer("act_scale", torch.as_tensor(act_scale, dtype=torch.float32))

    def forward(self, obs, deterministic=False):
        mu, log_std = self.net(obs).chunk(2, dim=-1)
        log_std = log_std.clamp(LOG_STD_MIN, LOG_STD_MAX)
        std = log_std.exp()
        u = mu if deterministic else mu + std * torch.randn_like(mu)
        a = torch.tanh(u)
        logp = (-0.5 * ((u - mu) / std) ** 2 - log_std - 0.5 * np.log(2 * np.pi)).sum(-1)
        logp -= (2 * (np.log(2) - u - F.softplus(-2 * u))).sum(-1)
        return a * self.act_scale, logp


class TwinQ(nn.Module):
    def __init__(self, obs_dim, act_dim, hidden=256, nonneg=False):
        super().__init__()
        self.q1 = mlp(obs_dim + act_dim, 1, hidden)
        self.q2 = mlp(obs_dim + act_dim, 1, hidden)
        self.nonneg = nonneg  # cost values are >= 0: softplus output

    def forward(self, obs, act):
        x = torch.cat([obs, act], dim=-1)
        q1, q2 = self.q1(x).squeeze(-1), self.q2(x).squeeze(-1)
        if self.nonneg:
            q1, q2 = F.softplus(q1), F.softplus(q2)
        return q1, q2


class EnsembleQ(nn.Module):
    """N independent non-negative Q heads (cost critic, SAC-Lag v4)."""

    def __init__(self, obs_dim, act_dim, hidden=256, n=5):
        super().__init__()
        self.heads = nn.ModuleList([mlp(obs_dim + act_dim, 1, hidden) for _ in range(n)])

    def forward(self, obs, act):
        x = torch.cat([obs, act], dim=-1)
        return tuple(F.softplus(h(x)).squeeze(-1) for h in self.heads)


class ReplayBuffer:
    def __init__(self, obs_dim, act_dim, size):
        self.obs = np.zeros((size, obs_dim), np.float32)
        self.next_obs = np.zeros((size, obs_dim), np.float32)
        self.act = np.zeros((size, act_dim), np.float32)
        self.rew = np.zeros(size, np.float32)
        self.cost = np.zeros(size, np.float32)
        self.done = np.zeros(size, np.float32)
        self.size, self.ptr, self.n = size, 0, 0

    def add(self, o, a, r, c, o2, d):
        i = self.ptr
        self.obs[i], self.act[i], self.rew[i], self.cost[i], self.next_obs[i], self.done[i] = o, a, r, c, o2, d
        self.ptr = (i + 1) % self.size
        self.n = min(self.n + 1, self.size)

    def sample(self, batch, device):
        idx = np.random.randint(0, self.n, batch)
        t = lambda x: torch.as_tensor(x[idx], device=device)
        return t(self.obs), t(self.act), t(self.rew), t(self.cost), t(self.next_obs), t(self.done)


class SAC:
    def __init__(self, obs_dim, act_dim, act_scale, lr=3e-4, gamma=0.99, tau=0.005, hidden=256,
                 lagrangian=False, cost_limit=2.0, lambda_lr=0.005, lambda_max=float("inf"), lambda_window=10,
                 cost_gamma=0.99, cost_target="max", lagrangian_mode="dual", pid=(0.05, 0.005, 0.05),
                 cost_ensemble=0, ucb_kappa=1.0, device="cpu"):
        self.device = torch.device(device)
        self.gamma, self.tau, self.cost_gamma = gamma, tau, cost_gamma
        self.actor = Actor(obs_dim, act_dim, act_scale, hidden).to(self.device)
        self.q = TwinQ(obs_dim, act_dim, hidden).to(self.device)
        self.q_targ = copy.deepcopy(self.q).requires_grad_(False)
        self.act_scale = torch.as_tensor(act_scale, dtype=torch.float32, device=self.device)
        self.log_alpha = torch.zeros(1, requires_grad=True, device=self.device)
        self.target_entropy = -float(act_dim)
        self.pi_opt = torch.optim.Adam(self.actor.parameters(), lr=lr)
        self.q_opt = torch.optim.Adam(self.q.parameters(), lr=lr)
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=lr)

        self.lagrangian = lagrangian
        if lagrangian:
            # The actor minimises lambda * Qc, so it actively seeks actions where an unconstrained
            # cost critic under-estimates; bootstrapping on those actions drove Qc negative (v1
            # diagnosis).  Costs lie in [0, 1], so Qc is kept in [0, 1 / (1 - cost_gamma)].
            # v4 option: an ensemble cost critic penalised at mean + kappa * std, so the actor would
            # have to exploit every member at once (the v1-v3 failure was exploitation of one critic)
            self.qc = (EnsembleQ(obs_dim, act_dim, hidden, cost_ensemble) if cost_ensemble
                       else TwinQ(obs_dim, act_dim, hidden, nonneg=True)).to(self.device)
            self.qc_max = 1.0 / (1.0 - cost_gamma)
            self.qc_targ = copy.deepcopy(self.qc).requires_grad_(False)
            self.qc_opt = torch.optim.Adam(self.qc.parameters(), lr=lr)
            self.cost_limit, self.lambda_lr, self.lambda_max, self.lam = cost_limit, lambda_lr, lambda_max, 0.0
            self.lambda_window, self.recent_costs = lambda_window, []
            # how the twin cost critics are combined: "max" (pessimistic) or "mean"
            self.qc_reduce = {"max": lambda *q: torch.stack(q).max(0).values,
                              "mean": lambda *q: torch.stack(q).mean(0),
                              "ucb": lambda *q: torch.stack(q).mean(0) + ucb_kappa * torch.stack(q).std(0)}[cost_target]
            # "dual": projected gradient ascent; "pid": PID Lagrangian (Stooke et al., 2020)
            self.lagrangian_mode, (self.kp, self.ki, self.kd) = lagrangian_mode, pid
            self.pid_integral, self.prev_jc = 0.0, None

    @property
    def alpha(self):
        return self.log_alpha.exp().item()

    @torch.no_grad()
    def act(self, obs, deterministic=False):
        o = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        return self.actor(o, deterministic)[0][0].cpu().numpy()

    def update_lambda(self, episode_cost):
        """Projected dual ascent on the episodic cost constraint J_c <= cost_limit, using a moving
        average of recent episode costs; lambda is capped so the actor objective cannot collapse
        onto the cost term alone."""
        if self.lagrangian:
            self.recent_costs = (self.recent_costs + [episode_cost])[-self.lambda_window:]
            j_c = float(np.mean(self.recent_costs))
            if self.lagrangian_mode == "pid":
                err = j_c - self.cost_limit
                self.pid_integral = max(0.0, self.pid_integral + err)
                deriv = 0.0 if self.prev_jc is None else max(0.0, j_c - self.prev_jc)
                self.prev_jc = j_c
                self.lam = min(self.lambda_max, max(0.0, self.kp * err + self.ki * self.pid_integral + self.kd * deriv))
            else:
                self.lam = min(self.lambda_max, max(0.0, self.lam + self.lambda_lr * (j_c - self.cost_limit)))

    def update(self, batch):
        o, a, r, c, o2, d = batch
        alpha = self.log_alpha.exp().detach()
        with torch.no_grad():
            a2, logp2 = self.actor(o2)
            q_t = torch.min(*self.q_targ(o2, a2)) - alpha * logp2
            y = r + self.gamma * (1 - d) * q_t
        q1, q2 = self.q(o, a)
        q_loss = F.mse_loss(q1, y) + F.mse_loss(q2, y)
        self.q_opt.zero_grad()
        q_loss.backward()
        self.q_opt.step()
        stats = {"q_loss": q_loss.item()}

        if self.lagrangian:
            with torch.no_grad():
                yc = c + self.cost_gamma * (1 - d) * self.qc_reduce(*self.qc_targ(o2, a2))
                yc = yc.clamp(0.0, self.qc_max)
            qc_loss = sum(F.mse_loss(q, yc) for q in self.qc(o, a))
            self.qc_opt.zero_grad()
            qc_loss.backward()
            self.qc_opt.step()
            stats["qc_loss"] = qc_loss.item()

        a_pi, logp = self.actor(o)
        q_pi = torch.min(*self.q(o, a_pi))
        pi_loss = alpha * logp - q_pi
        if self.lagrangian:
            qc_pi = self.qc_reduce(*self.qc(o, a_pi))
            pi_loss = (pi_loss + self.lam * qc_pi) / (1.0 + self.lam)
            stats["qc_pi"] = qc_pi.mean().item()
        pi_loss = pi_loss.mean()
        self.pi_opt.zero_grad()
        pi_loss.backward()
        self.pi_opt.step()

        alpha_loss = -(self.log_alpha * (logp.detach() + self.target_entropy)).mean()
        self.alpha_opt.zero_grad()
        alpha_loss.backward()
        self.alpha_opt.step()

        with torch.no_grad():
            pairs = [(self.q, self.q_targ)] + ([(self.qc, self.qc_targ)] if self.lagrangian else [])
            for net, targ in pairs:
                for p, pt in zip(net.parameters(), targ.parameters()):
                    pt.mul_(1 - self.tau).add_(self.tau * p)
        stats.update(pi_loss=pi_loss.item(), alpha=alpha.item(), q_pi=q_pi.mean().item())
        return stats

    def state_dict(self):
        sd = {"actor": self.actor.state_dict(), "q": self.q.state_dict(), "log_alpha": self.log_alpha.detach()}
        if self.lagrangian:
            sd.update(qc=self.qc.state_dict(), lam=self.lam)
        return sd

    def load_state_dict(self, sd):
        self.actor.load_state_dict(sd["actor"])
        self.q.load_state_dict(sd["q"])
        if self.lagrangian and "qc" in sd:
            self.qc.load_state_dict(sd["qc"])
            self.lam = sd["lam"]
