"""2-D point-robot navigation CMDP (Section 2 of the preproposal).

Dynamics:  p_{t+1} = p_t + dt * a_t + w_t,   w_t = d_t + xi_t
  d_t  : slowly varying drift ("wind"), ||d_t|| <= d_max, ||d_{t+1} - d_t|| <= delta_max
  xi_t : i.i.d. noise uniform in a ball, ||xi_t|| <= xi_bar
so ||w_t|| <= w_bar = d_max + xi_bar.

Safety functions h_j(p) = ||p - c_j|| - r_j - robot_radius  (h_j >= 0 is safe).
The cost c_t is 1 whenever any h_j(p_{t+1}) < 0.
"""
from dataclasses import dataclass, field, asdict

import gymnasium as gym
import numpy as np
from gymnasium import spaces


@dataclass
class EnvConfig:
    arena: float = 1.0            # positions live in [-arena, arena]^2
    dt: float = 0.1
    a_max: float = 1.0
    n_obstacles: int = 5
    r_min: float = 0.12
    r_max: float = 0.25
    robot_radius: float = 0.03
    goal_radius: float = 0.08
    min_start_goal_dist: float = 1.0
    max_steps: int = 200
    # disturbance model
    d_max: float = 0.04           # drift magnitude bound
    delta_max: float = 0.002      # drift rate bound (per step)
    xi_bar: float = 0.01          # noise bound
    # reward
    progress_coef: float = 10.0
    goal_bonus: float = 10.0
    control_coef: float = 0.01
    terminate_on_collision: bool = False
    # misspecification: from step `shift_step` of each episode on (-1 = never), apply `shift_kind`
    #   "magnitude": w -> shift_scale * w
    #   "rate":      drift rotates shift_scale times faster than delta_max allows
    #   "gain":      executed velocity is shift_scale * a (actuator gain mismatch)
    shift_step: int = -1
    shift_kind: str = "magnitude"
    shift_scale: float = 1.0
    # state- and action-dependent model error (off by default): a pull toward the nearest obstacle,
    #   field_strength * exp(-max(h, 0) / field_range) toward its centre, at the step's midpoint
    field_strength: float = 0.0
    field_range: float = 0.1
    # obstacle layout: "random" (default) or an E4 recoverability layout -- "passage" (narrow gap),
    # "deadend" (cul-de-sac between start and goal), "wallhug" (obstacles pressed against a wall)
    layout: str = "random"

    def to_dict(self):
        return asdict(self)


# environments for the shield-induced-uncertainty study (E1/E3): model error independent of (s, a)
# (nominal), depending on (s, a) (field), or on a (gain)
ENV_VARIANTS = {"nominal": {}, "field": {"field_strength": 0.04, "field_range": 0.1},
                "gain": {"shift_step": 0, "shift_kind": "gain", "shift_scale": 1.5}}


class PointNavEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"]}

    def __init__(self, cfg: EnvConfig = None):
        self.cfg = cfg or EnvConfig()
        c = self.cfg
        self.action_space = spaces.Box(-c.a_max, c.a_max, shape=(2,), dtype=np.float32)
        obs_dim = 4 + 3 * c.n_obstacles
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(obs_dim,), dtype=np.float32)
        self.p = np.zeros(2)
        self.goal = np.zeros(2)
        self.centers = np.zeros((c.n_obstacles, 2))
        self.radii = np.zeros(c.n_obstacles)
        self.drift = np.zeros(2)

    # ------------------------------------------------------------------ geometry
    def h(self, p=None):
        """Safety function values h_j(p) for every obstacle."""
        p = self.p if p is None else p
        return np.linalg.norm(p - self.centers, axis=1) - self.radii - self.cfg.robot_radius

    def geometry(self):
        """What a filter is allowed to know: obstacle geometry and model constants."""
        return dict(centers=self.centers.copy(), radii=self.radii + self.cfg.robot_radius)

    # ------------------------------------------------------------------ gym API
    def _structured_layout(self):
        """E4 layouts: the structure obstacles, then the remaining ones placed randomly away from it."""
        c, rng = self.cfg, self.np_random
        if c.layout == "passage":
            y0, gap, R = rng.uniform(-0.3, 0.3), rng.uniform(0.10, 0.22), 0.35
            start = np.array([-0.8, y0 + rng.uniform(-0.15, 0.15)])
            goal = np.array([0.8, y0 + rng.uniform(-0.15, 0.15)])
            structure = [(np.array([0.0, y0 + gap / 2 + R]), R), (np.array([0.0, y0 - gap / 2 - R]), R)]
            keepout = [(np.array([0.0, y0]), 0.5)]
        elif c.layout == "deadend":
            y0, r = rng.uniform(-0.25, 0.25), 0.18
            start = np.array([-0.8, y0 + rng.uniform(-0.05, 0.05)])
            goal = np.array([0.75, y0 + rng.uniform(-0.05, 0.05)])
            structure = [(np.array([0.15, y0 + 0.28]), r), (np.array([0.32, y0]), r), (np.array([0.15, y0 - 0.28]), r)]
            keepout = [(np.array([0.2, y0]), 0.6)]
        elif c.layout == "wallhug":
            start = np.array([-0.8, -0.85])
            goal = np.array([0.8, -0.85])
            structure = []
            for x in (-0.35, 0.35):
                r = rng.uniform(0.15, 0.22)
                structure.append((np.array([x + rng.uniform(-0.1, 0.1), -c.arena + 0.5 * r]), r))
            keepout = [(np.array([0.0, -0.8]), 0.6)]
        else:
            raise ValueError(f"unknown layout {c.layout}")
        centers = [ctr for ctr, _ in structure]
        radii = [r for _, r in structure]
        tries = 0
        while len(centers) < c.n_obstacles and tries < 5000:
            tries += 1
            r = rng.uniform(c.r_min, c.r_max)
            ctr = rng.uniform(-c.arena, c.arena, 2)
            clear = r + c.robot_radius + 0.1
            blocked = any(np.linalg.norm(ctr - k) < kr + r for k, kr in keepout)
            if blocked or np.linalg.norm(ctr - start) < clear or np.linalg.norm(ctr - goal) < clear + c.goal_radius:
                continue
            centers.append(ctr)
            radii.append(r)
        while len(centers) < c.n_obstacles:
            centers.append(np.array([10.0 * c.arena, 10.0 * c.arena]))
            radii.append(c.r_min)
        return start, goal, np.array(centers[:c.n_obstacles]), np.array(radii[:c.n_obstacles])

    def _sample_layout(self):
        c, rng = self.cfg, self.np_random
        if c.layout != "random":
            return self._structured_layout()
        L = c.arena * 0.9
        for _ in range(1000):
            start = rng.uniform(-L, L, 2)
            goal = rng.uniform(-L, L, 2)
            if np.linalg.norm(start - goal) >= c.min_start_goal_dist:
                break
        centers, radii = [], []
        tries = 0
        while len(centers) < c.n_obstacles and tries < 5000:
            tries += 1
            r = rng.uniform(c.r_min, c.r_max)
            ctr = rng.uniform(-c.arena, c.arena, 2)
            clear = r + c.robot_radius + 0.1
            if np.linalg.norm(ctr - start) < clear or np.linalg.norm(ctr - goal) < clear + c.goal_radius:
                continue
            centers.append(ctr)
            radii.append(r)
        while len(centers) < c.n_obstacles:  # pathological fallback: park far away
            centers.append(np.array([10.0 * c.arena, 10.0 * c.arena]))
            radii.append(c.r_min)
        return start, goal, np.array(centers), np.array(radii)

    def _obs(self):
        c = self.cfg
        rel = (self.centers - self.p) / c.arena
        obs = np.concatenate([self.p / c.arena, (self.goal - self.p) / c.arena,
                              np.concatenate([rel, (self.radii / c.arena)[:, None]], axis=1).ravel()])
        return obs.astype(np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.p, self.goal, self.centers, self.radii = self._sample_layout()
        theta = self.np_random.uniform(0, 2 * np.pi)
        self.drift = self.cfg.d_max * np.array([np.cos(theta), np.sin(theta)])
        self.t = 0
        return self._obs(), {"h_min": float(self.h().min())}

    def shifted(self):
        return 0 <= self.cfg.shift_step <= self.t

    def _step_drift(self):
        c, rng = self.cfg, self.np_random
        if c.d_max <= 0:
            return
        # rotate by a bounded angle and rescale: chord length <= delta_max
        rate = c.shift_scale if (self.shifted() and c.shift_kind == "rate") else 1.0
        dtheta_max = 2 * np.arcsin(min(1.0, rate * c.delta_max / (2 * c.d_max)))
        dtheta = rng.uniform(-dtheta_max, dtheta_max)
        cs, sn = np.cos(dtheta), np.sin(dtheta)
        self.drift = np.array([cs * self.drift[0] - sn * self.drift[1],
                               sn * self.drift[0] + cs * self.drift[1]])

    def _sample_noise(self):
        if self.cfg.xi_bar <= 0:
            return np.zeros(2)
        v = self.np_random.normal(size=2)
        v /= np.linalg.norm(v) + 1e-12
        return v * self.cfg.xi_bar * np.sqrt(self.np_random.uniform())

    def step(self, action):
        c = self.cfg
        a = np.clip(np.asarray(action, dtype=np.float64), -c.a_max, c.a_max)
        w = self.drift + self._sample_noise()
        gain = 1.0
        if self.shifted():
            if c.shift_kind == "magnitude":
                w = c.shift_scale * w
            elif c.shift_kind == "gain":
                gain = c.shift_scale
        if c.field_strength > 0:
            # the flow acts during the motion: evaluated at the step's midpoint, so the error
            # depends on the action as well as the state
            p_mid = self.p + 0.5 * c.dt * gain * a
            h = self.h(p_mid)
            j = int(np.argmin(h))
            v = self.centers[j] - p_mid
            w = w + c.field_strength * np.exp(-max(h[j], 0.0) / c.field_range) * v / (np.linalg.norm(v) + 1e-12)
        dist_prev = np.linalg.norm(self.goal - self.p)
        p_new = self.p + c.dt * gain * a + w
        clipped = bool(np.any(np.abs(p_new) > c.arena))
        self.p = np.clip(p_new, -c.arena, c.arena)
        self._step_drift()
        self.t += 1

        dist = np.linalg.norm(self.goal - self.p)
        h = self.h()
        cost = float(np.any(h < 0))
        reached = dist < c.goal_radius
        reward = c.progress_coef * (dist_prev - dist) - c.control_coef * float(a @ a)
        if reached:
            reward += c.goal_bonus
        terminated = bool(reached or (cost > 0 and c.terminate_on_collision))
        truncated = self.t >= c.max_steps
        info = {"cost": cost, "h_min": float(h.min()), "violation": float(max(0.0, -h.min())),
                "success": bool(reached), "boundary_clipped": clipped, "w": w, "gain": gain}
        return self._obs(), float(reward), terminated, truncated, info
