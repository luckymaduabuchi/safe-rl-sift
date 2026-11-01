"""Gym wrapper that places a safety filter between the policy and the environment."""
import gymnasium as gym
import numpy as np


class SafetyFilterWrapper(gym.Wrapper):
    """Filters every action, learns from the observed one-step model error e_t, and reports
    intervention statistics in `info`.  With `safety_filter=None` it is a pass-through that still
    emits the same info keys, so all methods are logged identically."""

    def __init__(self, env, safety_filter=None):
        super().__init__(env)
        self.safety_filter = safety_filter

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        if self.safety_filter is not None:
            self.safety_filter.reset()
        return obs, info

    def step(self, action):
        base = self.env.unwrapped
        a_rl = np.clip(np.asarray(action, dtype=np.float64), -base.cfg.a_max, base.cfg.a_max)
        p = base.p.copy()
        f_info = {"feasible": True, "margin": 0.0, "time": 0.0}
        a = a_rl
        cert_fail = False
        d_hat_used = np.zeros(2)  # unfiltered methods: nominal model p + dt a
        if self.safety_filter is not None:
            geom = base.geometry()
            d_hat_used = self.safety_filter.margin_model.d_hat.copy()
            a, f_info = self.safety_filter(p, a_rl, geom["centers"], geom["radii"])
            # filters with an action-dependent predictor (SIFT) report the offset they actually used
            d_hat_used = f_info.get("d_hat_used", d_hat_used)
        predicted_next = p + base.cfg.dt * a + d_hat_used

        obs, reward, terminated, truncated, info = self.env.step(a)

        delta = float(np.linalg.norm(a - a_rl))
        intervened, unnecessary = delta > 1e-6, False
        # true one-step model error (also defined when the wall clipped the motion);
        # evaluator-side only -- a filter itself sees just the clipped position
        e_true = (info["gain"] - 1.0) * base.cfg.dt * a + info["w"]
        residual_vec = e_true - d_hat_used
        residual = float(np.linalg.norm(residual_vec))
        info.update(state_position=p, predicted_next=predicted_next, observed_next=base.p.copy(),
                    residual_vec=residual_vec)
        if self.safety_filter is not None:
            # certificate check: the one-step proof needs ||e - d_hat|| <= margin; reaching a wall
            # means the wall constraint's certificate failed
            cert_fail = residual > f_info["margin"] + 1e-9 or info["boundary_clipped"]
            if info["boundary_clipped"]:
                self.safety_filter.skip()
            else:
                self.safety_filter.observe(base.p - p - base.cfg.dt * a)
            if intervened:
                unnecessary = self._oracle_accepts(p, a_rl, info, geom)
        mm = getattr(self.safety_filter, "margin_model", None)
        # unfiltered methods have no certificate: coverage / certificate failure are undefined for them
        info.update(filtered=self.safety_filter is not None, cert_fail=cert_fail, residual=residual,
                    alarm=bool(getattr(mm, "last_alarm", False)),
                    fallback=bool(getattr(mm, "in_fallback", False)),
                    bound_scale=float(getattr(mm, "scale", 1.0)))

        info.update(executed_action=a.astype(np.float32), proposed_action=a_rl,
                    intervened=intervened, unnecessary_intervention=unnecessary, intervention_norm=delta,
                    filter_fail=not f_info["feasible"], filter_time=f_info["time"],
                    backup_used=f_info.get("backup_used", False),
                    backup_certified=f_info.get("backup_certified", False),
                    margin=f_info["margin"])
        return obs, reward, terminated, truncated, info

    def _oracle_accepts(self, p, a_rl, info, geom):
        """Counterfactual: would a barrier filter with the same gamma but *perfect knowledge of
        this step's disturbance* have accepted the policy's action?  If so, the intervention was
        unnecessary.  Uses the exact (non-linearised) safety functions, obstacles and walls."""
        base = self.env.unwrapped
        gamma = self.safety_filter.gamma
        p_cf = p + base.cfg.dt * info["gain"] * a_rl + info["w"]
        h = lambda q: np.concatenate([np.linalg.norm(q - geom["centers"], axis=1) - geom["radii"],
                                      base.cfg.arena - np.array([q[0], -q[0], q[1], -q[1]])])
        return bool(np.all(h(p_cf) >= (1 - gamma) * h(p)))
