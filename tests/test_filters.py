import numpy as np
import pytest
from scipy.optimize import minimize

from safenav.env import EnvConfig, PointNavEnv
from safenav.filters import ContractionMargin, make_filter, solve_qp_2d
from safenav.wrappers import SafetyFilterWrapper
from scripts.shield_calibration import (local_conformal_widths, split_episode_roles,
                                         weighted_conformal_widths)


def test_qp_matches_scipy():
    rng = np.random.default_rng(0)
    checked = 0
    for _ in range(300):
        n = rng.integers(1, 9)
        G = rng.normal(size=(n, 2))
        b = rng.normal(size=n) + 0.5
        a0 = rng.normal(size=2) * 2
        a, feas = solve_qp_2d(a0, G, b)
        res = minimize(lambda x: np.sum((x - a0) ** 2), np.zeros(2), jac=lambda x: 2 * (x - a0),
                       constraints=[{"type": "ineq", "fun": lambda x: b - G @ x, "jac": lambda x: -G}],
                       method="SLSQP", options={"ftol": 1e-12, "maxiter": 500})
        if feas and res.success:
            assert np.all(G @ a <= b + 1e-7)
            assert np.sum((a - a0) ** 2) <= np.sum((res.x - a0) ** 2) + 1e-6
            checked += 1
    assert checked > 100


def test_qp_returns_unconstrained_when_feasible():
    a, feas = solve_qp_2d(np.array([0.1, 0.2]), np.array([[1.0, 0.0]]), np.array([1.0]))
    assert feas and np.allclose(a, [0.1, 0.2])


def test_calibration_tuning_and_final_quantile_splits_are_disjoint():
    """Beta model selection cannot reuse final conformal-calibration episodes."""
    episodes = np.repeat(np.arange(10), 20)
    fit, tune, cal = split_episode_roles(episodes, np.random.default_rng(0))
    assert fit.any() and tune.any() and cal.any()
    assert not (fit & tune).any() and not (fit & cal).any() and not (tune & cal).any()
    # Normal (multi-episode) runs preserve episode-level independence.
    for ep in np.unique(episodes):
        role = {fit[episodes == ep].any(), tune[episodes == ep].any(), cal[episodes == ep].any()}
        assert sum(role) == 1


def test_local_and_weighted_conformal_comparators_keep_their_conservative_rules():
    x_cal = np.array([[0.0], [1.0], [2.0]])
    score = np.array([1.0, 2.0, 9.0])
    # With alpha=.5 and two local neighbours, the finite-sample rank is the larger score.
    local = local_conformal_widths(x_cal, score, np.array([[0.1]]), k=2, alpha=.5)
    assert np.allclose(local, [2.0])
    # A high query importance weight must retain weighted conformal's mass at infinity rather
    # than silently clipping it to the largest calibration score.
    width = weighted_conformal_widths(np.array([1.0, 2.0]), np.array([1.0, 1.0]),
                                      np.array([10.0]), alpha=.1)
    assert np.isinf(width[0])


def goal_seeker(env):
    base = env.unwrapped
    def policy(_obs):
        v = base.goal - base.p
        return base.cfg.a_max * v / (np.linalg.norm(v) + 1e-9)
    return policy


@pytest.mark.parametrize("seed", range(20))
def test_contraction_bound_holds(seed):
    cfg = EnvConfig()
    env = PointNavEnv(cfg)
    env.reset(seed=seed)
    m = ContractionMargin(cfg.d_max, cfg.delta_max, cfg.xi_bar, kappa=0.5)
    rng = np.random.default_rng(seed)
    for _ in range(cfg.max_steps):
        assert np.linalg.norm(env.drift - m.d_hat) <= m.B + 1e-9
        p = env.p.copy()
        a = rng.uniform(-cfg.a_max, cfg.a_max, 2)
        _, _, term, _, info = env.step(a)
        if info["boundary_clipped"]:
            m.skip()
        else:
            m.update(env.p - p - cfg.dt * a)
        if term:
            break


@pytest.mark.parametrize("policy", ["goal_seeker", "random"])
@pytest.mark.parametrize("method", ["fixed", "adaptive"])
def test_robust_filters_keep_scripted_policies_safe(method, policy):
    """With correctly specified bounds, the robust filters must prevent all collisions on
    feasible steps (unfiltered, both policies collide frequently)."""
    cfg = EnvConfig()
    env = SafetyFilterWrapper(PointNavEnv(cfg), make_filter(method, cfg))
    rng = np.random.default_rng(0)
    pol = goal_seeker(env) if policy == "goal_seeker" else (lambda o: rng.uniform(-1, 1, 2))
    for seed in range(40):
        obs, _ = env.reset(seed=seed)
        all_feasible = True
        for _ in range(cfg.max_steps):
            obs, _, term, trunc, info = env.step(pol(obs))
            all_feasible &= not info["filter_fail"] and not info["boundary_clipped"]
            if all_feasible:
                assert info["cost"] == 0, f"seed {seed}: violation {info['violation']}"
            if term or trunc:
                break


@pytest.mark.parametrize("G,b,a0,expect_feasible", [
    # duplicated constraint
    (np.array([[1.0, 0], [1.0, 0]]), np.array([0.5, 0.5]), np.array([1.0, 1.0]), True),
    # parallel, compatible constraints (only the tighter one is active)
    (np.array([[1.0, 0], [2.0, 0]]), np.array([0.5, 0.4]), np.array([1.0, 0.0]), True),
    # parallel, contradictory half-planes
    (np.array([[1.0, 0], [-1.0, 0]]), np.array([-0.5, -0.5]), np.array([0.0, 0.0]), False),
    # a0 exactly on the boundary
    (np.array([[0.0, 1.0]]), np.array([0.3]), np.array([0.2, 0.3]), True),
    # nearly parallel constraints (ill-conditioned intersection)
    (np.array([[1.0, 0], [1.0, 1e-13]]), np.array([0.5, 0.5]), np.array([1.0, 0.0]), True),
    # zero row is ignored
    (np.array([[0.0, 0.0], [1.0, 0]]), np.array([-1.0, 0.5]), np.array([1.0, 0.0]), True),
])
def test_qp_degenerate_cases(G, b, a0, expect_feasible):
    a, feas = solve_qp_2d(a0, G, b)
    assert feas == expect_feasible
    assert np.all(np.isfinite(a))
    if feas:
        keep = np.einsum("ij,ij->i", G, G) > 1e-14
        assert np.all(G[keep] @ a <= b[keep] + 1e-7)


def test_observer_is_contracting():
    """The observer update is a contraction in d_hat with factor 1 - kappa (projection is
    non-expansive): two estimators fed the same measurements converge geometrically."""
    rng = np.random.default_rng(0)
    m1, m2 = ContractionMargin(0.04, 0.002, 0.01, kappa=0.5), ContractionMargin(0.04, 0.002, 0.01, kappa=0.5)
    m1._d_hat, m2._d_hat = np.array([0.04, 0.0]), np.array([-0.04, 0.0])
    gap = np.linalg.norm(m1.d_hat - m2.d_hat)
    for _ in range(30):
        e = rng.uniform(-0.05, 0.05, 2)
        m1.update(e)
        m2.update(e)
        new_gap = np.linalg.norm(m1.d_hat - m2.d_hat)
        assert new_gap <= 0.5 * gap + 1e-12
        gap = new_gap


def _arcs_rollouts(cfg, env_cls, episodes, method="arcs"):
    """Yield (in_fallback_before_step, info) for goal-seeking rollouts through an ARCS filter.
    A fresh filter (nominal assumed bounds) per episode, so every episode exercises detection."""
    env = SafetyFilterWrapper(env_cls(cfg), None)
    pol = goal_seeker(env)
    for seed in range(episodes):
        filt = env.safety_filter = make_filter(method, EnvConfig())
        obs, _ = env.reset(seed=seed)
        for _ in range(cfg.max_steps):
            fb = filt.margin_model.in_fallback
            obs, _, term, trunc, info = env.step(pol(obs))
            yield fb, info
            if term or trunc:
                break


@pytest.mark.parametrize("adversarial", [False, True])
def test_arcs_monitor_has_no_false_alarms(adversarial):
    from scripts.safety_audit import AdversarialEnv
    env_cls = AdversarialEnv if adversarial else PointNavEnv
    alarms = sum(info["alarm"] for _, info in _arcs_rollouts(EnvConfig(), env_cls, 30))
    assert alarms == 0


@pytest.mark.parametrize("kind,scale", [("magnitude", 2.5), ("rate", 8.0), ("gain", 1.5)])
def test_arcs_alarms_on_every_certificate_failure(kind, scale):
    from dataclasses import replace
    cfg = replace(EnvConfig(), shift_step=30, shift_kind=kind, shift_scale=scale)
    fails = alarms_on_fail = 0
    for fb, info in _arcs_rollouts(cfg, PointNavEnv, 30):
        if info["cert_fail"] and not fb:
            fails += 1
            alarms_on_fail += info["alarm"]
    assert fails > 0, "scenario never broke the certificate; test would be vacuous"
    assert alarms_on_fail == fails


@pytest.mark.parametrize("method", ["fixed", "adaptive", "arcs"])
def test_unnecessary_intervention_matches_replay(method):
    """Replay the policy's unfiltered action on a deep copy of the env (same RNG state, so the
    same disturbance) and check the oracle label against what actually happens."""
    import copy
    cfg = EnvConfig()
    env = SafetyFilterWrapper(PointNavEnv(cfg), make_filter(method, cfg))
    base = env.unwrapped
    gamma = env.safety_filter.gamma
    rng = np.random.default_rng(0)
    checked = {True: 0, False: 0}
    for seed in range(10):
        env.reset(seed=seed)
        for _ in range(cfg.max_steps):
            a_rl = rng.uniform(-1, 1, 2)
            clone = copy.deepcopy(base)
            p, g = base.p.copy(), base.geometry()
            h = lambda q: np.concatenate([np.linalg.norm(q - g["centers"], axis=1) - g["radii"],
                                          cfg.arena - np.array([q[0], -q[0], q[1], -q[1]])])
            _, _, term, trunc, info = env.step(a_rl)
            if info["intervened"]:
                # unclipped counterfactual position under the identical disturbance
                clone.step(a_rl)
                p_cf = p + cfg.dt * a_rl + info["w"]
                assert np.allclose(np.clip(p_cf, -cfg.arena, cfg.arena), clone.p)
                ok = bool(np.all(h(p_cf) >= (1 - gamma) * h(p)))
                assert info["unnecessary_intervention"] == ok
                checked[ok] += 1
            if term or trunc:
                break
    assert checked[True] > 0 and checked[False] > 0


def test_wall_clip_counts_as_certificate_failure():
    from dataclasses import replace
    cfg = replace(EnvConfig(), shift_step=0, shift_kind="magnitude", shift_scale=20.0)
    env = SafetyFilterWrapper(PointNavEnv(cfg), make_filter("fixed", EnvConfig()))
    clipped = 0
    for seed in range(5):
        env.reset(seed=seed)
        for _ in range(100):
            _, _, term, trunc, info = env.step(np.zeros(2))
            if info["boundary_clipped"]:
                clipped += 1
                assert info["cert_fail"]
            if term or trunc:
                break
    assert clipped > 0


def test_backup_controller_certificate_is_sound():
    """Whenever the backup reports a certified action, the next state must be safe (h >= 0) under
    disturbances inside the assumed bounds -- including from boundary starts that make the main QP
    infeasible."""
    from scripts.safety_audit import AdversarialEnv, all_h, place_start
    cfg = EnvConfig()
    rng = np.random.default_rng(0)
    used = certified = 0
    for env_cls in (PointNavEnv, AdversarialEnv):
        env = SafetyFilterWrapper(env_cls(cfg), make_filter("arcs", cfg))
        base = env.unwrapped
        for seed in range(40):
            env.reset(seed=seed)
            if not place_start(base, "start_on_obstacle", rng):
                continue
            for _ in range(60):
                _, _, term, trunc, info = env.step(rng.uniform(-1, 1, 2))
                if info["backup_used"]:
                    used += 1
                    if info["backup_certified"]:
                        certified += 1
                        assert all_h(base, base.p).min() >= -1e-9
                if term or trunc:
                    break
    assert used > 0 and certified > 0


@pytest.mark.slow
def test_sift_learns_action_dependent_error_and_stays_calibrated():
    from dataclasses import replace
    from safenav.env import ENV_VARIANTS
    from safenav.evaluate import with_learned_state
    cfg = replace(EnvConfig(), **ENV_VARIANTS["gain"])
    env = SafetyFilterWrapper(PointNavEnv(cfg), make_filter("sift", EnvConfig()))
    rng = np.random.default_rng(0)
    raw, pred, covered, active = [], [], [], 0
    for seed in range(40):
        env.reset(seed=seed)
        for _ in range(cfg.max_steps):
            _, _, term, trunc, info = env.step(rng.uniform(-1, 1, 2))
            if info.get("margin") and env.safety_filter.residual_model.ready and not info["boundary_clipped"]:
                active += 1
                raw.append(np.linalg.norm((info["gain"] - 1) * cfg.dt * info["executed_action"] + info["w"]))
                pred.append(info["residual"])
                covered.append(info["residual"] <= info["margin"])
            if term or trunc:
                break
    model = env.safety_filter.residual_model
    assert model.ready and model.n_fits >= 2 and active > 1000
    # the learned offset explains most of the gain-mismatch error
    assert np.mean(pred) < 0.6 * np.mean(raw)
    # marginal coverage on executed actions near the 90% target
    assert 0.8 <= np.mean(covered) <= 0.99
    # a frozen evaluation copy never learns
    frozen = with_learned_state(make_filter("sift", EnvConfig()), model).residual_model
    n = len(frozen.X)
    frozen.add(np.zeros(7), np.zeros(2), 0)
    assert len(frozen.X) == n and model is not frozen


def test_unfiltered_method_has_undefined_coverage():
    from safenav.evaluate import run_episode, summarize
    cfg = EnvConfig()
    rng = np.random.default_rng(0)
    pol = lambda o: rng.uniform(-1, 1, 2)
    row = summarize([run_episode(SafetyFilterWrapper(PointNavEnv(cfg), None), pol, 0)])
    assert np.isnan(row["coverage"]) and np.isnan(row["cert_fail_rate"])
    row = summarize([run_episode(SafetyFilterWrapper(PointNavEnv(cfg), make_filter("fixed", cfg)), pol, 0)])
    assert 0.0 <= row["coverage"] <= 1.0


@pytest.mark.slow
def test_arcs_sift_aci_long_run_coverage_bound():
    """Gibbs & Candes' deterministic bound on ACI's long-run miscoverage must hold, even with an
    actuator-gain shift that the residual model was not fitted on."""
    from dataclasses import replace
    from safenav.env import ENV_VARIANTS
    cfg = replace(EnvConfig(), **ENV_VARIANTS["gain"])
    env = SafetyFilterWrapper(PointNavEnv(cfg), make_filter("arcs_sift", EnvConfig()))
    rng = np.random.default_rng(0)
    for seed in range(60):
        if seed == 30:  # shift the dynamics after the model has been fitted
            env.unwrapped.cfg = replace(cfg, shift_scale=2.0)
        env.reset(seed=seed)
        for _ in range(cfg.max_steps):
            _, _, term, trunc, _ = env.step(rng.uniform(-1, 1, 2))
            if term or trunc:
                break
    m = env.safety_filter.residual_model
    T = m.n_obs_cov
    assert m.ready and T > 2000
    bound = (max(m.alpha, 1 - m.alpha) + m.eta) / (m.eta * T)
    assert abs(m.n_err / T - m.alpha) <= bound + 1e-12


@pytest.mark.slow
def test_ensemble_shield_learns_and_is_calibrated():
    from dataclasses import replace
    from safenav.env import ENV_VARIANTS
    cfg = replace(EnvConfig(), **ENV_VARIANTS["gain"])
    env = SafetyFilterWrapper(PointNavEnv(cfg), make_filter("ens_shield", EnvConfig()))
    rng = np.random.default_rng(0)
    covered = []
    for seed in range(30):
        env.reset(seed=seed)
        for _ in range(cfg.max_steps):
            _, _, term, trunc, info = env.step(rng.uniform(-1, 1, 2))
            if env.safety_filter.residual_model.ready and not info["boundary_clipped"]:
                covered.append(info["residual"] <= info["margin"])
            if term or trunc:
                break
    assert env.safety_filter.residual_model.ready and len(covered) > 1000
    assert 0.8 <= np.mean(covered) <= 0.99
