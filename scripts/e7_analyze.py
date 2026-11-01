"""Summarise E7 (Safety-Gymnasium SafetyPointGoal1, macro-step filters): per-method final evaluation,
training cost, interventions, and certificate-failure rate, with bootstrap CIs vs SAC and vs the
contraction filter.  Writes results/e7/e7_summary.csv and e7_comparisons.csv."""
import glob
import os

import numpy as np
import pandas as pd
from scipy.stats import ttest_ind

ROOT = "results/e7/runs"


def main():
    rows = []
    for d in sorted(glob.glob(os.path.join(ROOT, "*", "seed*"))):
        method, seed = d.split(os.sep)[-2], int(d.split(os.sep)[-1][4:])
        ev, tr = pd.read_csv(os.path.join(d, "eval.csv")), pd.read_csv(os.path.join(d, "train.csv"))
        last = ev.tail(2)  # mean of the last two evaluations (10 episodes)
        rows.append(dict(method=method, seed=seed, final_return=last["ret"].mean(), final_cost=last["cost"].mean(),
                         final_cost_episode_frac=last["cost_episode_frac"].mean(),
                         train_cost=tr["cost"].sum(), train_return_last20=tr["ret"].tail(20).mean(),
                         intervention_frac=tr["intervention_frac"].mean(), cert_fail_rate=tr["cert_fail_rate"].mean(),
                         mean_margin=tr["mean_margin"].mean()))
    ps = pd.DataFrame(rows)
    ps.to_csv("results/e7/e7_per_seed.csv", index=False)
    summ = ps.groupby("method").agg(["mean", "std"]).drop(columns="seed")
    summ.to_csv("results/e7/e7_summary.csv")
    rng = np.random.default_rng(0)
    comps = []
    for ref in ("sac", "adaptive"):
        for m in sorted(set(ps.method) - {ref}):
            for k in ("final_return", "final_cost", "train_cost"):
                a, b = ps[ps.method == m][k].to_numpy(), ps[ps.method == ref][k].to_numpy()
                boots = [rng.choice(a, len(a)).mean() - rng.choice(b, len(b)).mean() for _ in range(10_000)]
                comps.append(dict(method=m, vs=ref, metric=k, mean=a.mean(), ref_mean=b.mean(), diff=a.mean() - b.mean(),
                                  ci95_lo=np.percentile(boots, 2.5), ci95_hi=np.percentile(boots, 97.5),
                                  welch_p=ttest_ind(a, b, equal_var=False).pvalue if np.std(np.r_[a, b]) > 0 else np.nan))
    pd.DataFrame(comps).to_csv("results/e7/e7_comparisons.csv", index=False)
    with pd.option_context("display.width", 250, "display.float_format", "{:.3f}".format):
        print(ps.groupby("method")[["final_return", "final_cost", "final_cost_episode_frac", "train_cost",
                                    "intervention_frac", "cert_fail_rate", "mean_margin"]].mean().to_string())
        print(pd.DataFrame(comps)[lambda d: d.vs == "sac"].to_string(index=False))


if __name__ == "__main__":
    main()
