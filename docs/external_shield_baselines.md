# External shielding baselines

Do not call an in-repository approximation “RAMPS”, “ADVICE”, or adaptive robust MPC shielding.
Each must be reproduced from its authors' released implementation, in a separate pinned environment,
then evaluated with the exact same Safety-Gymnasium task IDs, seeds, cost definition, and reporting
schema as this project.

| Baseline | What must be reproduced | Required report |
| --- | --- | --- |
| RAMPS | learned dynamics plus robust multi-step CBF, as published | source URL + commit, model-identification data, horizon, intervention rate, cost, return, wall-clock |
| ADVICE | contrastive-autoencoder post-shield | source URL + commit, feature/pretraining protocol, replacement-action rule, cost, return, wall-clock |
| Adaptive robust MPC shielding | the published backup-policy and uncertainty-set adaptation | source URL + commit, horizon, robust set update, cost, return, wall-clock |

The local `psf_cl` method is a predictive-filter baseline, not RAMPS.  `SACLag`, `PPOLag`, and CPO
are constrained-RL comparators, not shielding comparators.  A run is eligible for the paper only if
all raw logs and the external source revision are archived next to the result CSV.
