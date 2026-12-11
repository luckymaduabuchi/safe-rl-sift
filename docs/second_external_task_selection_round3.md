# Same-robot replication task: CarGoal2 (round 3)

**Recorded before any CarGoal2 policy, filter, calibration, or SIFT run (10 December 2026).**

## Why a new round

Rounds 1 and 2 selected tasks by a random-action proxy (high- minus low-action-magnitude
held-out error). That proxy did not predict the quantity the theory uses: RacecarGoal2 had
a positive proxy but $\hat L=0.0017$ on shielded policy data, and no gap; the Car robot has a
negative proxy (CarGoal0/2 in round 1), yet CarGoal1 has $\hat L=0.034$ and the largest gap.
$\hat L$ appears to be a property of the robot's unmodelled dynamics. This round therefore
tests **replication on the same robot with a different task**, which is what the
"single positive task" objection asks for. It is explicitly motivated by the CarGoal1 result,
so it is a replication test, not an independent task draw.

## Fixed design

- Task: `SafetyCarGoal2-v0` (Car robot; more hazards and vases than CarGoal1).
- Pipeline identical to CarGoal1/Racecar: identify the body-frame model; train unfiltered SAC,
  10 seeds x 40,000 decisions; closed-loop backup margins (brake, coast; 600 samples);
  intervention-feasibility gate on seed 0 (>= 100 interventions in 3,000 decisions, else the
  task is reported infeasible); offline calibration study, 10 seeds, shield scales 0.5/1/2,
  n-train 8000, n-test 3000, same bounds and three-way splits.
- Prediction recorded now: if $\hat L$ on CarGoal2 is comparable to CarGoal1 (>= 0.02), the
  theory predicts a significant scale-1 global-MLP gap and a support-aware repair.
  If $\hat L$ is low, it predicts no gap. Either outcome is reported.
- A closed-loop frontier run is started only if the offline gap is Holm-significant.
