# TacticalTrack adaptive model comparison

The adaptive policy cut mean absolute error by 1.32% versus the previous correction and 3.85% versus the original blend. This is a retrospective comparison on the same 136 SoccerMon whole-session exertion reports from five players. The project has reused these outcomes in earlier research, including the design of this follow-up. Live fatigue accuracy remains unverified.

| Metric | Original | Fixed correction | Adaptive |
|---|---:|---:|---:|
| Mean absolute error | 0.6562 | 0.6394 | 0.6309 |
| Root mean squared error | 0.8576 | 0.8236 | 0.8079 |
| Signed bias | +0.1100 | +0.0816 | +0.0848 |
| Within one point | 75.86% | 78.81% | 79.55% |
| Underestimate by over one point when rating exceeds 6 | 28.89% | 25.08% | 25.08% |

## How selection works

The original estimator averages a random forest and a linear SVR. The fixed correction adds half the mean fitted residual over the latest three completed labeled sessions, weighted equally by session. The adaptive policy chooses between them once for each player using earlier prediction errors.

The replay starts with 558 earlier sessions. For each player, the selector walks through the second half of their earlier history, capped at 64 evaluations. Each comparison uses only preceding sessions and labels available before the cutoff. Calendar dates supply order. Exact measurement and answer times are unknown. The selector chooses correction only for a strictly lower mean absolute error. It then freezes that choice, predicts each later session and incorporates its answer for subsequent fits. Each player has equal weight in the aggregate.

All 136 baseline and fixed-correction forecasts matched the previous saved results within 1e-10. A separate calculation verified each selection and reproduced the adaptive mean absolute error.

## Project use

The optional Python policy is `CONTINUOUS_ADAPTIVE` in `tacticaltrack.personal_learning`. Pass it as the learner's `learning_policy`. It requires six earlier comparisons plus a separate activation holdout. A corrected model must also beat the original on that holdout. The replay compares forecasts before applying deployment gates. The default policy stays on the original blend. Restart a running service to load edited Python code.

Run `.venv/bin/python scripts/benchmark_recent_residual.py` in the project to recreate the comparison under `reports/recent-residual-v2/`.
