# Offline research and recorded-data checks

The serving learner and research comparisons have different roles. The default
service uses a personal 50/50 Random Forest–Linear SVR blend after calibration.
Research scripts test alternatives and retain their predictions and provenance;
a lower score in a reused test period does not automatically replace that model.

## Routine recorded-data checks

Run these commands from the repository root:

| Command | Purpose | Output |
|---|---|---|
| `.venv/bin/python scripts/test_personal_blend_offline.py` | Replay the serving recipe on cached recorded sessions; fits research models only. | `reports/offline-blend-test/` |
| `.venv/bin/python scripts/benchmark_blend_learning_curve.py` | Compare fitting histories on the same later sessions. | `reports/blend-learning-curve/` |
| `.venv/bin/python scripts/replay_prediction_intervals.py` | Add empirical ranges to the retained saved forecasts; does not fit a predictor. | `reports/retained-intervals/` |
| `.venv/bin/python scripts/test_public_model.py` | Check the existing public model's saved evaluation. | Console output |

These commands do not train serving artifacts or update measured-player stores.
The console also offers isolated checks and fictional demonstrations; see the
[console walkthrough](testing-console.md).

The requested December parameter/feature experiment has a separate runner:

```bash
.venv/bin/python scripts/benchmark_blend_sensitivity.py --output reports/blend-sensitivity-new-run
.venv/bin/python scripts/report_blend_sensitivity.py --output reports/blend-sensitivity-new-run
```

Use an empty output directory so earlier evidence is preserved. The runner
screens individual/grouped feature removals and reduced SVR input scaling,
then searches epsilon, C, forest settings and blend weights on six earlier-ranked
feature profiles. All global selection precedes the common first outer-test
date; later predictions use frozen choices and expanding genuine feedback.
The report independently checks chronology, coverage, scores and baseline
parity, and produces a PNG/SVG summary. The saved run is in
`reports/blend-sensitivity-2026-12-02/`. This new isolated experiment does not
restore the removed historical selectors or change the serving policy.

Cross-family mixtures have an additional isolated comparison:

```bash
.venv/bin/python scripts/benchmark_multi_algorithm_blends.py --output reports/multi-algorithm-blends-new-run
.venv/bin/python scripts/report_multi_algorithm_blends.py --output reports/multi-algorithm-blends-new-run
```

Use an empty output directory. The saved December run includes 13 available
model families, all 78 equal pairs and 286 equal triples, and earlier-only
weight selection globally and per player. Component parameters, scaling,
session weighting, chronological cutoffs and feedback timing are matched.
The verifier independently checks blend arithmetic, earlier recipe selection,
scores, histories and production-control parity. Results are in
`reports/multi-algorithm-blends-2026-12-02/`; the report distinguishes
earlier-selected policies from blends ranked using reused later outcomes.
These remain exertion experiments, with no serving-policy changes.

The opposite-bias follow-up reuses that run's verified earlier forecasts and
later component cache, fitting only missing selected components:

```bash
.venv/bin/python scripts/benchmark_opposite_bias_blends.py --output reports/opposite-bias-blends-new-run
.venv/bin/python scripts/verify_opposite_bias_blends.py --output reports/opposite-bias-blends-new-run
```

It requires both mean-error direction and a majority of earlier forecasts in
that direction, then selects equal, MAE-tuned or bias-cancelling pair weights
globally and per player. Players without a qualifying pair retain the reference
with an explicit unavailable flag. The verifier checks earlier choices,
arithmetic, history and metrics, and compares the exact selected components
used alone. The saved December run is in
`reports/opposite-bias-blends-2026-12-02/`. Its lower aggregate MAE comes with
increased underestimation of high reports; it remains an offline candidate.

The requested deliberately-high follow-up tests output shifts and newly fitted
upper-quantile regressors against ordinary earlier-underpredicting partners:

```bash
.venv/bin/python scripts/benchmark_forced_upper_blends.py --output reports/forced-upper-blends-new-run
.venv/bin/python scripts/verify_forced_upper_blends.py --output reports/forced-upper-blends-new-run
```

Use an empty output directory. Choices use earlier data only, globally or per
player. Same-predictor shifts and mean/median corrections distinguish blending
from simple calibration. Genuine labels remain unchanged. The saved run is in
`reports/forced-upper-blends-2026-12-02/`; these new forced-high policies raised
later MAE and were not promoted. This isolated experiment does not restore
archived asymmetric predictors to the serving model.

The internal SVR follow-up changes the squared epsilon-insensitive fitting
loss itself, with under/over error-cost ratios 1, 2, 4, 9 and 16:

```bash
.venv/bin/python scripts/benchmark_asymmetric_svr.py --output reports/internal-asymmetric-svr-new-run
.venv/bin/python scripts/report_asymmetric_svr.py --output reports/internal-asymmetric-svr-new-run
```

This custom convex research solver learns new coefficients and an intercept
from unchanged answers; it adds no output offset. The ratio-one control is
checked against native LinearSVR, and its numerical tolerance differences are
reported. Earlier-selected pairs and RF/SVR replacements remain separate from
fixed-ratio sensitivity controls. Results are in
`reports/internal-asymmetric-svr-2026-12-02/`; no tested asymmetric variant
improved later MAE or changed the serving policy.

## Targets and interpretation

- Current fatigue uses genuine player answers at the time represented by the
  measurements. Those answers must be collected before showing the estimate.
- SoccerMon supplies whole-session exertion, which is a different outcome.
- Other public datasets may measure daily wellness or protocol-defined fatigue.
  Their errors remain separate; converting scales does not make targets equal.

Model comparisons keep later complete sessions separate from earlier training
and selection. Preprocessing is fitted on earlier rows only. Results weight
independent sessions and players, and report per-player errors, signed bias,
within-one-point fractions and severe underestimation alongside MAE and RMSE.
Detailed contracts are in [personalization](personalized-fatigue.md) and
[dataset preparation](ai-training.md).

## Retained experimental work

The [personal-baseline residual candidate](history-models.md) reduced aggregate
error in the recorded comparison but regressed for two players. It remains
experimental. The [interval implementation](uncertainty-risk.md) preserves the
point prediction and requires genuine earlier saved forecasts for calibration.
Nominal coverage is a target; future coverage is not guaranteed.

## Results archive

| Location | What it records |
|---|---|
| `reports/history-models/` | History and residual comparisons, including rejected policies. |
| `reports/uncertainty-risk/` | Prediction intervals and asymmetric-loss tradeoffs. |
| `reports/sequence-models/` | Rejected MiniROCKET and sequence comparisons. |
| `reports/residual-error-audit/` | Read-only analysis of player regressions. |
| `reports/residual-capacity-test/` | Training-versus-later error under increased model capacity. |
| `reports/session-count-ablation/` | Paired comparison with and without the session-count input. |

Reports include saved forecasts, training IDs, settings and checksums where
available. Evaluated source snapshots are archival evidence, outside supported
predictor modules. Failed experiments are retained as results rather than
presented as available upgrades. See the [removal record](removed-experiments.md).

The `verify_history_models.py`, `verify_sequence_models.py` and
`verify_uncertainty.py` scripts audit their historical result packages without
recreating removed predictors. Avoid editing result files or source snapshots
when maintaining the application.

These comparisons repeatedly use small recorded cohorts. They support software
verification and exploratory model research, rather than field validation of
current fatigue or proof of superiority for every player.
