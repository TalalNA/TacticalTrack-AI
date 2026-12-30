# Causal history and residual models

`src/tacticaltrack/history_models.py` retains causal personal context and the
lower-average-error residual candidate. It does not change the serving policy
or rewrite saved player artifacts. Tests are in `tests/test_history_models.py`.

## Learned personal context

`causal_session_context` constructs version-1 inputs from genuine earlier
completed sessions of the same player. It uses the mean, recent-three and
recent-ten mean, and variability of earlier reports; earlier session count;
time since the previous completed session; and current measured workload
standardized relative to earlier personal workload. These are statistical
context features, not physiological recovery estimates.

The history frame supplies `player_id`, `session_id`, `started_at`,
`completed_at`, `label_available_at`, `report_0_10` and the requested measured
workload columns. Query frames require player/session/start and measured
workload, but no answers. All ordering times must be known and timezone-aware.
A prior session qualifies only when both completion and label availability
precede the query session's start. The same session is excluded even if it
contains earlier reports. Another player's answers cannot enter personal context.
Each independent session contributes one mean. Before five eligible sessions,
context is explicitly unavailable rather than invented.

## Retained model

`HistoryResidualBlend` learns the deviation of a genuine report from the causal
prior personal mean. Both RF and SVR reconstruct the report score by adding that
mean, reject nonfinite predictions, and bound each component before averaging.
Scaling is learned from training-session weights only. Its `explain` method
exposes the prior mean, each learned residual, clipping and the exact average;
these are not causal or SHAP claims.

This candidate's recorded aggregate MAE was 0.626165, versus 0.656202 for the
original blend. It improved three players and worsened two on the reused data.
It remains experimental; the active serving blend has not been replaced.
The higher-error temporal, shared, recent-error correction and model-selection
experiments were removed at the user's request. See
[the removal record](removed-experiments.md).

Existing hardware features, the production 50/50 recipe and old artifacts retain
their meanings. Signed relative/residual inputs use a separate context contract
and must not pass through the nonnegative physical-magnitude validator.

## Verification and historical evidence

```bash
.venv/bin/python -m pytest -q tests/test_history_models.py
.venv/bin/python scripts/replay_prediction_intervals.py
```

The interval replay reads only saved forecasts of the two retained predictors;
it does not train a model. The earlier `reports/history-models/REPORT.md` and
its checkpoints remain historical evidence, including rejected methods.
`scripts/verify_history_models.py` audits those old records without recreating
any removed predictor. The exact evaluated source snapshots in reports are
archival material, outside the supported model modules and experiment runners.

The available SoccerMon observations measure whole-session exertion. Their
ordering dates are not verified sensor/report arrival timestamps. Reusing the
same historical tests makes this exploratory model research. It does not
establish current-fatigue accuracy, calibrated uncertainty, causal recovery
effects or superiority on unseen players. Future serving integration requires
matching genuine labels, complete causal context and the existing independent
baseline/incumbent promotion gates.
