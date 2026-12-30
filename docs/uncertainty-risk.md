# Advisory prediction intervals

`uncertainty.py` provides empirical prediction ranges without changing the
point prediction. The higher-error quantile/asymmetric learners have been
removed; see [the removal record](removed-experiments.md).

## Advisory ranges in the prediction API

`predict_report_with_reliability` returns `prediction_interval` inside the
existing diagnostics object. `/analyze` and the versioned player-window route
expose that object as `personal_prediction_reliability`. Manual previews expose
it as `prediction_reliability`. The point prediction and existing flags retain
their meanings.

At each normal model activation, `PersonalLearner` derives calibration from the
authoritative measured training snapshot. Eligible observations need a saved
pre-answer prediction, its model version and a genuine later fatigue answer.
Only completed training sessions qualify. The maximum observed absolute error
across eligible reports supplies one score per independent session. Sessions
whose last eligible answer/completion is not before artifact training time are
excluded. Missing forecasts are never reconstructed using the new fitted model.

The default range targets nominal 90% coverage using the most recent 50 resolved
session scores and requires at least 20 sessions. Its radius is the ordered score
at rank `ceil((n+1)*0.9)`. Bounds are the point prediction plus/minus that radius,
limited to the report scale 0–10. Calibration stores source session/window IDs,
historical model versions and availability time in immutable artifact metadata.
Repeated reports cannot give one session extra calibration weight.

```json
{
  "prediction_interval": {
    "available": true,
    "lower_0_10": 4.2,
    "upper_0_10": 7.8,
    "nominal_coverage": 0.9,
    "coverage_guaranteed": false,
    "calibrated_individual_probability": false
  }
}
```

The numbers above illustrate the schema, not an observed player's interval.
Demo stores, old artifacts without calibration and insufficient genuine history
return explicit unavailable reasons. Reliability flags suppress the range.
Different players' calibration cannot be attached to each other's artifacts.
Calibration with a different target construct is rejected.

These are advisory empirical ranges across historical model versions. Temporal
dependence, model updates and distribution shifts prevent claiming 90% coverage
for the next observation or a 90% probability for an individual player. The
existing `calibrated_confidence` field remains false. Public session-exertion
answers do not calibrate the application's current-fatigue model.

Restart the AI service to load the new code. The next normal training activation
can populate calibration if genuine saved forecasts exist; installing this code
does not rewrite old artifacts, train a serving model or fabricate measurements.

## Replay retained forecasts

```bash
.venv/bin/python scripts/replay_prediction_intervals.py
.venv/bin/python -m pytest -q tests/test_uncertainty.py
```

The runner reads existing saved pre-answer forecasts for the original blend and
retained personal-baseline residual candidate. It constructs rolling empirical
ranges from earlier resolved errors and independently checks their order
statistics, endpoints and historical availability. It never fits or selects a
predictor. Results are written to `reports/retained-intervals/`.

The older `reports/uncertainty-risk/REPORT.md` remains evidence of why quantile
point models and learned quantile bands were rejected. Its source snapshots and
read-only audit script are historical material, not supported training methods.

Recorded replay outcomes concern previously explored SoccerMon whole-session
exertion histories from five players. They do not establish current-fatigue
accuracy or guaranteed future coverage. Calendar dates cannot independently
verify precise historical sensor/report arrival times. The original report
contains the methodological sources and detailed interval comparisons.
