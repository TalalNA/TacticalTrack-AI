# Personal 50/50 Random Forest and Linear SVR

The default `PersonalLearner` policy is `personal_rf_svr_50_50_continuous`
(learning version 6). It trains a separate equal-weight ensemble for each player
using that player's genuinely answered, completed sessions. It does not choose
an algorithm using the current answer or train on its own predictions.

## Exact recipe

- Random Forest: 250 trees, maximum depth 2, minimum 8 observations per leaf,
  seed 42, one CPU thread.
- Linear SVR: C=0.3, epsilon=0.05, squared epsilon-insensitive loss, automatic
  dual solver choice, tolerance 1e-5, at most 50,000 iterations, seed 42.
- Both components receive the same measured inputs, genuine answers and
  session weights. Each independent session has total training weight one.
- A weighted scaler learns means and standard deviations from training rows
  only. Both components use that standardized representation. Mandatory inputs
  remain required; unavailable optional modalities are excluded by the existing
  feature contract, not invented or replaced by sensor zeros.
- Check each component's prediction for its expected shape and finite values,
  then bound each to 0–10 **before** calculating the average:

```text
prediction = 0.5 × clip(RF prediction, 0, 10)
           + 0.5 × clip(Linear SVR prediction, 0, 10)
```

A component failure fails the whole candidate or forecast. It never silently
turns the ensemble into a single-model predictor. Fit/save failures retain the
working registered artifact. The component weights are fixed; this is not the
experimental contextual selector.

## Calibration, updates and migration

Initial activation keeps the existing data minimums, genuinely later-session
holdout, historical mean comparison and incumbent comparison. An existing RF
continues serving until a blend can pass that gate on a new eligible session.
Changing the policy or code version cannot turn an already consumed holdout
into fresh evidence. Software minimums do not establish reliable accuracy.

Once the blend has calibrated, save its prediction and model version before the
player answers. A completed labeled training session, or genuine answers arriving
later for a completed session, queues a full refit of **both** components on that
player's accumulated completed history. Score saved pre-answer forecasts first.
Missing earlier forecasts remain unavailable; they are not reconstructed using
newly fitted models. Unfinished sessions and unlabelled inference sessions do
not teach the learner. This is expanding-history batch refitting, not partial_fit.

The saved metadata records `ensemble`, the component parameters and weights,
`learning_policy`, exact training window/session IDs, and forecast errors. The
calculator shows the actual bounded component predictions and their 50/50 sum.
Tree impurity scores are not presented as full-ensemble feature importances.
Existing RF artifacts remain readable and usable. The old fixed RF policy is
still available explicitly:

```python
PersonalLearner(store, models_root, learning_policy="personal_rf_continuous")
```

`evaluated_selection` remains an explicit experimental policy; the blend also
participates there under the usual inner/outer, donor and public-transfer rules.
Explicit schema upgrades remain limited to an isolated demonstration store.
No existing measured or demonstration artifacts are automatically rewritten by
installing this code. Restart the AI service to load it unless autoreload is on.

## Evidence and limits

Predictions now include advisory reliability diagnostics. `/analyze` returns
`personal_prediction_reliability`; manual previews return
`prediction_reliability`. These expose inputs outside each saved training
minimum/maximum, unavailable ranges, raw and bounded component outputs,
component clipping and final prediction clipping. Legacy estimators retain
their scores and explicitly mark component diagnostics unavailable.

The component-disagreement flag means the bounded RF and SVR outputs differ
by more than two points: their one-point neighborhoods cannot overlap. This
is an engineering threshold, not a calibrated confidence level or clinical
threshold. Absence of flags does not establish accuracy. Marginal training
ranges cannot detect every unfamiliar combination of inputs. These diagnostics
do not change model predictions, calibration gates or update policies.

Run the history experiment with:

```bash
.venv/bin/python scripts/benchmark_blend_learning_curve.py
```

It keeps the same later test sessions for all starting budgets (5, 10, 20,
40, 60, 80 and all earlier sessions), retaining the most recent N earlier
sessions, then expanding on genuine later answers. It reports full-period and
first-five-prediction errors, per-player results and saved history IDs in
`reports/blend-learning-curve/`. Low-budget runs stress the estimator; they do
not bypass the application's initial activation minimums. All-history forecasts
are checked against the saved production replay when it is available.

The recipe follows the retrospective live-update study in
[adaptive mixtures](../reports/adaptive-rf-svr-mixture/REPORT.md): MAE 0.6562 on
136 later SoccerMon sessions from five players. That target is whole-session
exertion, not the application's player-reported current fatigue. The local
learner still needs genuine matching labels and its existing calibration gates.
These research scores are not copied into a player's model metadata and are
not a promise of current-fatigue accuracy. No public exertion answers, synthetic
labels, other players' answers or model guesses become personal fatigue targets.
