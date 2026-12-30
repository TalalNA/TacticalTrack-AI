# Personal Random Forest with continuous feedback

**Historical default:** the current default is the [50/50 RF–SVR policy](continuous-personal-blend.md).
This page preserves the RF-only policy and its original evidence; select
`personal_rf_continuous` explicitly to retain that architecture.

Recovery feature contract 1 now adds effort/rest history to eligible personal
inputs. See [player-specific recovery](player-recovery.md) for the live history,
recording and calibration requirements. These additions are not validated by
the whole-session exertion benchmark below.

18 November 2026. The default `PersonalLearner` policy is now
`personal_rf_continuous`, for measured data and the isolated manual testing lab.
It uses a separate Random Forest for each player: 250 trees, maximum depth 6,
minimum 3 rows per leaf, fixed seed 42. Distance, observed sprint duration and
available workload history remain model inputs; their importance is learned
from that player's real answers, without manually assigned feature weights.

## Why this default

On the real, cleaned SoccerMon replay, evaluating the same final half of five
players' accepted histories, personal RF with expanding feedback achieved MAE
0.7433 versus 0.7567 when frozen after the first half: 1.8% lower error, with
improvement for four of five players. Source:
`reports/continuous-calibration-2026-11-18.json`. This experiment measured
whole-session RPE, not live current fatigue. It motivates this update policy;
it does not establish the local current-fatigue model's accuracy or guarantee
an improvement for every athlete. Public labels and artifacts are not installed
as a player's local fatigue model.

## Collection and updating

1. Collect the player's measured windows and real answers during calibration.
   Initial activation still requires the existing data minimums (20 labeled
   windows, four completed sessions, three distinct answers), a chronological
   evaluation, and the baseline/incumbent comparison. These are software gates,
   not evidence that four sessions suffice for reliable athlete predictions.
2. Save each prediction and its model version with the measured window before
   attaching that window's actual answer. The answer never enters inference.
3. After calibration, finishing a labeled training session queues an update.
   Genuine answers arriving later for a completed session also queue updates,
   including additional answers from a session already used for training.
4. Score only saved pre-answer forecasts on the newly labeled windows. Record
   their absolute errors and session-weighted MAE/RMSE, bias and within-one
   fraction before fitting. If a forecast is missing, its error is unavailable.
5. Refit the fixed personal RF on all completed, genuinely labeled windows for
   this player. Each session has equal total weight. This is expanding-history
   refitting, without tree reweighting, forgetting or Random Forest `partial_fit`.
   Save an immutable model version and use it on the next prediction.

Unlike the older evaluated-selection policy, a difficult feedback session does
not veto subsequent adaptation once calibration has passed. That deliberate
policy change matches the continuous replay's use of every genuine subsequent
answer; it can also make predictions worse for an individual player. Recorded
feedback metrics describe the saved earlier forecasts, not the updated model's
future performance. Initial calibration metrics are preserved separately.
Numerical/fit/save failures retain the active model, and unchanged snapshots do
not create new versions. Previous versions remain archived in the AI store.

An unfinished session is excluded from refitting. Unlabeled game sessions do
not teach the model. The current API keeps inference sessions answer-free;
ongoing adaptation requires labeled training sessions. No other player's data,
public exertion answers or predictions become this player's training targets.
If multiple sessions are uploaded together, one update learns the available
batch; it does not pretend intermediate models served predictions in the past.

## Compatibility and experiments

The active player-7 demo was explicitly rebuilt on 18 November with learning
version 5 and 36 available inputs, adding device cumulative distance and sprint
duration from the saved raw windows. The old version is archived and the demo
database was backed up. See
[the upgrade record](../reports/demo-model-upgrade-2026-11-18.json).

An explicit **demo-only** upgrade can be repeated with:

```bash
.venv/bin/python scripts/upgrade_demo_model.py --player-id 7
```

This refits existing answers and supplies no fresh accuracy score. It never
creates labels, invents missing recovery history, or bypasses the measured
learner's independent-session promotion gates. An unchanged snapshot does not
create another model version. `training_workload_coverage` records whether
distance accumulated before the current window varied in the training examples.
The legacy demo did not vary it; it also lacks continuous recovery records.
Including total distance as an input does not establish accuracy for kilometres
well beyond the observed training range, or teach recovery without matching
answers. New labeled continuous recordings are still needed for those effects.

No API, frontend or hardware changes are required. Existing model artifacts
remain readable. An existing model from the older policy stays active until a
new personal RF passes the initial chronological baseline/incumbent evaluation;
then continuous feedback updates apply. Restart the AI service to load the new
code. No measured database was edited or retrained as part of this code change.

For comparisons, the previous nested-selection/promotion workflow is still
available explicitly:

```python
PersonalLearner(store, models_root, learning_policy="evaluated_selection")
```

The isolated comprehensive feature checks use that comparison workflow to
exercise all algorithms. The manual lab uses the new continuous RF default.
Neither testing workflow contributes fictional answers to measured data.

Metadata records `learning_policy`, the exact `training_window_ids`,
`feedback_rows_added`, missing-forecast counts, and saved forecast errors.
The policy is part of the dataset fingerprint. Existing model-selection,
feature-contract and provenance fields remain available.
