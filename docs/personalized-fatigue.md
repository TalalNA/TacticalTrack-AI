# Shared and personalized fatigue learning

**Current default:** personal 50/50 Random Forest–Linear SVR with continuous
feedback after initial calibration. See [the active policy](continuous-personal-blend.md).
The earlier [RF-only policy](continuous-personal-rf.md) remains available explicitly.
The candidate-selection and repeated promotion rules below describe the retained
`evaluated_selection` experiment policy, not the new default after calibration.

Implemented 16 November 2026. Scope: numerical features, AI training, inference,
AI database queries, evaluation, and tests. No frontend or coaching changes.

## Target and public baseline

The target is **reported current fatigue on 0–10**, with consistent instructions
and anchors. Players must answer before seeing the prediction. Historical
generic 0–10 reports are not retroactively claimed to be a validated ROF survey.
For new collection use the published Rating-of-Fatigue scale and consistent
instructions: https://doi.org/10.1007/s40279-017-0711-5.

The existing SoccerMon artifact remains a frozen whole-session **exertion**
model, not an instantaneous-fatigue model. Its original metrics and source data
are preserved. Source: https://doi.org/10.1038/s41597-024-03386-x.

The learner compares candidates with and without the frozen public model's
response as an extra numerical feature. Only the local player's current-fatigue
reports teach the final output. Session exertion labels never enter the fatigue
target column. This is an experimental transfer feature: applying a session
model to window features has a temporal/domain mismatch. It is retained only
if its architecture wins inner-session selection and passes the separate outer
evaluation. This does not validate public-only live fatigue prediction. The
artifact is hashed and embedded in any model that actually uses it.

If its required sensor columns are unavailable, the public-transfer candidate
is unavailable; no missing GPS, IMU, or physiology is invented. A public artifact
trained after the inner evaluation cutoff cannot participate in that historical
evaluation. Without enough local labels, the service collects observations and
leaves current-fatigue prediction unavailable.

## Models compared

- Random Forest: 250 trees, depth 6, minimum 3 samples per leaf.
- 50/50 RF–Linear SVR: depth-2/leaf-8 forest and scaled Linear SVR, fixed
  component weights; see the exact recipe in the active policy above.
- Ridge: a weighted scaling/regression pipeline, alpha 4. Both the scaler and
  regression use equal total weight per session and are refitted independently
  inside each validation fold. This simple candidate can challenge the trees;
  regularization is a fixed experimental setting, not a proven optimum.
- CatBoost, when the `personal` extra is installed: 250 iterations, depth 4,
  learning rate 0.04, L2 regularization 5; fixed seed and one CPU thread.
- XGBoost, when the `boosting` or `boosting-cpu` extra is installed: 250 trees,
  depth 3, learning rate 0.04, minimum child weight 0.25, L2 regularization 5,
  CPU histogram trees, fixed seed and one thread. It competes under the same
  validation rules; it is not automatically selected.
- For each algorithm: local-only and public-transfer candidates.
- When eligible donor data exist: shared models plus a player-specific residual,
  also tested with and without public transfer.

In the shared candidate the base learns other players' true current-fatigue
reports. The personal correction learns this player's differences from that
base. It is Ridge regression on standardized mean speed, acceleration, braking,
and available workload-history features, including observed sprint duration,
device cumulative distance and current-window sprint duration. The offset is penalized too. Each
session has total weight one; alpha=4 constrains correction while independent
session evidence is scarce. Another player's calibrated model is never silently
used as this player's model.

```text
fatigue(player, x) = clip(shared_current_fatigue_model(x)
                          + regularized_player_residual(x), 0, 10)
```

For local-only candidates, the final regressor learns the player's reports
directly. There is no guaranteed winning algorithm; select from earlier-session
validation. The shared correction does not fit on the base's in-sample target-
player predictions: that player is excluded from shared-base training.

## Causal activity history

The main `/analyze` AI endpoint now stores and predicts with these optional
history inputs, computed from previously accepted telemetry plus the current
request's new samples:

- Observed duration, elapsed duration, and observed coverage fraction.
- Integrated distance, time above the project's 5.5 m/s speed bin, speed variation.
- Mean speed and stationary fraction over available intervals in the last 300 s.

Intervals longer than 2 s are gaps. They contribute neither assumed rest nor
estimated distance. All history uses past/current measurements, never future
measurements, fatigue answers, or previous predicted scores. No heart-rate or
raw-vector IMU signals are invented. The public/version-2 hardware feature
contract remains intact; history has a separate version in personal metadata.

Old recorded rows without history are still usable. Optional features are
selected from training availability only. A model requiring history cannot be
evaluated with an isolated preview window that lacks that history; replay the
accepted session through `/analyze` for equivalent inputs. The legacy CSV schema
is preserved and does not store the new history fields; use the default AI
database workflow for history-aware learning.

Explicit device-distance and current-window sprint-duration inputs augment the
existing distance and cumulative sprint-history measurements. See
[workload features](workload-features.md) for units, gap handling, the prototype
speed threshold and compatibility with existing models.

## Evaluation and promotion

Software minimums remain 20 labels and four sessions for the target player,
three distinct reported fatigue levels, and at least five rows on either side
of the outer split. They are not a sufficient sample-size claim. Shared
candidates additionally need 20 donor rows across three player/session keys
available before **inner** validation. More varied sessions are needed for a
credible estimate of generalization.

1. Reserve the latest session(s) for outer evaluation. An incumbent comparison
   uses sessions absent from its training list that started after it was trained.
2. Within earlier training sessions, use up to three recent eligible sessions
   as separate forward-validation folds. Each fold trains only on its preceding
   sessions with labels available at that time. At the initial four target
   sessions, only one inner fold is possible. Every eligible candidate must
   succeed on the same folds; its errors are combined with equal session weight.
3. Features, scalers, residual corrections, and candidate choice never use outer
   labels. Donor sessions must have finished and their labels must have arrived
   before the relevant inner/outer session started. Player/session keys are
   paired, so different players may use the same session ID.
4. Evaluate the selected architecture once on the outer sessions. Require lower
   MAE than the target player's historical mean and no worse MAE than the
   incumbent, evaluated on exactly the same sessions.
5. Only an approved model refits on all currently available completed sessions.
   Its next independent evaluation is on a genuinely new session. Rejected older
   sessions may become training data when a newer test session arrives.

Reported metrics give every session equal weight: MAE, RMSE, fraction within
one point, signed bias, and the fraction of high reports (>6, an engineering bin)
underestimated by over one point. Held-out predictions, inner candidate scores,
source hashes, donor keys, cutoff times, and separate evaluation/refit provenance
are recorded in versioned model metadata. No calibrated confidence interval or
clinical threshold is claimed.

Learning protocol version 4 adds explicit personal workload inputs; version 3
introduced the Ridge challenger and multiple forward folds. The original
single-fold summary keys describe the latest inner fold;
`inner_all_validation_session_ids`, `inner_folds`, `inner_fold_count`, and each
candidate's `fold_scores` expose the full comparison. Missing earlier labels
are reported in `unavailable_inner_folds`; candidate failures never justify
cherry-picking only successful folds. Background training can perform up to
three inner fits per eligible architecture, so its extra work is bounded.

Ridge explanations reconstruct the unclipped base prediction from the weighted
training-center intercept and signed feature contributions. Player correction
and clipping remain explicit separate operations. These are exact linear
contributions, not SHAP values or causal effects. Tree impurity importances are
not fabricated for a linear model. See [the skills-informed review](ai-skills-review.md).

An unchanged rejected snapshot is not repeatedly retuned on the same holdout.
Rejected outer sessions also remain consumed when donor/public data change;
a later target session is required to evaluate again. Public artifact
availability uses a known timezone-aware timestamp compared as a UTC instant.
Failures preserve the active model. Existing model files remain loadable. The
demonstration database retains its original Random Forest workflow and is never
pooled with measured data.

## Running it

```bash
cd TacticalTrack-AI
.venv/bin/python -m pip install -e '.[dev,public,personal]'
.venv/bin/python -m pytest -q
```

The existing database/API collection flow is unchanged: start a training
session, send real sensor windows to `/analyze`, attach actual answers with
`/reports`, and finish using `/session/finish`. Completion queues selection,
evaluation and any approved refit. Game/inference sessions require no answer
and do not create training targets. Restart the AI process after a code update.

Tests use only temporary fixture databases. The measured project database had
zero windows and zero player fatigue reports when inspected on 16 November
2026; no personal model or real-player accuracy was fabricated or installed.

Research supporting the design, rather than proving this project's accuracy:

- Personalized running RPE estimation: https://doi.org/10.1007/s00421-023-05322-0
  (within-run personalization; not prospective football validation).
- Tree-based tabular learning benchmark: https://arxiv.org/abs/2207.08815.

See [AI audit notes](ai-audit.md) for the numerical boundaries, corrected
evaluation edge cases, algorithm settings and remaining validation limits.
