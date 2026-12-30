# Basic AI test console

Open `http://127.0.0.1:8001/` after starting the AI service. The new page has a training section, a prediction section and a shared sensor window. The duplicate coach page has been removed; `/coach` redirects to the current console.

Run `.venv/bin/tacticaltrack serve --mode console` to keep this page independent
of the team's frontend. The backend-facing service runs separately with
`--mode integration` on port 8002 and writes under `data/integration/`. The
console retains its existing stores and models, including imported measured
recordings. Its settings, labels and training do not change integration data.
Both services use the same analysis/learning code. See the
[team handoff](ai-contract.md) for API requests and storage overrides.

## Start with all-feature checks

Click **Run all isolated checks**. The results list each feature as passed,
failed or unavailable. Expand **Algorithm comparisons and public baseline** for
inner-session candidate scores, the selected architecture and the original
public test replay. Those fixture errors are hypothetical, not player accuracy.
The public replay checks reproducibility of the saved original test, not a new
independent evaluation.

The checks use a disposable demonstration database with full algorithm comparison
enabled. It is separate from both the measured store and the persistent
manual demo. Model versions created there are removed after the check.

## Inspect the new AI and coaching features

1. Select one of the position, run, GPS, phase-history or full-session scenarios.
2. Click **Load test scenario**, then **Run inspection**. The page jumps to the
   heatmap, goal assessments, coach advice and numerical evidence.
3. Change the coach's role, objective, assigned bounds, attack direction, targets
   or phase. Multiple goals and recorded phase segments can be supplied as JSON.
4. Choose unavailable fatigue, an active model from the selected workspace, or
   a clearly labeled manual hypothetical value. Feedback controls exercise
   recovery, blocked-lane and assessment-priority rules.
5. Inspect numerical history and the full JSON, or download the last result.

All inspection is read-only and labeled as a simulation. It never applies the
form's assignment to the live settings or writes samples/answers to a player
store. Imported test files can contain up to 50,000 samples. For a history-aware
model, supply a recording from session start and explicitly confirm that fact.
An isolated short window cannot stand in for the player's accumulated history.

The full-session scenario supplies 600 seconds to exercise the separate public
exertion estimate. That is a whole-session model, not instantaneous fatigue.
Missing public models are reported as unavailable. To inspect the current window
from the manual controls instead of a scenario, select **Current window**.

## Offline testing without a live recording

From the project folder, run:

```bash
.venv/bin/python scripts/test_personal_blend_offline.py
```

It replays the cached real football dataset chronologically with the production
blend. For each known player, fit earlier sessions, predict the next complete
session, reveal its saved genuine answer and retrain. It requires no wearable,
live API service or hypothetical answers. Read `reports/offline-blend-test/REPORT.md`
and the accompanying per-session predictions and metrics. Repeating a historical
replay checks reproducibility; it creates no new independent validation. SoccerMon
answers measure whole-session exertion, so they do not validate live current fatigue.
Previously recorded measurements with matching genuine current-fatigue answers
can also be evaluated offline when such data become available.

The manual examples below exercise software behavior only. Their artificial
answers cannot establish real-player accuracy.

## Manual 50/50 model demonstration

1. Leave **Manual demonstration** selected. The workspace label identifies fictional, editable examples.
2. Click **Load 4 example sessions** near the top of the page. This saves six hypothetical movement/answer pairs per session, finishes each session, and runs the actual cumulative learner. Each batch has a random seed; across four sessions each movement is paired with 0, 2, 5 and 10 km of prior distance. Distance therefore varies independently of movement. The hypothetical answers include a declared teaching assumption of 0.2 fatigue points per prior kilometre; this is not a real physiological rule or recovery model. Watch the session count, answer count and model status.
3. Click **Low movement**, then **Pin for comparison**.
4. Click **High movement**. The same learned demo model reads the changed speed, acceleration, braking and position features. The prediction and comparison update.
5. Edit individual inputs or the sample JSON to explore their effect. A learned model can return the same estimate for small changes; an independent effect is not guaranteed for every control. Missing positional quality can also make an estimate unavailable.
6. Click **Add one more example session** to demonstrate accumulated training data, the unseen-session comparison and a new model version when the update passes. Data are retained across requests and service restarts.

The example answers are hand-authored hypothetical labels. Their purpose is to demonstrate the software learning loop, not athlete fatigue accuracy. They do not come from SoccerMon and are never silently written as measured player data. The existing public-data model still has its separate whole-session-exertion target.

## Manually train the model

- Start a session in **Training session**.
- Adjust the sensor window. Enter the fatigue answer for that window, then click **Save window + answer**.
- Change the inputs and answer to save another distinct window. The answer is saved as the target and is not passed to the predictor.
- Save several windows per session and click **Finish session & update personal model**.
- Repeat across sessions. The learner requires at least four completed sessions, twenty answers, varied labels and enough examples in each evaluation split. These are software minimums, not accuracy guarantees.

The four-session helper uses exactly these database and learner operations. It does not bypass the evaluation gate, set a hard-coded prediction, or force activation. A rejected candidate leaves the previous version active.

## Predict without asking the player

The **Game prediction** section uses the same current sensor window. Its prediction request contains no fatigue answer. Changing the training-answer control alone cannot change that prediction.

Use **Pin for comparison** before changing an input to show the before/after score. If a training update changes the model version, the comparison explicitly says that the model also changed.

The optional **Record a game window** controls save measurements and model estimates under an inference session. Reported fatigue stays empty, and those predictions do not become new training labels. Finish a game session before beginning a training session in the same console.

## Data and model isolation

- Measured records: `data/ai-training.sqlite3`, models under `models/personalized/`.
- Manual demonstration records: `data/demonstration/ai-demo.sqlite3`, models under `models/demonstration/`.
- Database origin is bound in `ai_context`. The same database cannot be opened interchangeably as demonstration and measured storage.
- Each model carries its data origin and player identity; a demonstration model cannot be activated as a measured-player model.
- The browser/API tests use separate temporary databases and do not preload invented examples into the real project database.

“Stacking” on this test page means **accumulating labeled sessions for the same player and retraining on that accumulated data**. It does not mean a different stacked-ensemble machine-learning algorithm. Newly calibrated personal models default to the 50/50 Random Forest–Linear SVR blend. Older saved models remain on their existing policy until the new model passes its fresh-session comparison. Use a fresh demonstration player ID to try new calibration without touching an older player’s saved model.

## Using real sensor recordings

Select **Imported sensor recordings**. Import a JSON sample array, or an object with `player_id` and `samples`. Samples use `timestamp_s`, `speed_kmh`, `total_distance_km`, `linear_acceleration_mps2`, `x_m`, `y_m`, and `gps_accuracy_m`. Use genuine synchronized processed measurements in the required units, not raw GPS latitude/longitude or MPU counts.

Imported values are read-only in this workspace. To change them manually for teaching, click **Make an editable demo copy**. The copy moves to the demonstration workspace. A file already marked synthetic/demonstration is rejected as a measured import by the screen.

During actual training, confirm the fatigue answer came from the player for that window. Finish the session to queue personal retraining. No wearable connection is fabricated by this screen: real-time hardware ingestion still comes from the backend or imported recordings.

## History and limits

The history shows session mode/status, saved windows, answers, active/archived/rejected model versions, training-row counts, session counts and candidate evaluation error. It also shows the last twenty saved feature/answer/prediction records. An active saved session can be finished from its history row after a page reload.

Evaluation error is recorded before the approved model is refitted on all labeled sessions. A new independent session is required to assess that refit. Demo evaluation error is not a real-player accuracy result.

Profile controls are model inputs when available, but the example height and weight remain constant during seeding. Their independent effect is therefore not learned from those examples. Absolute starting position can change while translation-invariant movement geometry stays the same. Prior cumulative distance is retained in sample records; this personal feature definition uses the current-window integrated distance.

## Verification

```bash
source .venv/bin/activate
pytest -q
pip install -e '.[browser]'
python scripts/test_learning_console.py
```

The browser test uses installed Chrome/Chromium, a temporary AI service and temporary measured/demo databases. It covers seeding, cumulative updates, manual labeling, completing a session after reload, low/high comparisons, game requests without an answer, profile separation when switching workspaces, and mobile overflow. It saves screenshots under `/tmp/tacticaltrack-learning-lab*.png`.

## Live updates, equation and restart

The estimate shows three decimal places. The default blend shows both bounded component scores and their equal-weight sum. For an existing RF-only model, **Equation used for this prediction** shows the actual sum of tree estimates divided by 250. Shared models show the base prediction and personal correction; other regressors show their native prediction without inventing a forest trace. Expand it for the 250 numerical outputs and the first tree's learned decisions. The live-update line tells you whether features, selected leaves or the model version changed. See `/prediction-equation` for the full explanation.

Valid edits to the manual sample JSON apply automatically. The explicit Apply button remains available. If an edit is invalid, the page marks the last valid prediction rather than claiming it used the invalid input.

**Restart training session** starts a new session and clears its answer/window count. It retains previous completed learning and the active model. The unfinished old session remains in history as `abandoned` and cannot enter training. A completed session cannot be erased by this operation. In the measured workspace, import a fresh window after restarting.
