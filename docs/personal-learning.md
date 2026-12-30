# AI database and repeated personal learning

**Current default:** each player learns a separate 50/50 Random Forest–Linear
SVR blend. Initial activation requires the chronological baseline/incumbent
comparison. After calibration, saved pre-answer forecasts are scored before
refitting both components on accumulated completed-session answers. See the
[current blend recipe](continuous-personal-blend.md) for parameters, migration
gates and evaluation limits. The dated updates below describe earlier policies.

**18 November update:** the default at that time was a private Random Forest that refits
on accumulated completed-session feedback after initial calibration. Saved
pre-answer forecasts are scored first; subsequent updates do not require a new
session-level promotion win. The older selection/promotion workflow described
below remains available as `learning_policy="evaluated_selection"`.
See [continuous personal RF](continuous-personal-rf.md) for that policy's behavior,
late answers, calibration gates and the limits of the public-data evidence.

**16 November update:** the measured-data learner now compares Random Forest
and optional CatBoost, public-model transfer features, and shared models with
regularized player corrections. Selection uses an inner later session; promotion
uses separate outer sessions. See [the current algorithm and evaluation
contract](personalized-fatigue.md). The workflow below still describes the
storage/API; its original Random-Forest-only training description is superseded.

This change is confined to the AI service, its persistence, training and tests. It adds no website or mobile-app features. The existing local test screen is optional.

## Intended learning loop

1. During a **training** session, receive measured movement windows and save their numerical features and processed sample values in the AI database.
2. When the player supplies a fatigue answer, attach that answer to the exact saved window as its supervised target.
3. On session completion, automatically queue an evaluation/training job using that player's accumulated completed, labeled training sessions.
4. Evaluate using whole previously unseen sessions. If the candidate passes the comparison, refit a versioned deployable model on all available labeled sessions and activate it for this player.
5. During an **inference/game** session, use the active personal model and current sensor values. No fatigue answer is required. Store the prediction separately from any actual reported value.

The system never labels a training example with its own predicted fatigue. Unlabeled windows remain unlabeled. Public SoccerMon session-exertion labels remain separate from personal instantaneous-fatigue labels.

## Storage

Default local database: `data/ai-training.sqlite3`, created when the AI service starts. This uses SQLite through SQLAlchemy, so it runs without a separately installed database server.

| AI-owned table | Contents |
| --- | --- |
| `ai_sessions` | Anonymous player ID, session ID, training/inference mode, profile snapshot, status and creation/completion times |
| `ai_windows` | Processed sample values, all extracted sensor features, measurement timestamp, feature version, optional model prediction/version, optional player report and report time |
| `ai_models` | Player-specific model versions, active/archived/rejected status, artifact location, dataset fingerprint and evaluation metadata |
| `ai_training_jobs` | Durable queued/running/waiting/activated/rejected/failed jobs and their results |

The database is the authoritative training store when enabled. The older CSV-only mode remains available to library callers that create the service without a database URL; it is not the default running application. Model binaries are immutable versioned files under `models/personalized/<player-hash>/`; their registration and activation are transactional in the database.

SQL Server can be selected through `TACTICALTRACK_DATABASE_URL` using a SQLAlchemy `mssql+pyodbc` URL. Install the `sqlserver` extra and the Microsoft ODBC driver first, and configure the server connection in the environment. The same four AI-owned tables are then created in that database. No SQL Server connection or credentials were supplied here: SQLite persistence and SQL Server DDL compilation are tested; a live SQL Server connection is not claimed.

Example configuration shape (use actual settings outside version control):

```text
TACTICALTRACK_DATABASE_URL=mssql+pyodbc:///?odbc_connect=<URL-encoded ODBC connection string>
```

The existing ASP.NET backend can call the AI API; no changes to its UI, firmware, mobile app or database schema outside these AI tables are included.

## API sequence for collecting a training session

Configure the player once using `PUT /settings`:

```json
{"player":{"player_id":"7","height_cm":180,"weight_kg":75}}
```

Start a uniquely named training session with `POST /session/start`:

```json
{"session_id":"training-001","mode":"training"}
```

Send processed measured windows to `POST /analyze` using `source: "sensor"`. Existing input units remain speed in km/h, cumulative distance in km, acceleration in m/s², pitch coordinates/accuracy in meters and timestamps in seconds. The same 30-second feature definition is shared with training. The response includes `stored_window_id`, available personal estimate, model version, and `fatigue_answer_required_for_prediction: false`.

No model is required to begin collecting data: features can be stored before enough labels exist to train a personal model. Synthetic windows are not saved to this training database.

Attach the player's answer using `POST /reports`:

```json
{
  "player_id":"7",
  "session_id":"training-001",
  "sample_end_timestamp_s":180,
  "fatigue_0_10":6,
  "reported_by":"player"
}
```

The timestamp identifies an existing measured window. It is a report about how the player felt at that measurement time. Do not retroactively apply an end-session answer to every earlier window. Duplicate labels and attempts to label an inference session are rejected. Database-backed reports can be attached to saved training windows after a service restart; their original measurements are not lost.

Complete the training session using `POST /session/finish`:

```json
{"session_id":"training-001","completed":true}
```

This queues personal training automatically and returns `training_job_id`. If you also use the separate whole-session exertion/report endpoints, call them before finishing/resetting the in-memory session.

Check progress:

```text
GET /ai/training-jobs/<training_job_id>
GET /ai/players/7/learning
```

The learner waits until there are at least 20 labeled windows across four completed sessions, at least three distinct fatigue reports, three earlier training sessions, and five examples on each side of the session split. These are software minimums, not evidence of adequate statistical accuracy. Collect more varied, consistently labeled sessions and check prospective errors.

Additional labels attached after completion also queue an update. If all sessions are already included in the active model, the learner waits for a new session to provide an unseen-session comparison rather than pretending old training examples are independent tests. A manual retry is available at `POST /ai/players/7/retrain`; ordinary session completion does not require it.

## Activation and repeated updates

The target is the player's **reported current fatigue, 0–10**. The inputs are measured movement/profile features; neither the current answer nor previous model guesses are substituted as targets.

The first outer evaluation holds out complete latest sessions. Inner later-session
validation selects the architecture using earlier data only. Later outer
evaluations use the latest sessions absent from the active model's training IDs
that started after that model was trained. Older rejected sessions may become
training data once a newer independent test session is available. The candidate
must beat a session-weighted mean-report baseline and must not perform worse
than the active model on the same unseen sessions, when an incumbent exists.

Once approved, the deployable model is refitted on **all** completed labeled sessions in that snapshot, including the newly evaluated sessions. Metadata explicitly records that the displayed evaluation belongs to the pre-refit candidate. The deployed refit still needs evaluation on the next genuinely new session; its future accuracy is not established by reusing its training data. This is a cumulative supervised retraining loop, not Random Forest `partial_fit` or automatic improvement guaranteed after every sample.

A failed/rejected update leaves the active version intact. Accepted versions are loaded automatically on the next inference request; no service restart is needed for a new database-registered model. Dataset fingerprints avoid retraining an unchanged snapshot. Jobs interrupted by a single-worker service restart are queued again.

Every model is bound to an explicit player ID. Session data and model selection are separated by that ID; a model for player 7 cannot silently be used for player 8.

## Game/inference session: no fatigue answer

Start a game session:

```json
{"session_id":"game-001","mode":"inference"}
```

Send the same measured `/analyze` requests, without any player fatigue answer or feedback field. The active personal model returns `estimated_personal_fatigue_0_10` and `personal_model_version`. Predictions and measured values are stored for audit; their report fields stay NULL and they do not enter supervised training.

Finish with `/session/finish`. An inference session does not queue training. Further personalization comes from actual labels collected during later training sessions. Without occasional real reference labels, the service cannot determine its true prediction error or guarantee that more data made it more accurate.

If no model has passed evaluation, or required measurements are missing, a personal estimate remains unavailable instead of inventing a result. The optional synthetic demo classifier is not used to estimate real-player fatigue.

## Verify

```bash
source .venv/bin/activate
pytest -q tests/test_personal_learning.py
```

These tests use temporary fixture databases only. They verify durable measurements and labels, prediction/label separation, repeat-session learning, unseen-session checks, all-session refitting, player isolation, model rejection, job recovery and game inference without an answer. No fabricated personal examples are installed in the real project database.

Run one AI service process. The local in-memory telemetry/session coordinator and job recovery assume a single process; do not use multiple Uvicorn workers for this prototype.
