# AI training: public data first, your measured data next

**16 November algorithm update:** see [shared and personalized fatigue
learning](personalized-fatigue.md) for the current database learner: numerical
activity history, nested Random Forest/CatBoost comparison, optional frozen
public-transfer features, and shared models with player-specific residuals.
The CSV-only and public whole-session pipelines below retain their original
feature contracts.

**Update:** the default running service now stores personal training data in a database and retrains at session completion. See `docs/personal-learning.md` for the current workflow. CSV collection/retraining below describes the older manual mode, retained for offline use.

The browser screen is an optional local test console. It is not the project's React Native app. The reusable AI components are Python feature extraction, supervised training, saved model artifacts, inference endpoints, and the separate coaching rules. No further website features are required for training.

## What is trained on internet data

The public-data pipeline uses **SoccerMon**, a real football tracking dataset published under CC BY 4.0:

- Dataset and license: https://zenodo.org/records/10033832
- Publisher's dataset description: https://datasets.simula.no/soccermon/
- Citation: Midoglu et al. (2024), *Scientific Data* 11:553, https://doi.org/10.1038/s41597-024-03386-x

The imported subset contains complete GPS session recordings and matching player-reported post-session exertion (RPE). The importer joins the anonymized player ID in each filename and the date, excludes days with multiple reports, and rejects sessions when GPS duration differs from the single reported duration by more than 30%. The match remains a research assumption because the released reports lack precise session-start timestamps. It is not verified ground truth for instantaneous fatigue.

Only selected archive members are downloaded, within a stated budget; the entire ~99 GB archive is not downloaded. ZIP CRC32 checks and recorded SHA256 hashes validate each selected file. The small subjective ZIP is checked against Zenodo's MD5. The manifest distinguishes member-level verification from a full archive checksum (the latter is not claimed).

The public model predicts **whole-session exertion on a 0–10 scale**. It does not pretend post-session RPE or a daily wellness answer is a valid label for every 30-second live window. SoccerMon is from elite women's football; transfer to a different player population or cheaper sensor requires your own evaluation.

Reproduce training:

```bash
source .venv/bin/activate
pip install -e '.[dev,public]'
tacticaltrack public-train --directory data/public/soccermon \
  --output models/public-session-rpe-v2.joblib --max-sessions 64 --max-download-mb 600
```

The command refuses to overwrite an existing model. Use a new output name for another run. Downloads are cached. The manifest, excluded matches, extracted features and selected source sessions are under `data/public/soccermon/`.

The evaluation holds out complete players, compares mean absolute error (MAE) with a training-mean baseline, and writes held-out predictions, feature importance, permutation importance and model provenance. A trained artifact is not proof of good accuracy. If it fails to beat the mean baseline, it remains an experimental artifact rather than a demonstrated useful predictor. Do not retune repeatedly against the same held-out test scores.

## Which sensor metrics actually enter the equation

`hardware.py` computes a common numerical feature vector. The new report models actually consume selected columns from this vector; those columns and their values appear in model metadata and inference responses.

| Sensor measurements | Numerical features |
| --- | --- |
| Timestamp and ground speed | Duration, integrated distance, mean/max/95th-percentile speed, speed variability |
| Speed changes over time | Positive acceleration, deceleration magnitude, peak acceleration/braking, time above each threshold, distinct acceleration/braking events, starts/stops, speed variation, speed-derived jerk |
| Position over time | Path distance, net displacement, path efficiency, spatial spread and substantial direction changes, when positional quality permits |
| Gravity-removed signed IMU motion acceleration | Mean absolute acceleration, RMS acceleration, positive peak and braking peak, when available |
| Measured player profile | Height and weight, when actually supplied by the training dataset |

Public SoccerMon speed is in m/s according to its published Table 3. Repeated higher-rate records are reduced to 1 Hz median GPS values. Public signed braking/acceleration is derived from speed; raw accelerometer `g` counts and vendor-specific impulse are not silently substituted for your calibrated IMU acceleration. Missing IMU features or anthropometrics are excluded from that model rather than fabricated. Your own reports can train a model including those extra measured inputs.

The public subset and local report models use the same implemented feature formulas, but at their respective label horizons (a whole session versus a 30-second window). The browser's older three-class demo model remains explicitly synthetic and has its own smaller feature list; it has not magically learned the new inputs or public labels.

Core calculations (v = m/s, dt = seconds):

```text
acceleration_i = (speed_i − speed_(i−1)) / dt_i
positive_acceleration_i = max(acceleration_i, 0)
braking_magnitude_i = max(−acceleration_i, 0)
distance = sum(0.5 × (speed_i + speed_(i−1)) × dt_i)
high_acceleration_ratio = sum(dt where acceleration >= 2.5) / observed_time
high_deceleration_ratio = sum(dt where acceleration <= −2.5) / observed_time
mean_positive_acceleration = sum(positive_acceleration × dt) / observed_time
mean_deceleration = sum(braking_magnitude × dt) / observed_time
jerk_i = (acceleration_i − acceleration_(i−1)) / dt_i
position_path = sum(norm(position_i − position_(i−1))) over reliable intervals
net_displacement = norm(last_position − first_position)
path_efficiency = net_displacement / position_path (0 when stationary)
```

High acceleration/braking thresholds are project defaults, not validated fatigue thresholds. An event is an entry into the threshold region, not one event per packet. Speed bands are stationary <0.5 m/s, walking 0.5–2, jogging 2–4, running 4–5.5, sprinting >=5.5; these are engineering bins, not personalized physiological zones. GPS-derived jerk and turns can be noisy and must be validated. Bad coverage is rejected rather than interpreted as rest. Position geometry is not a tactical explanation.

The regression equation is a **learned function**, not an invented physiological sum:

```text
estimated_report = f(speed_features, acceleration_features, braking_features,
                     available_position_features, available_IMU_features,
                     available_profile_features)
Random Forest f(x) = average of the 250 trees' learned leaf report means
```

Source for the model's behavior: https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestRegressor.html
Source for permutation importance: https://scikit-learn.org/stable/modules/permutation_importance.html

Importances show model reliance on these data, not biological causality. Correlated features can share or hide importance. A feature supplied as an input is not guaranteed to have a meaningful relationship in a particular dataset; we do not force made-up coefficients to make every metric affect the result.

## Your player's reported fatigue is the supervised target

For the personal live-window model, record the player's **current fatigue from 0 to 10**, with the agreed anchors 0 = no fatigue and 10 = maximum fatigue. This is separate from a current exertion report and from a post-session RPE. Agree on timing and instructions before collecting data. Do not silently convert SoccerMon's daily 1–5 fatigue scale into these labels.

For each observation:

```text
X = measured speed + acceleration + braking + position/IMU/profile features
Y = the player's fatigue report for that measurement window
training fits f so f(X) approximates Y on unseen sessions
```

The current answer is never copied into X to predict itself. That would be target leakage, not sensor-based prediction. Current feedback can still drive transparent coach-review rules independently of the learned model.

After `POST /analyze` accepts a **real sensor** window, attach its report:

```http
POST /reports
Content-Type: application/json

{
  "player_id": "7",
  "session_id": "training-001",
  "sample_end_timestamp_s": 180,
  "fatigue_0_10": 6,
  "reported_by": "player"
}
```

Use the exact latest sample timestamp. Stale reports, duplicates and synthetic measurements are rejected. The stored row contains all numerical features for the matching window and the separate target. In the older database-disabled library mode, reports append to the configured CSV path. The default application now saves these records in the AI database instead.

Collect varied independently labeled sessions and levels, with sufficient intervals between questions to avoid burdening the player. Training requires at least 20 examples across four chronological sessions for a single player, including at least five examples in each evaluation split. Those are software minimums, not evidence of statistical adequacy. The final sessions in CSV encounter order are held out completely. Keep session IDs unique and the CSV in collection order.

```bash
tacticaltrack train-reports data/collected/fatigue-reports.csv \
  --task window_fatigue --output models/personal-fatigue.joblib
```

Restart the service to load the new model. `TACTICALTRACK_PERSONAL_MODEL` selects another path. `/analyze` returns the personal estimate, used feature names and any missing-input error. A personal model only supplies the primary experimental fatigue class if its held-out MAE improves on its training-mean baseline; otherwise the estimate remains separately labeled experimental. Numeric estimates map to Normal <=3, Moderate >3–6, High >6 as explicit project display thresholds, not clinical categories. No injury probability is produced.

## Replace the public session model with your own measured session data

Keep the tracker running throughout an actual session. Tracking retains up to 50,000 processed points in memory for full-session features (separate from the five-minute heatmap). Restarting or resetting clears this history. At the completed session, request `POST /session/exertion` with `{"session_id":"training-001","completed":true}`. It returns the public model's experimental session exertion estimate, not current fatigue. At least ten minutes are required, but that alone does not ensure similarity to the training population or session lengths.

Record the player's real whole-session exertion separately:

```http
POST /session/report
Content-Type: application/json

{"session_id":"training-001","completed":true,"session_rpe_0_10":7,"reported_by":"player"}
```

This creates `data/collected/session-reports.csv`. Then retrain from your own measurements:

```bash
tacticaltrack train-reports data/collected/session-reports.csv \
  --task session_exertion --output models/local-session-rpe.joblib
```

Set `TACTICALTRACK_PUBLIC_MODEL=models/local-session-rpe.joblib` and restart. This is retraining a replacement model; it is not claiming that Random Forest weights can simply be fine-tuned, and it does not mix two different targets. The same process can replace all public examples once enough local data are collected.

## Scope

The manager screen is optional. AI work does not require building a new production website. Existing MQTT ingestion, GPS filtering, calibration, backend/database integration, and the planned mobile application remain separate tasks. Real sensor acquisition is still not automatically connected to this local prototype.

## Measurement limits

The expanded feature extractor defines 34 inputs including optional modalities. It only returns IMU metrics when a calibrated signed, gravity-removed motion acceleration is supplied, and only returns position geometry when usable synchronized positions cover at least 80% of the interval. Local position-feature extraction uses a fixed 5 m uncertainty limit so the feature definition stays consistent; the manager's separate configurable zone-adherence limit affects coaching rules, not the trained feature formula. Public geometry uses the published coordinates and a basic satellite-count screen; accuracy differences still need local validation.

Raw 3-axis accelerometer/gyro vectors could support additional orientation, rotation and impact features after calibration and timestamp alignment. They are not part of the current processed payload, so this implementation does not invent vector PlayerLoad, heart rate, lactate, oxygen consumption, calories or a medical fatigue formula. GPS-derived acceleration and braking are explicitly distinguished from the processed IMU measurement.

## Recorded starter result (9 November 2026)

The corrected artifact is `models/public-session-rpe-v2.joblib`. Its report is `models/public-session-rpe-v2.metrics.json` and per-example test predictions are in `models/public-session-rpe-v2.heldout.csv`.

- 59 source sessions examined; 36 retained after pairing and quality checks.
- 29 training sessions from 14 players; 7 held-out sessions from 5 other players.
- 28 actual model inputs: 23 speed/movement features plus 5 position-geometry features.
- Held-out MAE: **0.747 / 10**, versus **1.670 / 10** for the training-mean baseline.
- No anthropometrics or compatible calibrated scalar IMU measurement were supplied for this public subset, so those features were not fabricated or used in this artifact.

Position cleaning rejects zero fixes and implausible interval jumps and excludes unsupported points from geometry; the local projection origin uses the first valid fix. The earlier speed-only artifact remains archived at `models/public-session-rpe.joblib`; its preliminary MAE was 0.693 / 10. The newer artifact intentionally includes cleaned spatial features, not because it improved that score. Both results are exploratory small-sample estimates, not established generalization, calibrated fatigue, or injury-risk accuracy. The spatial quality correction was made after inspecting physical plausibility, so these numbers must be confirmed on a new independent dataset.
