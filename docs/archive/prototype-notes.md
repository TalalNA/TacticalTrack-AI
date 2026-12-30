# Historical prototype notes

Retained for explanation and earlier integration context. The old coach-page walkthrough below is historical; use the current root README and testing-console guide for today's controls. File paths in code blocks are relative to the project root.

# TacticalTrack — One Player AI

**Updated testing website:** open http://127.0.0.1:8001/ for separate training and prediction sections, editable demonstration inputs, accumulated-session learning and model history. Start with **Load 4 example sessions**. See [testing console walkthrough](../../docs/testing-console.md). Manual examples use a separate demo database; measured records are kept separate.

> **Current AI learning workflow:** training sessions and player-reported fatigue now persist in the AI database. Completing a labeled training session queues per-player retraining; later game inference does not require a fatigue answer. See [database and personal learning](../../docs/personal-learning.md). The older CSV commands below remain manual/legacy workflows. No new website or mobile features were added for this change.

A local manager console and AI service for the first wearable prototype. Configure **one player**, enter height in **cm** and weight in **kg**, set the manager's assigned pitch zone, and review movement, a heatmap and coaching suggestions. Speed uses **km/h**, distance uses **km**, and pitch coordinates use **m**.

## Start

From VS Code's terminal:

```bash
cd TacticalTrack-AI
source .venv/bin/activate
TACTICALTRACK_MODEL=models/demo-v2.joblib uvicorn tacticaltrack.api:app --host 127.0.0.1 --port 8001
```

Open **http://127.0.0.1:8001/** for the manager screen. If that port is already in use, stop your previous server with Ctrl+C in its terminal, then run this command. The old process must be restarted to load code changes. API documentation is at `/docs`.

1. Replace the example height/weight with the player's actual measurements.
2. Enter the role, pitch dimensions, attack direction and target zone (or drag on the pitch).
3. Save the profile and assignment. Saving resets the current session.
4. Click **Run synthetic example** to see demonstration results. This resets to a synthetic session.
5. For real data, start a new session and send correctly timestamped, processed sensor measurements. The wearable is not automatically connected by this project.
6. Enter current player feedback. **Check player feedback now** works without telemetry or a model.

The console's fatigue model is trained on **synthetic data**. It cannot establish accurate physiological fatigue, infer why a player cannot progress, or calculate injury probability. Benching advice requires direct manager observations and review; synthetic model fatigue alone cannot trigger it. Actual unresponsiveness is treated as an emergency, separate from fatigue.

## Equations and sources

Read [methodology, equations and sources](../../src/tacticaltrack/static/methodology.md), also available at `/methodology` from the console. It explains the Random Forest, profile inputs, BMI, feature calculations, heatmap occupancy, exact coaching rules and their limits. BMI is descriptive context, not a fatigue or fitness score. Height/weight are model inputs; their influence must be learned from suitable real data rather than an invented multiplier.

## Install / reproduce elsewhere

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.lock.txt
python -m pip install -e '.[dev]'
tacticaltrack demo --directory data/demo-v2 --model models/demo-v2.joblib
```

Version 2 adds height/weight features; version 1 models cannot be used. The original demo artifacts are preserved. Commands refuse to overwrite existing models; use a new path to train another version. Static console assets are included in the Python package.

## Train from one player's real sessions

Export processed telemetry using this CSV schema:

```text
player_id,session_id,label,height_cm,weight_kg,timestamp_s,speed_mps,total_distance_m,linear_acceleration_mps2
```

Optional `data_kind` must match the declared training provenance. Labels are `Normal`, `Moderate`, `High`, obtained independently of speed/distance using an agreed, documented protocol. Do not label fatigue from elapsed time or copy one end-session report over every window. Height/weight must be constant within each recorded session.

```bash
tacticaltrack prepare data/recordings.csv data/features-v2.csv
tacticaltrack train data/features-v2.csv --data-kind real --output models/fatigue.joblib
TACTICALTRACK_MODEL=models/fatigue.joblib uvicorn tacticaltrack.api:app --host 127.0.0.1 --port 8001
```

Single-player training requires multiple independent sessions, and holds out complete sessions. Both splits must include all classes. Collect more than the minimum two sessions for a meaningful evaluation. Reports include accuracy, macro F1, confusion matrix and split groups. With multi-player training data, the trainer instead holds out complete players, preparing for future team support. Live tracking currently enforces one configured player.

The nine internal movement features use SI units to preserve numerical definitions. The public `/analyze` interface converts km/h/km to those units and returns manager metrics in km/h/km. Height/weight are appended consistently during training and inference. For one player with unchanging height/weight, their effects cannot be learned separately; no real fatigue accuracy is claimed.

## Backend contract

- `PUT /settings`: save one player's profile, target zone and configurable policy locally.
- `GET /settings`: read the saved configuration.
- `POST /session/start`: explicitly start/reset an in-memory session.
- `POST /analyze`: km/h and km measurements, pitch positions, data source and feedback; returns fatigue, metrics, heatmap and suggestions.
- `POST /feedback`: feedback-based review without a model or telemetry.
- `GET /demo`: artificial example request, explicitly `source: synthetic`.
- `GET /health`: model readiness and training provenance.
- `POST /predict`: deprecated original SI integration endpoint; now requires the configured player's profile and a v2 model. Does not accumulate tracking history or issue coaching suggestions.

`/analyze` requires the configured player ID and active session ID. Units are explicit in field names. Each sample supplies `timestamp_s`, `speed_kmh`, `total_distance_km`, `linear_acceleration_mps2`, `x_m`, `y_m`, and optionally `gps_accuracy_m`. Omit unknown accuracy; unknown positions cannot support reliable zone judgments. Positions must be calibrated pitch coordinates, not latitude/longitude. Valid windows span at least 10 seconds, are chronological, have no gaps above 2 seconds, and maintain cumulative session distance.

Overlapping windows add only unseen points. Duplicate/stale requests and changed overlapping measurements are rejected with 409. Start a new session when changing player, assignment or synthetic/sensor source. Saving settings resets history. History is held only in memory for one local process; use a single worker. Settings persist in `data/player-settings.json` (or `TACTICALTRACK_SETTINGS`). This local prototype has no new coach authentication layer; keep it on loopback and integrate authentication through the ASP.NET backend later.

The ASP.NET server still owns MQTT, GPS filtering, pitch calibration, SQL Server and SignalR. React Native and team-wide tactics remain future integration work. The old C# example demonstrates only `/predict` with SI input; save settings first and use a v2 model. It requires .NET 8, which is not installed here.

## Verify

```bash
pytest -q
```

Tests cover movement features, profile inputs, held-out sessions, model compatibility, units, one-player isolation, replay protection, uncertainty-aware heatmaps, and coaching safety/conditional suggestions.

## AI training update: public data and measured player reports

The manager screen is an **optional local test interface**, separate from the AI module. The new training work is documented in [AI training, sensor features and public-data provenance](../../docs/ai-training.md).

- `hardware.py` computes speed, separate acceleration/braking features, starts/stops, speed-derived jerk, position geometry, and available calibrated IMU/profile metrics.
- `public-train` imports a bounded, verified SoccerMon subset and trains **whole-session exertion**, paired with real player reports. This is not instantaneous fatigue.
- `/reports` saves current player fatigue as a separate supervised target attached to the actual measured window. `train-reports` trains a personal fatigue regressor.
- `/session/report` records complete-session RPE for replacing the public session model with your own sensor data later.
- `/analyze` returns the expanded hardware vector, personal model inputs and experimental predictions. The public session model is called through `/session/exertion`, not silently substituted for live fatigue.

Install download extras using `pip install -e '.[dev,public]'`. The public model and the personal model have different targets; do not mix their labels or copy session ratings across all live windows. Model reports include held-out performance, a simple baseline, feature importance and provenance.
