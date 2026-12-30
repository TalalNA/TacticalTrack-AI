# Backend integration handoff

The AI runs as a separate HTTP service. The backend owns hardware ingestion,
accounts and team permissions, and forwards results to the product frontend.

```mermaid
flowchart LR
    Hardware[Wearable hardware] --> Backend[Team backend]
    Frontend[Product frontend] <--> Backend
    Backend <--> AI[AI API :8002]
    Console[Test page :8001] --> TestData[Test data and models]
    AI --> LiveData[Integration data and models]
```

## Run both services

From the project directory, run these in separate terminals:

```bash
# Backend-facing service
.venv/bin/tacticaltrack serve --mode integration
```

```bash
# Independent testing page
.venv/bin/tacticaltrack serve --mode console
```

Backend base URL: `http://127.0.0.1:8002`. Test page:
`http://127.0.0.1:8001/`. Integration API documentation:
`http://127.0.0.1:8002/docs`. `/openapi.json` supplies the machine-readable
contract for generating clients. The console's `/docs` describes its separate
testing/compatibility routes.

Both commands accept `--host` and `--port`. On different computers, the backend
uses the AI computer's reachable hostname instead of `127.0.0.1`. Keep AI on the
backend's private network: account authentication and authorization belong to
the backend. This API does not implement user login. Backend-to-AI calls do not
need browser CORS configuration.

Port 8002 avoids the existing service already using port 8000 on this machine.

Run **one worker and one integration process per data directory**. Multiple
players work concurrently in that process, with one active session per player.
Live history and retry caches are in memory; records and models persist.
Multiple workers would require a shared live-state design first.

## Separate storage

| Purpose | Default writable locations |
| --- | --- |
| Backend integration | `data/integration/training.sqlite3`, `data/integration/players/`, `data/integration/models/` |
| Console imported sensor tests | `data/ai-training.sqlite3`, `data/player-settings.json`, `models/personalized/` |
| Console fictional examples | `data/demonstration/ai-demo.sqlite3`, `models/demonstration/` |
| Disposable feature checks | Temporary directories, cleaned after use |

`TACTICALTRACK_INTEGRATION_DATA_DIR` changes the integration writable root.
The console retains its existing `TACTICALTRACK_DATABASE_URL`,
`TACTICALTRACK_SETTINGS`, `TACTICALTRACK_PERSONAL_MODELS_ROOT` and demo equivalents.
Never point console overrides at integration storage. Integration checks its
root against console paths configured in its environment and rejects overlap.
Use the same environment settings in both terminals if overriding those paths.

The optional public artifact at `models/public-session-rpe-v2.joblib` (or
`TACTICALTRACK_PUBLIC_MODEL`) is read-only during serving and can be shared.
Personal models, labels, settings and sessions stay separate. Training in the
console does not activate models for the backend. Existing files were preserved;
old demonstration labels were not imported into integration data.

## Backend request sequence

Replace `{p}` with a stable backend player ID and `{s}` with a unique session ID.
Use nonempty IDs up to 64 characters; letters, digits, `_` and `-` are convenient.
Different players may use the same session ID.

| Method and path | Purpose/body |
| --- | --- |
| `PUT /v1/players/{p}/settings` | Profile, role, pitch, coach instructions and policy using `Settings` |
| `GET /v1/players/{p}/settings` | Saved settings, or `null` when unconfigured |
| `POST /v1/players/{p}/sessions` | `{"session_id":"practice-001","mode":"training"}`; `inference` for games |
| `POST /v1/players/{p}/sessions/{s}/windows` | `{"samples":[...],"feedback":{...}}`; returns numbers and advice |
| `POST /v1/players/{p}/sessions/{s}/reports` | `{"sample_end_timestamp_s":30,"fatigue_0_10":4}`; genuine player answer for a saved training window |
| `POST /v1/players/{p}/sessions/{s}/exertion` | No body; public estimate **before finish**, requires at least 600 seconds and a public model |
| `POST /v1/players/{p}/sessions/{s}/finish` | No body; complete stored windows and queue training for training sessions |
| `POST /v1/players/{p}/sessions/{s}/restart` | `{"new_session_id":"practice-002"}`; abandon active training and start fresh |
| `GET /v1/players/{p}/learning` | Counts, active personal model and latest training job |
| `GET /v1/players/{p}/history` | Stored sessions, windows and reports |
| `POST /v1/players/{p}/retrain` | No body; explicitly queue evaluation |
| `GET /v1/training-jobs/{job_id}` | Training progress/result; finish does not wait for fitting |
| `GET /health/live` | Process is serving |
| `GET /health/ready` | Database is reachable; collection does not require a trained model |

Configure before starting. Identical settings are a no-op; changed settings are
rejected during an active session to protect its history. Finish before changing
the assignment/profile. The settings player ID must match the URL.

### Player and coach settings

Schema example: substitute the actual profile and coach's chosen targets. These
targets are examples, not universal football requirements.

```json
{
  "player": {"player_id":"7","height_cm":180,"weight_kg":75},
  "assignment": {
    "role":"Right winger",
    "pitch_length_m":105,"pitch_width_m":68,
    "x_min_m":40,"x_max_m":80,"y_min_m":0,"y_max_m":15,
    "attack_direction":"increasing_x",
    "instructions":[{
      "instruction_id":"stay-wide",
      "instruction":"Stay in the assigned wide lane when we have possession.",
      "objective":"maintain_width",
      "phase":"in_possession",
      "target_occupancy_percent":70,
      "minimum_observation_seconds":30
    }]
  }
}
```

See [coach instruction details](tactical-advice.md) for objectives, run targets,
phases and uncertainty. OpenAPI `Settings` gives the exact fields and enums.

### Sensor measurements and units

Send a rolling **30-second** window, typically 31 samples at 1 Hz. Requests
accept 2–1,000 samples; coaching still needs enough observation time.

| Field | Meaning |
| --- | --- |
| `timestamp_s` | Seconds since session start, strictly increasing within the window |
| `speed_kmh` | Ground speed in km/h, not m/s |
| `total_distance_km` | Cumulative distance since session start in km; never reset mid-session |
| `linear_acceleration_mps2` | Signed movement acceleration in m/s², gravity removed |
| `x_m`, `y_m` | Pitch coordinates in metres within configured bounds, not latitude/longitude |
| `gps_accuracy_m` | Optional positive estimated horizontal error in metres; do not invent precision |

Example of **one sample**, not a sufficient complete request:

```json
{"timestamp_s":30,"speed_kmh":7.2,"total_distance_km":0.060,
 "linear_acceleration_mps2":0,"x_m":60,"y_m":34,"gps_accuracy_m":2}
```

The backend/hardware owner converts GPS to calibrated pitch coordinates. Send
windows in order per player with an advancing latest timestamp. Overlap is
allowed when samples are identical. Deliver from session start without dropping
preceding windows: personal models use cumulative history. The service retains
up to 50,000 distinct samples per active session.

`feedback` accepts possession phase, lane observations, recovery and condition
flags. Phase comes from the coach/backend, not a single-player heatmap. Windows
are treated as genuine measurements; synthetic source flags and unknown fields
are rejected. The service cannot independently verify device provenance.

### Reading results

- `player_id`, `session_id`, `timestamp_s`, `stored_window_id` identify the result.
- `hardware_features` contains movement and cumulative-history numbers.
- `estimated_personal_fatigue_0_10`, `fatigue`, model version/error/input fields
  explain prediction availability. Missing compatible models produce `null`,
  **never zero fatigue**. Collection and position evaluation still work. Check
  evaluation metadata before treating an experimental estimate as validated.
- `positioning`, `tactical_advice`, `suggestions` provide coaching evidence.
  `tactical_advice.heatmap_seconds`, goal evaluations and recommendations can be
  rendered by the frontend without running AI there.
- `replayed` identifies a cached latest-window retry response.

`personal_prediction_reliability.prediction_interval` optionally provides
`lower_0_10`, `upper_0_10` and a nominal coverage target. It is an advisory range
from earlier genuine saved forecasts, not a calibrated probability or guaranteed
coverage. At least 20 independent measured sessions are required; existing
artifacts without calibration and predictions with reliability flags return an
explicit unavailable reason. See [interval calibration](uncertainty-risk.md).

Answers are training targets, never predictor inputs. Inference sessions reject
labels and never train. Updates need multiple completed sessions and varied
genuine answers, and must pass held-out evaluation. Public session exertion is
separate from current fatigue. See [algorithm notes](personalized-fatigue.md).

### Retries and restarts

- Repeating an active session start with the same ID/mode preserves its state.
  A different active session returns `409`.
- An identical retry of the latest successful window returns its cached result
  without another record. Older or altered windows return `409`. Send in order
  per player and retry only the latest pending window.
- Repeated finish returns `already_completed` without queuing another job.
  Fetch `/learning` for the latest job if the first response was lost.
- Repeated labels return `409`; answers cannot silently overwrite earlier ones.
  Reports can arrive after a training session finishes and trigger evaluation.
- After process restart, stored data/models/settings persist; live history and
  retry caches do not. Start a new unique session ID. Incomplete stored sessions
  cannot resume with missing history. Their saved windows can still be finalized
  with `/finish`, without resetting a different active session. Only finalize
  data the backend considers complete.
- Training restart excludes abandoned records from learning while retaining the
  audit history. Inference sessions must be finished instead.

Errors use JSON `{"detail": ...}`: `422` invalid schema/values, `428` missing
configuration, `409` ordering/session/label conflicts, `404` unknown jobs,
`503` storage unavailable or an explicitly requested missing public model.
Timeouts are ambiguous: follow retry rules and inspect history before assuming
a write failed.

## Python backend adapter

`tacticaltrack.client.AIClient` uses the standard library. It returns decoded
JSON and raises `AIServiceError` with HTTP status/detail. Network errors and
timeouts propagate to the caller.

```python
from tacticaltrack.client import AIClient

ai = AIClient("http://127.0.0.1:8002", timeout=10)
# Actual player/coach settings and sensor data come from your backend.
ai.configure(player_id, settings)
ai.start(player_id, session_id, mode="training")
result = ai.analyze(player_id, session_id, samples, feedback=feedback)
# Only when the player answers for this window:
ai.report(player_id, session_id, result["timestamp_s"], player_answer)
job_id = ai.finish(player_id, session_id)["training_job_id"]
```

Other languages use the same HTTP routes or generate a client from OpenAPI.
The older `examples/dotnet` demonstrates the deprecated SI `/predict` route on
the **console** service. It is not the new API's client. The
[older v2 contract notes](archive/ai-contract-v2.md) are preserved.

## Team connection check

1. Hardware owner supplies agreed units, device/player mapping and calibrated
   pitch coordinates to the backend.
2. Backend owner configures the AI service URL in their application, calls this
   contract and exposes results/coach settings/player reports to the frontend.
3. Frontend owner displays results and sends coach/player inputs to the backend.
   Your independent console stays available alongside that frontend.
4. Verify a real training session end-to-end, then inference without answers,
   while separately using the console.

Automated checks cover concurrent players, actual HTTP client calls, coach
advice, reports, training queues, persistence, validation and console isolation.
Other teammates' applications and physical hardware are not in this workspace;
connecting and verifying those remains a team step.
