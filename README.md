# TacticalTrack AI

TacticalTrack is the Python AI service for a wearable sports-suit prototype.
It calculates movement features, learns player-specific fatigue estimates and
checks positioning against coach-defined objectives. A local console supports
recorded-data replay and isolated demonstrations.

## Project highlights

This graduation project combines a wearable sports suit with a Python service for football coaching. Players supply fatigue ratings during training. The model learns separately for each player, while coaches can review pitch coverage, runs and recovery.

| Component | Implementation |
|---|---|
| Movement analysis | Rolling speed, acceleration, distance and recovery features |
| Personal learning | Random Forest and Linear SVR with optional adaptive correction |
| Coaching | Time-weighted heatmaps and checks against coach-defined objectives |
| Integration | FastAPI, SQLite, a Python client and a C# example |

### Recorded benchmark

On 136 later SoccerMon sessions from five players, the adaptive policy reduced mean absolute error from 0.656 to 0.631 on a 0–10 scale. These reused recordings measure whole-session exertion. Live fatigue accuracy still needs validation with paired player ratings.

[Read the model comparison](docs/adaptive-results.md) · [Explore the model code](src/tacticaltrack/fatigue_models.py) · [Review the tests](tests/)

### Try the demo

After setup, run `.venv/bin/tacticaltrack serve --mode console` and visit [the local console](http://127.0.0.1:8001/). Select **Manual demonstration**, then **Load 4 example sessions**. The fictional examples run locally without a wearable.

This source release excludes recordings, databases, model binaries and large research outputs. Data-dependent benchmark scripts require separately prepared inputs. The demo and isolated tests generate their own examples.

## Setup

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.lock.txt
.venv/bin/python -m pip install -e '.[dev,public,personal,browser]'
```

Python 3.11 or later is required. The lock file records the tested environment;
`pyproject.toml` lists runtime dependencies and optional extras. Browser tests
also require Chrome or Chromium.

## Run the service

For backend integration:

```bash
.venv/bin/tacticaltrack serve --mode integration
```

The backend uses `http://127.0.0.1:8002/v1/`; API documentation is at
`http://127.0.0.1:8002/docs`. Follow the [integration guide](docs/ai-contract.md)
for request schemas, units, session order and retries.

For the local test console, run this in a separate terminal:

```bash
.venv/bin/tacticaltrack serve --mode console
```

Open `http://127.0.0.1:8001/`. The console supports scenario inspection, imported
recordings and an explicitly fictional learning demonstration. See the
[console walkthrough](docs/testing-console.md) for the controls and input format.
The backend owns sensor acquisition, MQTT and delivery of real measurements;
the console does not connect a wearable automatically.

| Workspace | Data | Models |
|---|---|---|
| Backend integration | `data/integration/` | `data/integration/models/` |
| Console measurements | `data/ai-training.sqlite3` | `models/personalized/` |
| Fictional examples | `data/demonstration/ai-demo.sqlite3` | `models/demonstration/` |

Integration and console stores are independent. Use one Uvicorn worker per
service because live session history is held in memory. Restart after Python
changes; refresh the console after changing its static files.

## Models and learning

The default personal learner averages a Random Forest and Linear SVR with
50/50 weights. Each player has a separate model trained from genuine 0–10
fatigue answers. Initial activation requires chronological evaluation; later
completed training sessions provide feedback for refitting. Inference sessions
need no answers. Predictions never become training targets.

Movement and recovery features describe observed effort and rest. Missing
measurements and unavailable predictions remain explicit. Advisory prediction
ranges require enough earlier saved forecasts and genuine answers to calibrate.
Coaching advice follows numerical rules and coach objectives.

The optional SoccerMon baseline predicts **whole-session exertion**. Its recorded
evaluation does not establish current-fatigue accuracy for the suit's players.
The residual model and other offline comparisons are documented in the
[research guide](docs/research.md); they are separate from the serving policy.

## Check the project

```bash
.venv/bin/ruff check src tests scripts
.venv/bin/ruff format --check src tests scripts
.venv/bin/python -m pytest -q
.venv/bin/python -m pytest -q tests/test_recent_residual.py
```

For the browser workflow, run `.venv/bin/python scripts/test_learning_console.py`.
Tests use temporary stores. Fictional scenarios and demonstrations are kept
separate from measured training data.

## Code map

Application modules are in `src/tacticaltrack/`.

- `hardware.py`, `recovery.py`, `numerics.py`: measured features and numerical checks.
- `fatigue_models.py`, `personal_learning.py`, `ai_store.py`: models, training and persistence.
- `regression.py`, `uncertainty.py`: report predictions, diagnostics and empirical ranges.
- `coaching.py`, `tactical_advice.py`: positioning checks and coaching rules.
- `api.py`, `integration.py`, `client.py`: console API and versioned backend contract.
- `static/`: local test console.
- `scripts/`, `reports/`: offline experiments, verification and saved results.

The older classification commands and SI `/predict` endpoint remain supported
for the C# example. Their context is in the [prototype notes](docs/archive/prototype-notes.md).

## Further reading

- [Personal learning and model recipe](docs/continuous-personal-blend.md)
- [Effort and recovery inputs](docs/player-recovery.md)
- [Database and feedback handling](docs/personal-learning.md)
- [Coach objectives](docs/tactical-advice.md)
- [Prediction intervals](docs/uncertainty-risk.md)
- [Research scripts, datasets and results](docs/research.md)
- [Maintenance notes](docs/code-maintenance.md)
