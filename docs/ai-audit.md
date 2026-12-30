# AI audit — 16 November 2026

Scope: sensor-derived numerical features, fatigue regressors, personalization,
training/evaluation boundaries, report-model inference, AI-owned learning data,
and numerical coach rules. The product frontend, backend integration adapter,
and hardware firmware were outside this audit. No browser checks were run.

## Corrections

- **Invalid predictions:** one shared numerical boundary now rejects NaN,
  infinity, wrong output shapes, negative magnitude inputs and impossible ratio
  vectors. It runs during selection, promotion, inference and public replay.
  Clipping infinity to 10 previously hid an invalid prediction as a valid score.
  Finite regression estimates are still bounded to 0–10 after validation.
- **Offline feature selection:** optional sensors are selected from training
  rows only. A missing sensor in the held-out data cannot silently remove that
  feature from training. That evaluation is explicitly unavailable instead.
- **Holdout reuse:** a rejected model still consumes its outer test sessions.
  Updating donor data/public models cannot make those same sessions fresh tests.
  A later target session is required for another independent evaluation.
- **Public-model availability:** transfer requires a known, timezone-aware
  training timestamp. Availability is compared as an actual UTC instant, so a
  different written timezone cannot sneak a future model into historical tests.
- **Training-label integrity:** sensor features cannot contain fatigue targets,
  player IDs or evaluation timestamps. Snapshot identity, labels and as-of times
  always come from authoritative database columns, including for older records.
- **Stored/offline numbers:** invalid stored predictions/timestamps and duplicate
  whole-session reports are rejected. Public replay preserves leading zeros in
  player/session IDs and verifies it is replaying a player-held-out contract.
- **Motion inputs:** empty, misaligned and incorrectly ordered arrays are
  rejected. Rolling-window trimming cannot conceal bad earlier timestamps.
- **Coach targets:** joint occupancy feasibility is checked for three or more
  goals sharing a phase. Three separate lanes each requiring 40% are impossible,
  although every pair totals less than 100%. A linear feasibility calculation
  now rejects that configuration. Separate phases keep separate denominators.

## Algorithms and personalization

XGBoost is an optional additional candidate, using a CPU histogram regressor:
250 trees, depth 3, learning rate 0.04, minimum child weight 0.25, L2 penalty 5,
fixed seed 42, one thread. Existing Random Forest and optional CatBoost remain
candidates. These are conservative fixed experimental settings, not a claim of
optimal hyperparameters or superiority on the players.

Every eligible architecture is selected using an earlier inner session. The
chosen architecture is evaluated on separate later outer sessions and must
beat the session-balanced mean baseline, with no worse MAE than the incumbent
when one exists. Shared candidates exclude the target player from the base and
learn a regularized player residual from that player's reports. Public session
exertion remains an optional feature, never a live-fatigue answer.

The correction test now checks Ridge's mathematical shrinkage identity. Its
mean offset is the weighted residual mean multiplied by
`sum(session_weights) / (sum(session_weights) + alpha)`, with alpha 4. The old
assertion that the correction always exceeded one point was algorithm-dependent
and incorrect at the boundary; it was not a requirement of personalization.

The learning protocol version is now 2. Existing hardware feature definitions
and saved model files were preserved. Historical data and public metrics were
not rewritten, and no measured model was fabricated or trained from fixtures.

Install optional XGBoost using either:

```bash
.venv/bin/python -m pip install -e '.[boosting-cpu]'
# On a platform needing the full distribution:
.venv/bin/python -m pip install -e '.[boosting]'
```

The audited environment uses `xgboost-cpu==3.4.1`; the dependency snapshot records
it. The CPU-only distribution follows the project's official
[installation guidance](https://xgboost.readthedocs.io/en/stable/install.html).
Restart running AI processes to load changed Python modules. The fictional
manual demonstration remains RF-only; measured learning compares installed
algorithms. Existing active models remain until a new model passes evaluation.

## Numerical conventions retained

- Convert speed from km/h to m/s by dividing by 3.6; distance from km to metres
  by multiplying by 1,000. Pitch coordinates are already metres.
- Integrate speed-derived distance with the trapezoidal rule over supported
  intervals. Gaps longer than two seconds contribute neither distance nor rest.
- Speed means, variance and intensity fractions use elapsed-time weights with
  each interval's ending speed. Percentile speed is a sample percentile.
- Positive acceleration/deceleration means include zero contribution during
  the opposite direction; they are not conditional means over positive events.
- Speed bins partition supported time. Acceleration events count crossings,
  not packets. Position/run advice respects uncertainty and coverage gates.
- The high-fatigue bins and coach thresholds are engineering settings, not
  validated physiological or medical cutoffs. GPS-derived movement acceleration
  and supplied gravity-removed IMU acceleration remain distinct features.

## Verification and limits

Final verification: **163 AI tests passed**, including the seeded 250-case
numerical check; **20/20** disposable algorithm/coaching checks passed with
Random Forest, CatBoost and XGBoost available. The changed AI files passed Ruff
lint and formatting checks. One existing external Starlette/httpx deprecation
warning remains in the API-based AI test harness.

```bash
.venv/bin/python -m pytest -q tests --ignore=tests/test_integration.py
.venv/bin/python scripts/test_public_model.py
```

`tests/test_ai_audit.py` adds numerical, invalid-input, leakage and coach-target
regressions, including 250 seeded randomized motion cases. Existing AI suites
cover shared/personal learning, game-label exclusion, model persistence,
coaching phases, uncertainty and condition priority. The disposable algorithm
harness exercises all installed candidates with temporary stores. Its JSON
report is `/tmp/tacticaltrack-ai-audit-checks.json` on this machine.

The saved public model replay remains MAE **0.7470351680**, versus mean baseline
**1.6699507389**, on seven original held-out examples. This is reproducibility
of the previous **session-exertion** evaluation, not new independent evidence
for instantaneous fatigue.

Zero defects cannot be guaranteed. No measured player windows or fatigue
reports were available in either application store during this audit. Reliable
field accuracy, uncertainty calibration, suitable collection frequency, and
the best algorithm/hyperparameters still require genuine later-session data.
Four sessions/twenty labels are software minimums, not validation of reliability.
MAE-based model promotion alone does not guarantee lower severe-underestimation
rates; those rates are reported and need review on real player sessions.
