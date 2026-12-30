# Code organization and cleanup notes

## 18 November review

The [latest review and full change list](../reports/ai-code-review-2026-11-18.md)
records session-history fixes, stricter recovery consistency/contract checks,
graceful handling of unavailable personal artifacts, bounded completed-job
bookkeeping, consolidated metadata and repeatable demonstration generation.
The final full suite passed 273 tests plus the isolated browser workflow.
Research data, explanatory notes and supported compatibility code were retained.

## Backend integration and test isolation

`integration.py` adds versioned backend routes while `api.py` retains the local
test console and compatibility routes. Each integration player has an independent
live-state context using the existing handlers, rather than copied AI equations.
One shared measured store and learner own durable training-job recovery and
shutdown; player contexts never recover/close the shared queue independently.
The integration root is separate from console data/models. `client.py` is a
small standard-library HTTP adapter. The old API contract notes are preserved
in `archive/ai-contract-v2.md`; the current handoff is `ai-contract.md`.

The code and test console were cleaned up on 16 November 2026. Explanatory
comments, equations, assumptions, model provenance and research notes are kept.
The earlier root README is preserved in `archive/prototype-notes.md` as historical
context; the current root README is the starting point for running the project.

## Removed or consolidated

- Removed the duplicate `static/coach.html` frontend. The main test console now
  covers coach objectives, heatmaps, feedback and fatigue conditions. `/coach`
  redirects to `/#featureTests` so existing bookmarks continue to work.
- Removed confirmed unused imports and an unused public-download local variable.
- Consolidated coaching output assembly into `tactical_advice.coaching_analysis`.
  Live analysis and read-only inspection now apply the same priority and advice
  merge rules through one helper.
- Consolidated the original public-data evaluation replay into
  `regression.replay_public_evaluation`. Both the test-page checks and the command
  line replay use that function.
- Replaced the old styled test-page presentation with simple controls and tables.
  Python, JavaScript, HTML and CSS are formatted so the comments and steps are
  readable rather than compressed into long lines.

## Avoided unnecessary work

- Real sensor requests skip inference through the synthetic legacy classifier,
  whose result would have been discarded anyway. Real-model compatibility and
  explicit synthetic demonstrations keep their existing behavior.
- Personal training requests donor rows directly instead of loading this
  player's records twice. The small RF-only manual demo skips the population
  query entirely.
- Disposable feature checks compute each fixed movement/feature template once
  and reuse it across fixture sessions.
- Read-only inspection retains phase tags only for the spatial observation
  window, while still applying earlier phase segments to the window correctly.

These are reductions in redundant work, not a claim of globally optimal runtime
or a measured production performance benchmark. Model evaluation, data quality,
player separation and simulation boundaries remain required work.

## Compatibility that is still in use

The SI `/predict` endpoint, `features.py`, `data.py`, `training.py`, and their CLI
commands remain because the C# integration example and independent tests use
them. File-based report training and CSV collection are also documented offline
workflows. Removing them solely because they predate the database learner would
break supported use. They are identified as compatibility paths in the README.

The Python environment, installed editable-package metadata, public dataset
cache, saved model versions and measured/demonstration databases are used assets,
not obsolete source. No training records or model artifacts were deleted.

## Keep the code readable

```bash
.venv/bin/ruff check src tests scripts
.venv/bin/ruff format src tests scripts
npx --yes prettier@3.6.2 --write src/tacticaltrack/static/index.html \
  src/tacticaltrack/static/learning.js src/tacticaltrack/static/ai-tests.js \
  src/tacticaltrack/static/learning.css
```

Ruff checks unused names and import organization. Formatters preserve explanatory
comments; new comments should explain units, assumptions or the reason for a
decision, rather than repeat a line of code. Keep changes inside the AI service,
its local test harness and its documentation; this is not the product frontend.

The dependency snapshot includes the optional CatBoost/browser tools used by the
tests. Test-generated data and screenshots live in temporary directories.
A pre-cleanup source/notes snapshot is available at
`/tmp/tacticaltrack-before-cleanup-20261116.tar.gz` for this machine's session.
