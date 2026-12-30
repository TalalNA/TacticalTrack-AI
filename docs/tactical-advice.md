# Coach instructions and evidence-based player advice

This AI feature evaluates the coach's intended role against the player's
time-weighted heatmap, movement samples, available workload history and current
fatigue estimate. It adds no frontend, mobile app, or firmware changes.

The implementation is **numerical decision support with explicit rules**, not a
trained tactical-success model or a general natural-language coach. The coach's
text is preserved verbatim as data; the selected structured objective determines
what is measured. Role names do not silently impose generic football targets.

## Configure the player and coach's intent

Use the existing AI `PUT /settings` endpoint. Existing settings without
`instructions` remain valid and retain the original zone-review rules.

```json
{
  "player": {"player_id": "7", "height_cm": 180, "weight_kg": 75},
  "assignment": {
    "role": "Right winger",
    "pitch_length_m": 105,
    "pitch_width_m": 68,
    "x_min_m": 40,
    "x_max_m": 80,
    "y_min_m": 0,
    "y_max_m": 15,
    "attack_direction": "increasing_x",
    "instructions": [
      {
        "instruction_id": "attacking-width",
        "instruction": "Stay in our assigned wide lane while we have possession.",
        "objective": "maintain_width",
        "phase": "in_possession",
        "target_occupancy_percent": 70,
        "minimum_observation_seconds": 30
      },
      {
        "instruction_id": "recovery-runs",
        "instruction": "Recover toward our defensive shape when possession is lost.",
        "objective": "recovery_runs",
        "phase": "defensive_transition",
        "minimum_runs_per_minute": 1,
        "minimum_run_progress_m": 8,
        "minimum_run_speed_kmh": 12,
        "minimum_observation_seconds": 30
      }
    ]
  }
}
```

These numbers illustrate configuration, not recommended norms for a winger.
The coach chooses the targets for the drill/player. Pitch coordinates are
meters: x along length and y across width. Which y edge is the player's flank
depends on the coordinate origin and the assignment. Attack direction must be
updated when ends change. Updating settings resets the current observation
window, so older movements are not judged against a new job.

Each instruction has a unique ID and an optional `target_zone` object containing
all four ordered x/y bounds. This overrides the default assignment zone for that
instruction. Zones must fit inside the configured pitch. Pairwise disjoint
position targets that demand more than 100% combined occupancy in the same
phase are rejected. Different phase scopes have different denominators and are
not assumed to be contradictory.

## Supported objectives

| Objective | Measured evidence |
| --- | --- |
| `occupy_zone` | Reliable time inside the assigned x/y rectangle |
| `maintain_width` | Reliable time within the assigned y lane, regardless of x |
| `hold_depth` | Reliable time within the assigned x band, regardless of y |
| `forward_runs` | Separate longitudinal efforts in the attack direction |
| `recovery_runs` | Separate longitudinal efforts opposite the attack direction |

Position targets use the instruction's `target_occupancy_percent`, or the
existing policy target when omitted. Run objectives require an explicit
`minimum_runs_per_minute`; the engine does not invent a role-specific run quota.
Run speed and minimum progress are also configurable. A recovery-run count is
not proof that a defensive position was regained or an opponent was covered.

## Supply the observed phase with telemetry

Continue sending the existing measured samples through `POST /analyze`, adding
the phase to the request's feedback:

```json
{"feedback": {"play_phase": "in_possession", "forward_lane": "unknown"}}
```

This is a fragment to include alongside `player_id`, `session_id`, `source` and
the real `samples` array. Phases are `unknown`, `in_possession`,
`out_of_possession`, `attacking_transition`, and `defensive_transition`.
Instruction phase `any` applies to the whole observed window.

The supplied phase tags only newly accepted samples. Split batches at phase
changes. Overlapping historical samples retain their original phase; changing
the current feedback cannot retroactively relabel them. A phase-specific goal
requires observed intervals whose two endpoints have that phase. It is not
inferred from a heatmap. Unknown phase means a phase-specific judgement waits.

Findings for an earlier phase can remain in the response for review, but advice
for that goal is actionable only when the current reported phase matches. Phase
tags and the last five minutes of spatial observations are in-memory session
state, like the existing heatmap. They reset with the session/service; the AI
does not reconstruct historical tactical phases from fatigue training records.

## What the AI returns

`POST /analyze` now includes `tactical_advice`, and its actionable recommendations
are also appended to the existing `suggestions` array with the same `code`,
`priority`, `instruction`, and `basis` fields. Consumers need no new advice
rendering contract. The existing frontend does not provide editors for these
new inputs; configure them through the AI API/integration.

The response includes:

- Player role, current reported phase, observation duration and reliable coverage.
- A time-weighted 12×8 heatmap and, for each evaluable objective, its own
  phase-specific heatmap.
- Current personal fatigue/model version when available, current reported
  exertion, recent mean speed and observed session workload.
- Per-goal targets, observed values, uncertainty, phase scope and status.
- Coach-facing recommendations linked to the exact instruction and evidence.

Example from a 60-second fixture: a right winger has 0% possible occupancy of
the assigned y=0–15 m lane while the coach's target is 70%. The advice asks the
coach to restore the assigned lateral lane when play permits. Its basis reports
the 60 reliable seconds, 0% upper occupancy bound and 70% coach target. It does
not claim the player disobeyed or infer where the ball or defenders were.

For depth, the advice distinguishes a higher starting position from recovery to
a deeper position using the configured attack direction. Forward/recovery-run
advice requests a player check and coordination with play; it does not order
blind sprints or claim that an untracked passing lane is open.

## Quality and priority rules

Both endpoint positions must be inside the pitch and have reported accuracy
within the policy limit. Gaps over 2 s and implausible jumps are excluded. These
same interval checks also improve the existing positioning heatmap.

For a position objective, a point is definitely inside only if its accuracy
radius fits inside the relevant band(s). Boundary-overlapping time is counted
as possibly inside. Only an upper possible-occupancy bound below the target
triggers a deviation recommendation. These are engineering uncertainty bounds
based on reported GPS accuracy, not calibrated statistical confidence intervals.

Each objective needs its configured minimum reliable observation time (default
30 s) and at least 80% reliable coverage of the eligible period. Poor samples
and gaps count against coverage; they are not silently discarded from the
denominator to make quality look better. Missing data means no tactical verdict.

A longitudinal run is one continuous reliable, correctly directed effort above
the selected ground-speed threshold. Its net x progress, after subtracting the
two endpoint accuracy radii, must meet the selected minimum. Continuous effort
counts once, not once per GPS packet. Stops, direction reversals, missing
intervals and phase changes break the effort. Small jitter cannot satisfy the
progress criterion. A low observed count is a reason for coach review, not proof
of poor tactical execution.

Actual symptom feedback preserves the existing assessment-first behavior.
High exertion or a non-simulated fatigue concern makes workload review take
priority over additional tactical running. Synthetic telemetry produces no new
real-player tactical recommendations. Missing fatigue does not prevent spatial
assessment, but run advice explicitly requires checking the player.

When explicit instructions exist, the old generic return-to-default-zone and
maintain-default-zone messages are suppressed to avoid contradicting the coach's
phase-specific assignments. Existing context-dependent lane and recovery checks
continue to apply. Tactical judgements never become fatigue training targets.

## Verification

```bash
.venv/bin/python -m pytest -q tests/test_tactical_advice.py tests/test_coaching.py
```

Tests cover coach targets, time weighting, GPS uncertainty and gaps, both attack
directions, separate/continuous runs, phase history, unavailable context,
fatigue priority, validation, persistence and the existing AI response.

Football principles informing the conditional wording, not validating this
single-player prototype:

- FIFA, attacking in wide areas:
  https://www.fifatrainingcentre.com/en/practice/elite-sessions/in-possession/gygax-attacking-in-wide-areas.php
- FIFA, defensive transitions:
  https://www.fifatrainingcentre.com/en/practice/elite-sessions/transition-to-defending/defensive-transitions.php

Real usefulness still requires coach review against actual drills/matches.
This feature has no labeled tactical-outcome dataset and makes no accuracy or
performance-improvement claim.
