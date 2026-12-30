# Player-specific fatigue during effort and recovery

The personal Random Forest now receives explicit causal recovery history.
Learning protocol 5 adds recovery feature contract 1. The public hardware
contract remains version 2, and existing artifacts keep their original inputs.

## What is measured

For the preceding 60, 300 and 900 seconds, the AI computes observed duration,
coverage, stationary duration, low-activity duration, high-speed duration and
distance. A window boundary clips supported intervals, rather than rounding to
whole sensor packets. Standing is speed below 0.5 m/s; low activity is below
2 m/s and includes standing. High speed retains the prototype 5.5 m/s band.
These are engineering bins, not individual physiological thresholds.

The model also receives the ongoing standing, low-activity, non-high-speed and
high-speed streaks, observed high-speed bout count, unknown recording time and
continuous observed time since the last gap. Streaks restart after a gap.

Three filtered squared-speed summaries retain prior effort on different time
scales. For a supported interval of duration `dt`, ending speed `v`, and horizon
`h`, the feature recurrence is:

```text
memory_next = memory_previous * exp(-dt / h)
              + v² * (1 - exp(-dt / h))
```

These are movement-input summaries in m²/s², not fatigue ratings, percentages
of energy remaining or fitted physiological recovery constants. During observed
standing they decrease; earlier effort persists longer in the slower summary.
Their initial zero means no prior effort has been observed in this recording;
it does not establish the player's starting fatigue. Existing accumulated
distance, sprint duration and acceleration features remain available too.

Intervals over two seconds are unknown. They contribute no assumed rest,
distance or recovery; filtered memories pause across them. Coverage and unknown
duration expose the missing context. If no supported measurements exist in a
window, its intensity/distance summaries are unavailable. A disconnected sensor
during half-time is not evidence that the player rested or fully recovered.

## What is learned per player

The private forest learns the relationship between these histories and that
player's genuine current-fatigue answers. It can distinguish the same current
speed after different prior efforts, and can learn different recovery responses
for different players. No hardcoded subtraction forces fatigue down by a
particular number per resting minute. No previous prediction becomes a target.

Training must include timestamped fatigue answers before effort, after varied
efforts and at multiple points during standing/walking recovery. Ask how fatigued
the player feels at that moment, without first showing the estimate. A single
whole-session exertion answer cannot supply those labels.

## Live game and training behavior

Keep the API session open for the full game or training recording, including
movement bouts, standing and half-time. Movement bouts are represented within
that continuous history; starting a new API session resets observed history.
Continue sending measurements while standing/walking and during breaks. The
existing `/analyze` and versioned integration window path compute and store
these inputs automatically from accepted past/current samples. Overlapping
windows are merged by the existing coordinator rather than counted twice.
Retrying the same active session start preserves that history. A stored session
cannot be resumed after a reset or process restart with empty history; use a
new ID. Unsupported personal-model feature contracts leave the live estimate
unavailable while valid measurement collection can continue.

During a game the predictor needs only sensor measurements. Its history inputs
change with movement and observed rest, while its learned parameters remain
fixed. Training feedback updates the private forest after a completed labeled
training session, with saved predictions scored before refitting. Initial
calibration/data gates and failure recovery remain in place.

The read-only AI evaluator supports recovery-aware inference when supplied a
continuous recording from session start. An isolated manual movement window is
not a substitute for its missing earlier history. Basic short manual examples
can still exercise the old window-only inputs.

## Compatibility and limits

`recovery_feature_version: 1` and `recovery_definition` identify models trained
with recovery inputs. Models without those inputs remain loadable. They do not
gain learned recovery behavior just by restarting. A newly trained model needs
complete recovery feature values in its training snapshot. Legacy isolated raw
windows are not silently treated as complete session histories: unavailable
columns stay excluded rather than being filled with invented zeros.

Restart the service to load the code. Collect new labeled movement/recovery
recordings to train the new inputs; no real player database or serving model
was modified by these software tests. The earlier SoccerMon exertion error does
not validate this current-fatigue model. Recovery accuracy and the best model
family remain unestablished until matching real data can be evaluated.
