# Distance and sprint duration in fatigue learning

Learning protocol 5 also supplies [causal effort and recovery history](player-recovery.md)
for personal models. It preserves the distance/sprint definitions below and
does not use gaps as assumed recovery or copy session RPE into live-fatigue labels.

The personal current-fatigue learner can use all of these measurements when
available in its training data:

| Feature | Meaning | Unit |
| --- | --- | --- |
| `distance_from_speed_m` | Speed-integrated distance in the current observation window | metres |
| `reported_total_distance_m` | Device cumulative distance since session start | metres |
| `window_sprint_time_s` | Supported sprint/high-speed time in the current window | seconds |
| `history_distance_m` | Speed-integrated distance across accepted session history | metres |
| `history_high_speed_s` | Supported sprint/high-speed time across accepted session history | seconds |

The usual window is the most recent 30 seconds. Distances are path lengths,
not displacement between the first and last pitch positions. Device totals and
speed-integrated distance are separate observations: a device may have recorded
distance before the AI received its first sample.

Sprint time uses the existing inclusive **5.5 m/s (19.8 km/h)** speed band.
This is the project's prototype high-speed band, not a validated universal
football sprint threshold. Each supported interval is classified using its
ending speed, consistently with the existing speed-bin ratios. Durations use
elapsed seconds, not packet counts. Intervals longer than two seconds contribute
neither sprint time nor speed-integrated distance. Unknown movement during gaps
is not assumed to be running or rest. A window with no supported intervals has
unavailable sprint duration, rather than an invented zero.

Accepted history merges overlapping incoming windows before calculating totals;
it does not add rolling-window totals together. No sprint duration before the
observed recording is invented from the device's distance counter.

The two explicit personal workload inputs have feature version 1. The public
hardware feature contract remains version 2; existing public and personal models
remain loadable. Learning protocol version 4 adds these optional inputs and
accumulated sprint duration to the available player-correction inputs. Old
database windows can derive the new inputs from their stored raw samples during
training reads. This does not rewrite saved labels, feature JSON or model files.
If valid raw samples are unavailable, missing features remain unavailable.

These inputs are eligible for learning; no fixed fatigue weights force them to
dominate a prediction. Their effect must be learned from genuine player fatigue
reports and checked on later whole sessions. Existing active models retain
their original feature list. A new model can use the extra inputs after normal
training and validation approve it; moving a fatigue-answer slider never directly
sets a game prediction. Use the AI database collection workflow for full history
inputs; the legacy session CSV retains its existing schema.

`tests/test_workload_features.py` checks units, interval weighting, packet-density
invariance, gaps, thresholds, overlapping windows, old-record compatibility and
all available regressor families. Synthetic fixtures test the implementation;
they do not establish accuracy on athletes.
