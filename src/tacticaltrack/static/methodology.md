# TacticalTrack v2 — equations, basis, and limits

Current implementation: new personal models default to a separate 50/50
Random Forest–Linear SVR blend for each player. Initial activation requires a
chronological baseline/incumbent comparison; after calibration, completed
genuine answers support expanding-history refits. See
`docs/continuous-personal-blend.md` for the exact recipe and its limits.
The experimental selection policy compares other algorithms, optional public
features and shared models with personal corrections. The basic test console
also exposes coach-configured objectives,
activity history and disposable checks. The earlier classification equations
below remain useful for the compatibility path; they are not a claim that every
current model uses that classifier. Read `docs/personalized-fatigue.md`,
`docs/tactical-advice.md` and `docs/testing-console.md` for the current workflows.

This is a single-player research prototype, not a validated injury predictor. The single-player scope makes integration and testing simpler; it does not establish better GPS or fatigue accuracy. Validate these independently against reference measurements.

## 1. What changed

The manager enters height (cm), weight (kg), one player ID, pitch dimensions and a target rectangle. Public tracking measurements use km/h and km. Pitch coordinates and positional uncertainty use meters, acceleration uses m/s², and time uses seconds/minutes. Internally the model retains SI movement features for consistent training and serving.

speed_mps = speed_kmh / 3.6
speed_kmh = speed_mps × 3.6
distance_km = distance_m / 1000
height_m = height_cm / 100

These are exact unit conversions, not physiological relationships.

## 2. Height and weight

BMI (kg/m²) = weight_kg / (height_cm / 100)².

Source: CDC, Calculating BMI:
https://www.cdc.gov/growth-chart-training/hcp/using-bmi/calculating-bmi.html

BMI is displayed as context only. It is not a fatigue multiplier, a fitness grade, a body-fat measurement, or a substitution trigger. CDC notes that BMI does not distinguish fat, muscle and bone:
https://www.cdc.gov/bmi/about/index.html

The version-2 model feature vector includes height_cm and weight_kg alongside nine movement features. This allows a model trained on suitable varied real data to learn any useful relationships; it does not assume heavier or taller players are more fatigued. For one player with constant height/weight, no relationship between those values and fatigue can be identified from that player's data alone. The one-player synthetic demo keeps them constant, so changing them does not create a learned fatigue effect. Their current numerical use outside the model is the descriptive BMI equation. No invented coefficients are added to force them to change a fatigue prediction.

## 3. The fatigue model is learned, not a physiological equation

The original implementation used a Random Forest trained on synthetic movement patterns. It was not based on a published fatigue formula. Version 2 adds profile inputs, and requires retraining; it still needs real independently labeled data.

For a Random Forest classifier:

p(c | x) = (1/T) × sum over trees t of p_t(c | x)
predicted_class = argmax over c of p(c | x)

Each tree routes the feature vector x through learned splits. Its leaf class distribution supplies p_t. scikit-learn averages those distributions, then selects the largest. These are model class estimates, not a calibrated probability of physiological fatigue or injury. We do not display an injury probability.

Source: scikit-learn RandomForestClassifier documentation:
https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html

SVM is an optional alternative selected during training. It uses scaled features and a learned separating decision function, not the Random Forest equation. The demo service uses Random Forest.

The feature vector includes cumulative distance, current/mean speed, speed standard deviation, high-speed time ratio, high-acceleration time ratio, frequency of large speed changes, mean absolute acceleration, window distance, height and weight. The rolling window is 30 seconds, with at least 10 seconds of usable data and no gap above two seconds.

For interval i ending at time t_i, dt_i = t_i − t_(i−1):
mean_speed = sum(speed_i × dt_i) / sum(dt_i)
speed_std = sqrt(sum((speed_i − mean_speed)² × dt_i) / sum(dt_i))
high_speed_ratio = sum(dt_i where speed_i ≥ 5.5 m/s) / sum(dt_i)
high_acceleration_ratio = sum(dt_i where abs(acceleration_i) ≥ 2.5 m/s²) / sum(dt_i)
speed_change_frequency = count(abs(speed_i − speed_(i−1))/dt_i ≥ 1 m/s²) / window_duration_s
window_distance = last cumulative distance − first cumulative distance

These definitions and thresholds are transparent engineering defaults from this project, not published fatigue thresholds. They describe motion. Low speed may reflect a drill, tactics or deliberate rest rather than fatigue. Changing the sampling/aggregation policy requires reevaluation and usually retraining.

## 4. One-player training and evaluation

For data from one player, hold out complete sessions (25%, deterministic seed 42). Collect several independently labeled sessions with all classes represented in train and test sets. Do not randomly split overlapping windows. A single session is rejected for training/evaluation. Personal session-held-out performance does not establish generalization to other players.

For future multi-player data, training automatically holds out complete players instead. The report identifies the split basis and exact held-out groups. Height/weight features must exist in the training CSV, and the same profile values must be used when serving that session.

## 5. Fatigue and recovery coaching rules

The code uses explicit, inspectable rules rather than pretending the classifier is a coach or physician. These rules are in coaching.py, function suggest. Manager feedback and model output are kept separate.

Default configurable policy:
- High current perceived exertion: at least 8/10.
- Persistent non-demo model High: at least 120 seconds of successive estimates, each at most 15 seconds apart. Missing estimates reset this duration.
- Recovery review period: at least 3 minutes, explicitly entered by the manager.

These exact numbers and their conjunction are PROTOTYPE HEURISTICS. The sources below support monitoring both external work and athlete response, not these numerical substitution thresholds.

Decision order:
1. Reported actual unresponsiveness: stop play and seek emergency medical help immediately. Never wait for an AI prediction.
2. Reported pain/dizziness: remove from activity and arrange qualified assessment before returning to play.
3. High player-reported exertion OR a non-demo High estimate, PLUS poor response to instructions, PLUS no improvement after the configured recovery period: suggest benching/substitution and review.
4. A high concern without all those observations: pause intense efforts, reduce load, check the player and reassess.
5. Synthetic model fatigue alone can never trigger real benching advice. Human-reported symptoms and exertion can still generate feedback-based concerns independently.

These actions support manager review. The software does not prove a reduction in injury risk and does not clear a player to return. It does not infer unresponsiveness, pain, exhaustion or recovery from GPS data. A current exertion report is not the same as a post-session RPE training-load measurement.

Monitoring rationale (primary practical guide):
The athlete monitoring cycle: a practical guide to interpreting and applying training monitoring data, BJSM (2017):
https://bjsm.bmj.com/content/51/20/1451
It discusses combining external load, internal response, perceived well-being and readiness. We use that principle; we have not reproduced or validated its monitoring framework.

Emergency rationale (Red Cross):
https://www.redcross.org/take-a-class/resources/learn-first-aid/unresponsive-and-breathing-person
Actual unresponsiveness requires immediate assessment and emergency help, not a routine fatigue substitution rule.

## 6. Heatmap and assigned position

Pitch coordinates use a manager-calibrated local frame: x = 0 at the left end, y = 0 at the top touchline. The manager enters pitch length/width and selects a target rectangle for a particular drill/phase. The manager also specifies attacking direction. These are NOT latitude and longitude. GPS-to-pitch projection, orientation and calibration remain upstream responsibilities.

For each reliable interval (gap no greater than 2 seconds), add dt seconds to the 12-by-8 heatmap cell containing its endpoint. The heatmap retains up to five minutes of recent history and at most 5,000 points. Overlapping API windows do not double-count samples. Duplicate/stale windows are rejected. Heatmap intensity is relative occupancy, not running speed.

cell_x = min(11, floor(x_m / pitch_length_m × 12))
cell_y = min(7, floor(y_m / pitch_width_m × 8))
cell_seconds += dt
occupancy_percent = 100 × time_in_zone / valid_position_time

Only samples with supplied GPS uncertainty at or below the manager's limit (default 5 m) count toward positional analysis. Near the target boundary, positions within the reported uncertainty radius are classified as uncertain rather than definitely in/out. The uncertainty estimate is only as reliable as the sensor/estimator that supplies it.

Position suggestions require at least 10 reliable seconds and at least 80% reliable coverage of the elapsed heatmap window (gaps count against coverage). A "return to zone" cue requires even the possible-inside percentage (definitely-inside plus boundary-uncertain) to fall below the coach's occupancy target (default 60%). These are engineering review thresholds, not validated tactical standards. Occupancy does not distinguish appropriate tactical movement from mistakes. Narrow zones relative to GPS uncertainty cannot be judged reliably.

## 7. When the player cannot move forward

A single player's heatmap cannot tell whether the player has the ball, whether a defender blocks the way, whether a teammate is available, or whether forward movement is intended. The manager must explicitly mark the forward route as blocked. Advice is therefore conditional: look for a safe side/back option; if support and space exist, consider a one-two, overlap or another supporting movement. We do not claim to have detected an open passing lane or predict the best move.

FIFA Training Centre — Combination play in the final third (Zamrat):
https://www.fifatrainingcentre.com/en/practice/elite-sessions/in-possession/combination-play-in-the-final-third.php
The session discusses using width and combinations to create opportunities. It inspires these conditional coaching options; it does not validate this single-player rule engine.

## 8. Accuracy still requires measurements

No real labeled recordings, reference GPS trials, injury outcomes, ball tracking or opponent tracking were supplied. A synthetic demo score is a software integration check only. Before using recommendations during real activity, evaluate speed/distance errors against a measured route, position error against known pitch points, missing packets, session-held-out fatigue metrics against independent labels, and whether a qualified coach considers the suggestions appropriate. The model does not estimate injury probability.

## Additional report-learning pipeline

An expanded hardware feature extractor and report regressors are now available alongside the original v2 demo classifier. They are documented in docs/ai-training.md in the project. The expanded extractor derives acceleration and braking separately, plus position geometry, starts/stops and speed-derived jerk. Public SoccerMon data train a whole-session exertion regressor; personal time-matched player fatigue reports train a separate window-fatigue regressor. The older synthetic classifier is not presented as having learned these newer targets. See the /reports, /session/report and /session/exertion API schemas in /docs.
