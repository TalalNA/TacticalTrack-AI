# The equation used by the personal fatigue model

The page uses the actual saved model for the selected player and workspace.
New personal models and the persistent manual demonstration default to a 50/50
Random Forest–Linear SVR blend. Both components use the same training-only,
session-weighted scaler and genuine answers. Each component's finite prediction
is bounded to 0–10 before averaging:

F_hat(x) = 0.5 * clip(RF(x), 0, 10) + 0.5 * clip(LinearSVR(x), 0, 10)

The RF has 250 trees, maximum depth 2 and minimum 8 observations per leaf.
The Linear SVR uses C=0.3 and epsilon=0.05. See
docs/continuous-personal-blend.md for the complete settings and update policy.
The component weights are fixed, and the current fatigue answer is never an
input. Existing saved RF-only models remain supported until a new model passes
the fresh-session migration comparison.

Disposable algorithm checks and the experimental selection policy also compare
other regressors and shared models. For a shared model:

F_hat(player, x) = clip(shared_fatigue_head(x) + regularized_player_residual(x), 0, 10)

The trace reports the actual base and correction. A native boosted model is
reported as that model's prediction; it is not described as an average of 250
Random Forest trees. See docs/personalized-fatigue.md for the full design.
The Random Forest equation below remains the explanation for that candidate:


F_hat(x) = clip((T_1(x) + T_2(x) + ... + T_250(x)) / 250, 0, 10)

x is the feature vector extracted from the current sensor window: speed summaries, acceleration, braking, movement distance, available position/IMU features, and the profile inputs included in that model. It does not contain the player's current fatigue answer.

Each regression tree follows learned conditions such as:

mean_speed_mps <= a learned threshold
peak_deceleration_mps2 > another learned threshold

The conditions route the window to one leaf. With the default squared-error trees, the leaf estimate is a weighted mean of the fatigue answers in its training examples:

T_t(x) = sum(w_i * y_i) / sum(w_i), for examples reaching that leaf

y_i is the player's reported fatigue during training. w_i includes session weights and the sampling weights caused by drawing bootstrap samples for the tree. These are learned tree regions, not manually invented physiological coefficients for speed, height or mass. The forest averages all 250 tree estimates.

Source: scikit-learn RandomForestRegressor documentation:
https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestRegressor.html

## Inspect the real calculation on the website

The default blend's prediction panel shows both bounded component scores,
their 50/50 sum and any personal correction. Expand the calculation details
to inspect the actual component settings and scores. An existing RF-only
model instead shows the sum of its tree outputs, the division by the number
of trees and the first tree's conditions. These values come from the saved
model; they are not decorative examples.

For an RF-only arithmetic example, if 250 trees sum to 1238.0:

F_hat(x) = 1238.0 / 250 = 4.952 / 10

The page now shows three decimal places and the calculation shows six. Previously both 5.000 and 4.952 appeared as 5.0, hiding a real change of 0.048. The display classes are separate: Normal <=3, Moderate >3–6, High >6. A score may change without moving to another class.

## Why some edits do not change the numerical estimate

1. Nearby inputs can reach the same leaves. The Random Forest component is piecewise constant; the blend also includes the Linear SVR response. Neither guarantees a change for every edit.
2. Different leaves can contain the same average answer, or changes across trees can cancel.
3. A requested speed can be capped by the acceleration/braking and run-cycle duration of the manual generator. Raising that request further can leave the actual generated samples unchanged.
4. Height or mass that never varied in the training data cannot have an independently learned effect. The page flags those constant training inputs.
5. Moving a whole trajectory without changing its shape may leave the movement-geometry features unchanged.
6. Current personal models can use device-reported cumulative distance as well as speed-integrated window distance. The model's saved feature list determines which inputs it uses; a useful independent distance effect still requires suitable varied training examples.
7. Changing a fatigue answer changes the supervised target for a future update. It does not change a current game prediction directly.

The blend's live update message confirms both components were recalculated
from the current inputs. The RF-only trace can additionally report changed
feature and tree-leaf counts. Valid manual JSON edits apply automatically;
malformed edits are marked as pending correction rather than silently
substituted by the old controls.

## Learning from experience

Save matched sensor windows and fatigue answers during training. Initial
activation requires evaluation on later whole sessions against the earlier
mean and any incumbent. After calibration, completed-session feedback queues
a full refit of both components on accumulated genuine answers. Saved
pre-answer predictions are scored before refitting; missing forecasts remain
unavailable. Future accuracy still needs later independent evidence; more
examples do not guarantee every update is better.

## Restarting a training session

Restart training session abandons the current unfinished training session and begins a new unique session ID with zero saved windows and an empty answer. Unfinished records are retained for audit but excluded from training. Previous completed sessions and the active model are preserved. This operation does not erase all learned experience or reset the model to an untrained state.

In the measured workspace a restart also clears the imported window, requiring a fresh recording. In the demonstration workspace the current controls stay available for another controlled experiment.
