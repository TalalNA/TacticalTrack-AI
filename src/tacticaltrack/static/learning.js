"use strict";
// Persistent manual training UI. Demonstration and measured workspaces have
// separate storage and player profiles. A fatigue answer is sent only when
// saving a training label, never when requesting a prediction. ai-tests.js
// supplies the independent read-only scenario and disposable-check controls.
const $ = (id) => document.getElementById(id);
const state = {
  source: "demonstration",
  last: null,
  pinned: null,
  customSamples: null,
  importedSamples: null,
  active: null,
  history: null,
  busy: false,
  previewSequence: 0,
  profiles: {},
  rawDirty: false,
  previewPending: false,
  editedControl: null,
};
const sensorIds = [
  "speed",
  "acceleration",
  "braking",
  "cycles",
  "distance",
  "x",
  "y",
  "movement",
  "accuracy",
];
const number = (id) => Number($(id).value);
const uid = (prefix) =>
  `${prefix}-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 7)}`;
const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
function profile() {
  const p = {
    player_id: $("playerId").value.trim(),
    height_cm: number("height"),
    weight_kg: number("weight"),
  };
  if (!p.player_id) throw Error("Enter a player ID first.");
  return p;
}
function controls() {
  return {
    target_speed_kmh: number("speed"),
    acceleration_mps2: number("acceleration"),
    deceleration_mps2: number("braking"),
    cycles: number("cycles"),
    duration_s: 30,
    distance_before_km: number("distance"),
    start_x_m: number("x"),
    start_y_m: number("y"),
    movement: $("movement").value,
    gps_accuracy_m: number("accuracy"),
  };
}
function requestWindow() {
  const body = { player: profile() };
  if (state.source === "measured") {
    if (!state.importedSamples)
      throw Error("Import a sensor JSON recording first.");
    body.samples = state.importedSamples;
  } else if (state.rawDirty) {
    let samples;
    try {
      samples = JSON.parse($("rawSamples").value);
    } catch {
      throw Error(
        "Sensor JSON is incomplete or invalid. No current prediction is available.",
      );
    }
    if (!Array.isArray(samples))
      throw Error("Sensor JSON must be a sample array.");
    state.customSamples = samples;
    state.rawDirty = false;
    body.samples = samples;
  } else if (state.customSamples) {
    body.samples = state.customSamples;
  } else {
    body.controls = controls();
  }
  return body;
}
async function api(path, body, method = "POST") {
  const response = await fetch(path, {
    method: body === undefined ? "GET" : method,
    headers: { "Content-Type": "application/json" },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  let value;
  try {
    value = await response.json();
  } catch {
    throw Error(
      "The AI service did not return JSON. Check the terminal and reload the service.",
    );
  }
  if (!response.ok) {
    let message = value.detail;
    if (Array.isArray(message))
      message = message.map((e) => `${e.loc.join(".")}: ${e.msg}`).join(" · ");
    throw Error(
      typeof message === "string" ? message : JSON.stringify(message),
    );
  }
  return value;
}
function message(text, error = false) {
  $("message").textContent = text;
  $("message").classList.toggle("error", error);
}
function syncControls() {
  document.querySelectorAll("button,input,select,textarea").forEach((e) => {
    e.disabled = state.busy;
  });
  $("pinPrediction").disabled =
    state.busy || state.last?.prediction_0_10 == null;
  $("copyToDemo").disabled = state.busy || !state.importedSamples;
  $("applyJson").disabled = state.busy || state.source === "measured";
  $("rawSamples").readOnly = state.source === "measured";
}
async function action(fn) {
  if (state.busy) return;
  state.busy = true;
  syncControls();
  try {
    await fn();
  } catch (error) {
    message(error.message, true);
  } finally {
    state.busy = false;
    syncControls();
    if (state.previewPending) {
      state.previewPending = false;
      refreshWindow().catch((e) => message(e.message, true));
    }
  }
}
function emptyRow(tbody, count, text) {
  tbody.replaceChildren();
  const row = tbody.insertRow();
  const cell = row.insertCell();
  cell.colSpan = count;
  cell.textContent = text;
  cell.className = "empty";
}
function addRow(tbody, values) {
  const row = tbody.insertRow();
  for (const value of values) {
    const cell = row.insertCell();
    cell.textContent = value ?? "—";
  }
  return row;
}
function displayNumber(value, digits = 2) {
  return value == null ? "—" : Number(value).toFixed(digits);
}
function renderWindow(data) {
  const previous = state.last;
  state.last = data;
  const values = [
    ["Mean speed", data.metrics.mean_speed_kmh, "km/h", 1],
    ["Peak speed", data.metrics.max_speed_kmh, "km/h", 1],
    ["Window distance", data.metrics.distance_km, "km", 3],
    ["Peak acceleration", data.metrics.peak_acceleration_mps2, "m/s²", 2],
    ["Peak deceleration", data.metrics.peak_deceleration_mps2, "m/s²", 2],
    ["Direction changes", data.metrics.turns, "turns", 0],
  ];
  $("windowMetrics").replaceChildren();
  for (const [label, value, unit, precision] of values) {
    const card = document.createElement("div");
    card.className = "metric";
    const name = document.createElement("span");
    name.textContent = label;
    const b = document.createElement("b");
    b.textContent = displayNumber(value, precision);
    const small = document.createElement("small");
    small.textContent = unit;
    card.append(name, b, small);
    $("windowMetrics").append(card);
  }
  if (!state.rawDirty && document.activeElement !== $("rawSamples"))
    $("rawSamples").value = JSON.stringify(data.samples, null, 2);
  $("featureValues").textContent = JSON.stringify(data.features, null, 2);
  $("modelInputNote").textContent = data.model_inputs.length
    ? `This model consumes ${data.model_inputs.length} numerical features. No fatigue answer is passed to its predictor.`
    : "No active personal model yet. The numerical feature vector below will become training input.";
  const prediction = data.prediction_0_10;
  $("predictionValue").textContent =
    prediction == null ? "—" : prediction.toFixed(3);
  $("predictionClass").textContent = data.fatigue_class ?? "Model needed";
  $("predictionMeter").value = prediction ?? 0;
  $("predictionMeter").hidden = prediction == null;
  let note =
    prediction == null
      ? (data.prediction_error ??
        "No personal model yet. Complete labeled sessions, or load the separate demonstration examples.")
      : `${state.source === "demonstration" ? "DEMO MODEL" : "Experimental personal model"} · version ${data.model_version?.slice(0, 8) ?? "file model"} · no fatigue answer used.`;
  if (data.features_outside_training_range.length)
    note += ` Outside learned ranges: ${data.features_outside_training_range.join(", ")}.`;
  $("predictionNote").textContent = note;
  const diagnostics = data.prediction_reliability;
  if (diagnostics?.flags?.includes("component_disagreement"))
    $("predictionNote").textContent += ` RF and SVR differ by ${diagnostics.component_gap_0_10.toFixed(2)} points.`;
  if (diagnostics?.flags?.some(flag => flag.endsWith("clipping")))
    $("predictionNote").textContent += " A model output was limited to the 0–10 range.";
  if (diagnostics?.flags?.includes("training_ranges_unavailable"))
    $("predictionNote").textContent += " Some training ranges are unavailable.";
  if (state.pinned && prediction != null) {
    const diff = prediction - state.pinned.value;
    $("comparison").hidden = false;
    $("comparison").textContent =
      `Pinned: ${state.pinned.value.toFixed(3)}/10 → current: ${prediction.toFixed(3)}/10 (${diff >= 0 ? "+" : ""}${diff.toFixed(3)}). ${state.pinned.version !== data.model_version ? "The model version also changed." : "Same model; sensor/profile inputs changed."}`;
  } else {
    $("comparison").hidden = true;
  }
  renderCalculation(data, previous);
  renderControlFeedback(data);
  drawCharts(data.samples);
  syncControls();
  if ($("message").classList.contains("error"))
    message("Valid sensor edits applied; prediction recalculated.");
}

function renderControlFeedback(data) {
  const notes = [];
  if (data.requested_speed_capped)
    notes.push(
      `Speed is capped: requested ${data.requested_peak_kmh.toFixed(1)} km/h, attainable ${data.attainable_peak_kmh.toFixed(1)} km/h. Increasing target speed above this limit does not change the movement; reduce cycles or increase acceleration/braking to test a higher speed.`,
    );
  const field = {height:"height_cm",weight:"weight_kg",distance:"reported_total_distance_m"}[state.editedControl];
  if (field && data.model_inputs.length) {
    if (!data.model_inputs.includes(field))
      notes.push(`${state.editedControl === "distance" ? "Prior distance" : state.editedControl} is not an input of this saved model. Changing it cannot change this model's prediction; new labeled training is needed to learn from it.`);
    else if ((data.constant_training_inputs ?? []).includes(field))
      notes.push(`${field} was constant during this model's training. It has no learned independent effect on the prediction.`);
  }
  if (state.editedControl === "distance" && data.training_workload_coverage?.prior_distance_varied === false)
    notes.push("The saved training examples did not vary distance accumulated before the window. This model has not learned the independent fatigue effect of prior kilometres; changing a counter cannot supply that missing experience.");
  if (data.prediction_0_10 != null && !(data.recovery_inputs_used ?? []).length)
    notes.push("This saved model has no recovery-history inputs. Use continuous recordings and fatigue answers during effort AND rest to train recovery-aware predictions; changing the fatigue-answer slider does not simulate recovery.");
  $("controlFeedback").textContent = notes.join(" ");
  if (data.requested_speed_capped && state.editedControl === "speed")
    $("updateStatus").textContent = notes[0];
}

function renderCalculation(data, previous) {
  const calc = data.calculation;
  const blend = calc?.base_ensemble_explanation;
  if (data.prediction_0_10 != null && blend) {
    const components = blend.component_predictions_0_10;
    $("liveEquation").textContent =
      `F(x) = clip(0.5 × RF ${components.random_forest.toFixed(6)} + 0.5 × Linear SVR ${components.linear_svr.toFixed(6)} + personal correction ${calc.player_correction.toFixed(6)}, 0, 10) = ${data.prediction_0_10.toFixed(6)} / 10`;
    $("treeTrace").textContent = JSON.stringify(blend, null, 2);
    $("updateStatus").textContent =
      `Recalculated both components from current inputs · fingerprint ${data.input_fingerprint}. No fatigue answer was used.`;
    $("inputNotice").textContent =
      "Each component contributes 50%. Both learn from this player's completed, answered training sessions.";
    return;
  }
  if (
    data.prediction_0_10 != null &&
    (!calc?.available || calc.tree_count == null)
  ) {
    $("liveEquation").textContent =
      calc?.equation ??
      `Selected regressor prediction = ${data.prediction_0_10.toFixed(6)} / 10`;
    $("treeTrace").textContent = JSON.stringify(
      calc ?? {
        note: "Native model prediction; no individual-tree trace is available.",
      },
      null,
      2,
    );
    $("updateStatus").textContent =
      `Prediction ${data.prediction_0_10.toFixed(6)} from the selected model. No fatigue answer was used.`;
    $("inputNotice").textContent =
      calc?.player_correction != null
        ? `Base: ${calc.base_prediction.toFixed(6)}; learned personal correction: ${calc.player_correction.toFixed(6)}. Clipped to 0–10.`
        : "";
    return;
  }
  if (!calc?.available || data.prediction_0_10 == null) {
    $("liveEquation").textContent =
      "No numerical estimate until a compatible personal model is available.";
    $("treeTrace").textContent =
      data.prediction_error ??
      "Train on enough labeled sessions, then inspect the actual tree outputs here.";
    $("updateStatus").textContent =
      data.prediction_error ??
      "Current inputs received. A personal model is required to calculate fatigue.";
    $("inputNotice").textContent = "";
    return;
  }
  $("liveEquation").textContent =
    `F(x) = sum of ${calc.tree_count} tree estimates ÷ ${calc.tree_count} = ${calc.sum_tree_predictions.toFixed(6)} ÷ ${calc.tree_count} = ${data.prediction_0_10.toFixed(6)} / 10`;
  $("treeTrace").textContent = JSON.stringify(
    {
      tree_count: calc.tree_count,
      tree_predictions: calc.tree_predictions,
      first_tree_decisions: calc.first_tree_path,
    },
    null,
    2,
  );
  const notes = [];
  if (data.requested_speed_capped)
    notes.push(
      `Requested ${data.requested_peak_kmh.toFixed(3)} km/h is limited to an attainable peak of ${data.attainable_peak_kmh.toFixed(3)} km/h by acceleration, braking and cycle duration; sampled peak is ${data.metrics.max_speed_kmh.toFixed(3)} km/h.`,
    );
  const constant = (data.constant_training_inputs ?? []).filter((n) =>
    ["height_cm", "weight_kg"].includes(n),
  );
  if (constant.length)
    notes.push(
      `${constant.join(", ")} stayed constant in training, so an independent effect was not learned.`,
    );
  $("inputNotice").textContent = notes.join(" ");
  if (!previous?.calculation?.available || previous.prediction_0_10 == null) {
    $("updateStatus").textContent =
      `Calculated from current inputs · fingerprint ${data.input_fingerprint}.`;
    return;
  }
  if (previous.model_version !== data.model_version) {
    $("updateStatus").textContent =
      `New learned model ${data.model_version?.slice(0, 8) ?? "file model"} loaded. The estimate now uses that version's accumulated experience.`;
    return;
  }
  const changed = data.model_inputs.filter(
    (name) =>
      Math.abs(
        (data.model_input_values[name] ?? 0) -
          (previous.model_input_values[name] ?? 0),
      ) > 1e-9,
  );
  const leafChanges = calc.leaf_ids.filter(
    (id, i) => id !== previous.calculation.leaf_ids[i],
  ).length;
  const delta = data.prediction_0_10 - previous.prediction_0_10;
  if (!changed.length) {
    $("updateStatus").textContent =
      "Recalculated: model-input features are unchanged, so the estimate is unchanged. Stored context or absolute position can change without changing the learned movement features.";
  } else if (Math.abs(delta) < 1e-12) {
    $("updateStatus").textContent =
      `Recalculated ${changed.length} changed model inputs; ${leafChanges}/${calc.tree_count} tree leaves changed. The learned average is unchanged (a Random Forest plateau). More matched training examples may teach a new response.`;
  } else {
    $("updateStatus").textContent =
      `Live update: ${changed.length} model inputs changed; ${leafChanges}/${calc.tree_count} tree leaves changed. Estimate ${previous.prediction_0_10.toFixed(6)} → ${data.prediction_0_10.toFixed(6)} (${delta >= 0 ? "+" : ""}${delta.toFixed(6)}).`;
  }
}
async function restartTrainingSession(savedSession = null) {
  if (state.active?.mode === "inference")
    throw Error("Finish the game before restarting training.");
  const p = profile();
  const oldId =
    savedSession?.session_id ??
    state.active?.id ??
    state.history?.sessions.find(
      (s) => s.mode === "training" && s.status === "active",
    )?.session_id ??
    uid("empty");
  if (state.active && state.active.id !== oldId)
    throw Error(
      "Finish the current session before restarting a different saved session.",
    );
  const newId = uid("train");
  if (state.source === "measured") await ensureMeasuredProfile(p);
  await api(
    state.source === "demonstration"
      ? "/lab/sessions/restart"
      : "/session/restart",
    state.source === "demonstration"
      ? { player_id: p.player_id, session_id: oldId, new_session_id: newId }
      : { session_id: oldId, new_session_id: newId },
  );
  state.active = {
    id: newId,
    mode: "training",
    player: p,
    offset: 0,
    saved: 0,
    source: state.source,
  };
  $("trainingSession").value = newId;
  $("fatigueAnswer").value = "";
  $("fatigueSlider").value = "5";
  $("confirmedAnswer").checked = false;
  $("trainingNote").textContent =
    `Fresh session ${newId} started with 0 saved windows. Prior completed training and the active model are preserved.`;
  if (state.source === "measured") {
    state.importedSamples = null;
    state.last = null;
    state.previewSequence++;
    $("sensorFile").value = "";
    $("rawSamples").value = "";
    $("fileName").textContent =
      "Import a fresh measured window for the restarted session.";
    $("predictionValue").textContent = "—";
    $("predictionClass").textContent = "Import a window";
    $("predictionMeter").value = 0;
    $("windowMetrics").replaceChildren();
    $("liveEquation").textContent = "Waiting for fresh sensor measurements.";
    $("treeTrace").textContent = "";
    $("updateStatus").textContent =
      "Session restarted; import a fresh measurement window.";
  }
  await refreshHistory();
  if (state.source === "demonstration") await refreshWindow();
  message(
    "Training session restarted. Unfinished old records are retained as abandoned and excluded from training; previous learned experience is kept.",
  );
}
$("restartTraining").onclick = () => action(() => restartTrainingSession());

function drawCharts(samples) {
  const c = $("speedChart"),
    ctx = c.getContext("2d"),
    w = c.width,
    h = c.height;
  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = "#0b151f";
  ctx.fillRect(0, 0, w, h);
  const maximum = Math.max(36, ...samples.map((p) => p.speed_kmh * 1.1));
  const left = 35,
    right = w - 12,
    top = 12,
    bottom = h - 24;
  ctx.font = "11px system-ui";
  for (let i = 0; i < 3; i++) {
    const y = top + ((bottom - top) * i) / 2;
    ctx.strokeStyle = "#263744";
    ctx.beginPath();
    ctx.moveTo(left, y);
    ctx.lineTo(right, y);
    ctx.stroke();
    ctx.fillStyle = "#91a8b9";
    ctx.fillText((maximum * (1 - i / 2)).toFixed(0), 5, y + 4);
  }
  const first = samples[0].timestamp_s,
    duration = Math.max(1, samples.at(-1).timestamp_s - first);
  ctx.fillStyle = "#91a8b9";
  ctx.fillText("0 s", left, h - 5);
  ctx.fillText(`${duration.toFixed(0)} s`, right - 32, h - 5);
  ctx.strokeStyle = "#c0f16e";
  ctx.lineWidth = 2.5;
  ctx.beginPath();
  samples.forEach((p, i) => {
    const x = left + ((right - left) * (p.timestamp_s - first)) / duration,
      y = bottom - ((bottom - top) * p.speed_kmh) / maximum;
    i ? ctx.lineTo(x, y) : ctx.moveTo(x, y);
  });
  ctx.stroke();
  const p = $("pitchChart"),
    g = p.getContext("2d");
  g.clearRect(0, 0, p.width, p.height);
  g.fillStyle = "#15342c";
  g.fillRect(0, 0, p.width, p.height);
  g.strokeStyle = "#658d7e";
  g.lineWidth = 1;
  g.strokeRect(5, 5, p.width - 10, p.height - 10);
  g.beginPath();
  g.moveTo(p.width / 2, 5);
  g.lineTo(p.width / 2, p.height - 5);
  g.stroke();
  g.beginPath();
  g.arc(p.width / 2, p.height / 2, (9.15 / 105) * p.width, 0, Math.PI * 2);
  g.stroke();
  g.strokeStyle = "#8cdcd5";
  g.lineWidth = 2;
  g.beginPath();
  samples.forEach((s, i) => {
    const x = 5 + (s.x_m / 105) * (p.width - 10),
      y = 5 + (s.y_m / 68) * (p.height - 10);
    i ? g.lineTo(x, y) : g.moveTo(x, y);
  });
  g.stroke();
  const last = samples.at(-1);
  g.fillStyle = "#eaf6e9";
  g.beginPath();
  g.arc(
    5 + (last.x_m / 105) * (p.width - 10),
    5 + (last.y_m / 68) * (p.height - 10),
    4,
    0,
    Math.PI * 2,
  );
  g.fill();
}
async function refreshWindow() {
  const sequence = ++state.previewSequence;
  try {
    const body = requestWindow();
    const result = await api(
      state.source === "demonstration" ? "/lab/preview" : "/ai/preview",
      body,
    );
    if (sequence === state.previewSequence) renderWindow(result);
    return result;
  } catch (error) {
    if (sequence !== state.previewSequence) return null;
    $("predictionValue").textContent = "—";
    $("predictionClass").textContent = "Invalid input";
    $("predictionMeter").hidden = true;
    $("controlFeedback").textContent = `Prediction unavailable: ${error.message}`;
    $("predictionNote").textContent = `No current prediction. Fix these inputs: ${error.message}`;
    $("updateStatus").textContent = "Input needs correction; no estimate is available for these values.";
    throw error;
  }
}
let debounce;
function schedulePreview() {
  state.previewSequence++;
  clearTimeout(debounce);
  $("updateStatus").textContent =
    "Inputs edited · recalculating from the latest values…";
  $("predictionValue").textContent = "…";
  $("predictionClass").textContent = "Recalculating";
  $("predictionMeter").hidden = true;
  debounce = setTimeout(() => {
    if (state.busy) {
      state.previewPending = true;
      return;
    }
    refreshWindow().catch((e) => {
      message(e.message, true);
    });
  }, 350);
}
function setPreset(high) {
  state.editedControl = null;
  const values = high
    ? { speed: 30, acceleration: 3.5, braking: 4, cycles: 3 }
    : { speed: 6, acceleration: 0.6, braking: 0.7, cycles: 1 };
  Object.assign(values, {
    accuracy: 2,
    x: 20,
    y: 34,
    movement: "lengthwise",
    distance: 0,
  });
  for (const [id, value] of Object.entries(values)) $(id).value = value;
  state.customSamples = null;
  state.rawDirty = false;
  $("rawHint").textContent =
    "Using the sensor controls. Valid JSON edits are also applied automatically.";
  schedulePreview();
}
for (const id of sensorIds)
  $(id).addEventListener("input", () => {
    state.editedControl = id;
    state.customSamples = null;
    state.rawDirty = false;
    $("rawHint").textContent =
      "Using the sensor controls. Valid JSON edits are also applied automatically.";
    schedulePreview();
  });
for (const id of ["height", "weight"])
  $(id).addEventListener("input", () => {
    state.editedControl = id;
    schedulePreview();
  });
$("playerId").addEventListener("change", () => {
  if (state.active) {
    message("Finish the active session before changing the player ID.", true);
    $("playerId").value = state.active.player.player_id;
    return;
  }
  state.pinned = null;
  action(async () => {
    await refreshHistory();
    if (state.source === "demonstration" || state.importedSamples)
      await refreshWindow();
  });
});
$("sensorForm").onsubmit = (event) => {
  event.preventDefault();
  action(refreshWindow);
};
$("lowPreset").onclick = () => setPreset(false);
$("highPreset").onclick = () => setPreset(true);
$("refreshWindow").onclick = () => action(refreshWindow);
$("predictButton").onclick = () =>
  action(async () => {
    await refreshWindow();
    message(
      state.last.prediction_0_10 == null
        ? "No active personal model for this workspace/player yet."
        : "Prediction refreshed from sensor values. No fatigue answer was sent.",
    );
  });
$("pinPrediction").onclick = () => {
  if (state.last?.prediction_0_10 != null) {
    state.pinned = {
      value: state.last.prediction_0_10,
      version: state.last.model_version,
    };
    message(
      "Prediction pinned. Change a sensor parameter or select a contrasting preset.",
    );
  }
};
$("fatigueSlider").oninput = () => {
  $("fatigueAnswer").value = $("fatigueSlider").value;
  explainTrainingAnswer();
};
$("fatigueAnswer").oninput = () => {
  if ($("fatigueAnswer").value !== "")
    $("fatigueSlider").value = $("fatigueAnswer").value;
  explainTrainingAnswer();
};
function explainTrainingAnswer() {
  $("answerHelp").textContent = "Answer edited, not learned yet. Save this window + answer, then finish the training session to request a model update. The answer is never a prediction input or a recovery-time control.";
  $("updateStatus").textContent = "Training answer changed; sensor inputs and the learned model are unchanged. The prediction should stay the same until a completed training update changes the model.";
}
function jobExplanation(job) {
  if (!job) return "No training job yet.";
  const r = job.result ?? {};
  const words = {
    waiting_for_data: "Waiting for more labeled sessions",
    waiting_for_new_session: "Waiting for a new unseen session",
    activated: "New model activated",
    rejected: "Candidate rejected; previous model preserved",
    unchanged: "Existing model already uses this data",
    queued: "Training queued",
    running: "Training in progress",
    failed: "Training failed; previous model preserved",
  };
  return `${words[job.status] ?? job.status}${r.message ? ": " + r.message : ""}`;
}
async function refreshHistory() {
  const id = encodeURIComponent(profile().player_id);
  const history = await api(
    state.source === "demonstration"
      ? `/lab/players/${id}`
      : `/ai/players/${id}/history`,
  );
  state.history = history;
  $("sessionCount").replaceChildren(
    document.createTextNode(String(history.completed_training_sessions) + " "),
  );
  const min = document.createElement("small");
  min.textContent = "/ 4 minimum";
  $("sessionCount").append(min);
  $("labelCount").replaceChildren(
    document.createTextNode(String(history.total_labeled_windows) + " "),
  );
  const minLabels = document.createElement("small");
  minLabels.textContent = "/ 20 minimum";
  $("labelCount").append(minLabels);
  const metadata = history.active_model_metadata;
  $("activeModelDetails").textContent = metadata
    ? JSON.stringify(metadata, null, 2)
    : "No active model.";
  $("modelState").textContent = history.active_model_version
    ? "Active"
    : "Not trained";
  $("modelVersion").textContent = history.active_model_version
    ? `Version ${history.active_model_version.slice(0, 8)} · ${metadata.training_rows} training windows`
    : "Waiting for labeled sessions";
  $("modelError").textContent = metadata
    ? `${displayNumber(metadata.mae_0_10)} / 10`
    : "—";
  $("modelBaseline").textContent = metadata?.evaluation_stage === "explicit_demo_schema_upgrade_no_new_validation"
    ? "Demo model upgraded from existing answers; no new validation score"
    : metadata?.evaluation_stage === "saved_predictions_before_feedback_and_refit"
    ? "Error from saved predictions before feedback; updated model awaits new testing"
    : metadata
      ? `Mean baseline ${displayNumber(metadata.mean_baseline_mae_0_10)} / 10`
      : "No evaluation yet";
  $("learningStatus").textContent =
    `${history.eligible_labeled_windows} labeled windows from completed training sessions. ${jobExplanation(history.latest_training_job)}`;
  const sessions = $("sessionRows");
  sessions.replaceChildren();
  for (const s of history.sessions) {
    const row = addRow(sessions, [
      s.session_id,
      s.mode === "training" ? "Training" : "Game / inference",
      s.windows,
      s.labels,
      s.status,
    ]);
    if (s.status === "active") {
      const finish = document.createElement("button");
      finish.className = "subtle";
      finish.type = "button";
      finish.textContent = "Finish session";
      finish.onclick = () => action(() => finishHistorySession(s));
      row.lastElementChild.append(document.createElement("br"), finish);
      if (s.mode === "training") {
        const restart = document.createElement("button");
        restart.className = "subtle";
        restart.type = "button";
        restart.textContent = "Restart session";
        restart.onclick = () => action(() => restartTrainingSession(s));
        row.lastElementChild.append(restart);
      }
    }
  }
  if (!history.sessions.length)
    emptyRow(sessions, 5, "No saved sessions in this workspace yet.");
  const windows = $("windowRows");
  windows.replaceChildren();
  for (const w of history.windows)
    addRow(windows, [
      w.session_id,
      displayNumber(w.features.mean_speed_mps * 3.6, 1),
      displayNumber(w.features.peak_acceleration_mps2),
      displayNumber(w.features.peak_deceleration_mps2),
      displayNumber(w.reported_fatigue, 1),
      displayNumber(w.predicted_fatigue, 1),
    ]);
  if (!history.windows.length)
    emptyRow(windows, 6, "Saved measurements and answers appear here.");
  const models = $("modelRows");
  models.replaceChildren();
  for (const m of history.models)
    addRow(models, [
      m.version.slice(0, 8),
      m.metadata.training_rows,
      m.metadata.training_session_ids.length,
      displayNumber(m.metadata.mae_0_10),
      displayNumber(m.metadata.mean_baseline_mae_0_10),
      m.status,
    ]);
  if (!history.models.length)
    emptyRow(
      models,
      6,
      "Complete enough labeled sessions to evaluate a personal model.",
    );
  return history;
}
$("refreshHistory").onclick = () => action(refreshHistory);
async function finishHistorySession(session) {
  if (state.active && state.active.id !== session.session_id)
    throw Error(
      "Finish the current session before closing another saved session.",
    );
  const p = profile();
  if (state.source === "measured") await ensureMeasuredProfile(p);
  const finished = await api(
    state.source === "demonstration"
      ? "/lab/sessions/finish"
      : "/session/finish",
    state.source === "demonstration"
      ? { player_id: p.player_id, session_id: session.session_id }
      : { session_id: session.session_id, completed: true },
  );
  if (state.active?.id === session.session_id) state.active = null;
  const job = await pollJob(finished.training_job_id);
  await refreshHistory();
  if (state.source === "demonstration" || state.importedSamples)
    await refreshWindow();
  message(
    session.mode === "training"
      ? jobExplanation(job)
      : "Saved game session completed without fatigue labels.",
  );
}

async function ensureMeasuredProfile(p) {
  const previous = await api("/settings");
  if (!previous || JSON.stringify(previous.player) !== JSON.stringify(p)) {
    await api("/settings", { ...(previous ?? {}), player: p }, "PUT");
  }
}
async function begin(mode) {
  if (state.active) {
    if (state.active.mode === mode) return;
    throw Error(
      `Finish the ${state.active.mode === "training" ? "training" : "game"} session first.`,
    );
  }
  const id = $(
    mode === "training" ? "trainingSession" : "gameSession",
  ).value.trim();
  if (!id) throw Error("Enter a unique session ID.");
  const player = profile();
  if (state.source === "measured") {
    await ensureMeasuredProfile(player);
    await api("/session/start", { session_id: id, mode });
  }
  state.active = {
    id,
    mode,
    player,
    offset: 0,
    saved: 0,
    source: state.source,
  };
  $(mode === "training" ? "trainingNote" : "gameNote").textContent =
    mode === "training"
      ? `Session ${id} started. Save a window with its fatigue answer.`
      : `Game session ${id} started; no answer is needed.`;
}
function activeProfile() {
  if (JSON.stringify(profile()) !== JSON.stringify(state.active.player))
    throw Error(
      "The player profile changed. Finish this session before saving a changed profile.",
    );
}
async function saveTraining() {
  const answer = $("fatigueAnswer").value;
  if (
    answer === "" ||
    !Number.isFinite(Number(answer)) ||
    Number(answer) < 0 ||
    Number(answer) > 10
  )
    throw Error("Enter a fatigue answer between 0 and 10.");
  if (state.source === "measured" && !$("confirmedAnswer").checked)
    throw Error(
      "Confirm this is the player’s answer for the imported measurement window.",
    );
  await begin("training");
  activeProfile();
  const body = requestWindow();
  let response;
  if (state.source === "demonstration") {
    response = await api("/lab/windows", {
      ...body,
      session_id: state.active.id,
      mode: "training",
      timestamp_offset_s: state.active.offset,
      fatigue_0_10: Number(answer),
    });
    renderWindow(response);
  } else {
    const last = body.samples.at(-1);
    const measured = await api("/analyze", {
      player_id: body.player.player_id,
      session_id: state.active.id,
      source: "sensor",
      samples: body.samples,
    });
    await api("/reports", {
      player_id: body.player.player_id,
      session_id: state.active.id,
      sample_end_timestamp_s: last.timestamp_s,
      fatigue_0_10: Number(answer),
    });
    await refreshWindow();
  }
  state.active.offset += 40;
  state.active.saved++;
  $("trainingNote").textContent =
    `${state.active.saved} window(s) and fatigue answer(s) saved in ${state.active.id}. Change the example and answer, then save another.`;
  await refreshHistory();
  message(
    `Saved this sensor window with fatigue ${Number(answer).toFixed(1)}/10 as a separate training target.`,
  );
}
async function pollJob(identifier, source = state.source) {
  if (!identifier) return null;
  for (let attempt = 0; attempt < 150; attempt++) {
    const job = await api(
      source === "demonstration"
        ? `/lab/jobs/${identifier}`
        : `/ai/training-jobs/${identifier}`,
    );
    $("learningStatus").textContent = jobExplanation(job);
    if (!["queued", "running"].includes(job.status)) return job;
    await sleep(200);
  }
  throw Error(
    "Training is still running. Use Refresh progress to check the saved job.",
  );
}
async function finishActive(mode) {
  if (!state.active || state.active.mode !== mode)
    throw Error(
      `No ${mode === "training" ? "training" : "game"} session is active.`,
    );
  if (state.active.saved === 0) {
    state.active = null;
    message("Empty session closed. No training data were created.");
    return;
  }
  const session = state.active;
  const response = await api(
    state.source === "demonstration"
      ? "/lab/sessions/finish"
      : "/session/finish",
    state.source === "demonstration"
      ? { player_id: session.player.player_id, session_id: session.id }
      : { session_id: session.id, completed: true },
  );
  state.active = null;
  const job = await pollJob(response.training_job_id);
  await refreshHistory();
  await refreshWindow();
  $(mode === "training" ? "trainingSession" : "gameSession").value = uid(
    mode === "training" ? "train" : "game",
  );
  $(mode === "training" ? "trainingNote" : "gameNote").textContent =
    mode === "training"
      ? `Session completed. ${jobExplanation(job)}`
      : "Game completed. Predictions were stored without creating fatigue labels.";
  message(
    mode === "training"
      ? jobExplanation(job)
      : "Game session finished. No answers were required and no predictions became labels.",
  );
}
$("startTraining").onclick = () =>
  action(async () => {
    await begin("training");
    message(`Training session ${state.active.id} started.`);
  });
$("saveTraining").onclick = () => action(saveTraining);
$("finishTraining").onclick = () => action(() => finishActive("training"));
$("saveGame").onclick = () =>
  action(async () => {
    await begin("inference");
    activeProfile();
    const body = requestWindow();
    if (state.source === "demonstration") {
      renderWindow(
        await api("/lab/windows", {
          ...body,
          session_id: state.active.id,
          mode: "inference",
          timestamp_offset_s: state.active.offset,
        }),
      );
    } else {
      await api("/analyze", {
        player_id: body.player.player_id,
        session_id: state.active.id,
        source: "sensor",
        samples: body.samples,
      });
      await refreshWindow();
    }
    state.active.saved++;
    state.active.offset += 40;
    $("gameNote").textContent =
      `${state.active.saved} game window(s) saved in ${state.active.id}.`;
    await refreshHistory();
    message(
      "Game window and prediction saved. The reported fatigue field stays empty.",
    );
  });
$("finishGame").onclick = () => action(() => finishActive("inference"));
async function seedSessions(count) {
  if (state.source !== "demonstration")
    throw Error(
      "Example sessions belong only in the manual demonstration workspace.",
    );
  if (state.active)
    throw Error("Finish the active manual session before loading examples.");
  const p = profile();
  const seed = Math.floor(Math.random() * 4294967296);
  const firstSession = state.history?.completed_training_sessions ?? 0;
  const base = uid("example");
  for (let i = 0; i < count; i++) {
    const { scenarios } = await api(`/lab/scenarios?seed=${seed}&session_index=${firstSession+i}`);
    const id = `${base}-${i + 1}`;
    for (let w = 0; w < scenarios.length; w++) {
      const { fatigue_0_10, ...parameters } = scenarios[w];
      $("seedProgress").textContent =
        `Session ${i + 1}/${count} · saving window ${w + 1}/${scenarios.length}`;
      await api("/lab/windows", {
        player: p,
        controls: {
          ...parameters,
          target_speed_kmh: parameters.target_speed_kmh + i * 0.05,
        },
        session_id: id,
        mode: "training",
        timestamp_offset_s: w * 40,
        fatigue_0_10,
      });
    }
    const finished = await api("/lab/sessions/finish", {
      player_id: p.player_id,
      session_id: id,
    });
    const job = await pollJob(finished.training_job_id, "demonstration");
    await refreshHistory();
    $("seedProgress").textContent =
      `Session ${i + 1}/${count} completed · ${jobExplanation(job)}`;
  }
  await refreshWindow();
  message(
    `${count} fictional session(s) saved with varied prior distance (0–10 km). These distance/fatigue examples are hypothetical, not real recovery evidence.`,
  );
}
$("quickExamples").onclick = () => action(() => seedSessions(4));
$("seedExamples").onclick = () => action(() => seedSessions(4));
$("extraSession").onclick = () => action(() => seedSessions(1));
async function switchSource(source) {
  if (state.active) {
    $("dataSource").value = state.source;
    throw Error("Finish the active session before switching data workspace.");
  }
  state.profiles[state.source] = profile();
  state.source = source;
  const savedProfile = state.profiles[source];
  state.last = null;
  state.pinned = null;
  state.customSamples = null;
  state.rawDirty = false;
  state.importedSamples = null;
  $("manualEditor").hidden = source === "measured";
  $("measuredEditor").hidden = source !== "measured";
  $("examplePanel").hidden = source === "measured";
  $("quickExamples").hidden = source === "measured";
  $("reportConfirmation").hidden = source !== "measured";
  $("workspaceBadge").textContent =
    source === "demonstration"
      ? "DEMONSTRATION DATA"
      : "MEASURED DATA WORKSPACE";
  $("workspaceBadge").classList.toggle("measured", source === "measured");
  $("workspaceNote").textContent =
    source === "demonstration"
      ? "Editable examples, hypothetical answers and models stay in a separate demo database."
      : "Import actual sensor recordings. Manual edits must be made in a separate demonstration copy.";
  $("answerLabel").textContent =
    source === "demonstration"
      ? "Hypothetical fatigue answer"
      : "Player-reported fatigue for this window";
  $("saveTraining").textContent =
    source === "demonstration"
      ? "Save window + answer"
      : "Save measured window + answer";
  $("rawHint").textContent =
    source === "demonstration"
      ? "Edit actual sample values in the demo workspace, or use the controls above."
      : "Imported samples are read-only here. Make a demo copy to edit them.";
  $("rawSamples").value = "";
  $("predictionValue").textContent = "—";
  $("predictionClass").textContent = "Model needed";
  $("predictionMeter").value = 0;
  $("windowMetrics").replaceChildren();
  $("featureValues").textContent = "No current window.";
  $("modelInputNote").textContent = "";
  $("comparison").hidden = true;
  $("liveEquation").textContent = "No prediction in this workspace yet.";
  $("treeTrace").textContent = "Waiting for a model and sensor window.";
  $("inputNotice").textContent = "";
  $("updateStatus").textContent = "Waiting for a new sensor window.";
  if (source === "measured") {
    const settings = await api("/settings");
    const chosen = savedProfile ?? settings?.player;
    if (chosen) {
      $("playerId").value = chosen.player_id;
      $("height").value = chosen.height_cm;
      $("weight").value = chosen.weight_kg;
    }
    $("fatigueAnswer").value = "";
    $("confirmedAnswer").checked = false;
    message(
      "Measured workspace selected. Import actual sensor JSON; manual demonstration records remain separate.",
    );
  } else {
    if (savedProfile) {
      $("playerId").value = savedProfile.player_id;
      $("height").value = savedProfile.height_cm;
      $("weight").value = savedProfile.weight_kg;
    }
    $("fatigueAnswer").value = "5";
    $("fatigueSlider").value = "5";
    message(
      "Manual demonstration workspace selected. These values and labels are hypothetical.",
    );
    await refreshWindow();
  }
  await refreshHistory();
  syncControls();
}
$("dataSource").onchange = () =>
  action(() => switchSource($("dataSource").value));
$("sensorFile").onchange = () =>
  action(async () => {
    const file = $("sensorFile").files[0];
    if (!file) return;
    const data = JSON.parse(await file.text());
    if (data.source === "synthetic" || data.data_origin === "demonstration")
      throw Error(
        "This file is marked as a demonstration. Use it in the demo workspace, not as measured training data.",
      );
    if (
      data.player_id != null &&
      String(data.player_id) !== profile().player_id
    )
      throw Error(
        "The file player ID differs from the selected player. Select the correct player first.",
      );
    const samples = Array.isArray(data) ? data : data.samples;
    if (!Array.isArray(samples))
      throw Error("The JSON must contain a samples array.");
    state.importedSamples = samples;
    $("fileName").textContent =
      `${file.name} · ${samples.length} samples imported. Confirm units and source before labeling.`;
    await refreshWindow();
    message(
      "Sensor window imported. Start a training session to attach the player’s answer, or predict without an answer.",
    );
  });
$("copyToDemo").onclick = () =>
  action(async () => {
    const samples = state.importedSamples;
    if (!samples) throw Error("Import a recording first.");
    if (state.active) throw Error("Finish the active session first.");
    $("dataSource").value = "demonstration";
    await switchSource("demonstration");
    state.customSamples = structuredClone(samples);
    await refreshWindow();
    message(
      "A separate demonstration copy is ready to edit. The measured file was not changed.",
    );
  });
$("rawSamples").addEventListener("input", () => {
  if (state.source === "demonstration") {
    state.rawDirty = true;
    $("rawHint").textContent =
      "Using edited JSON values. The sensor controls are ignored until you edit a control again.";
    schedulePreview();
  }
});
$("applyJson").onclick = () =>
  action(async () => {
    if (state.source !== "demonstration")
      throw Error("Make a demonstration copy to edit imported samples.");
    const samples = JSON.parse($("rawSamples").value);
    if (!Array.isArray(samples)) throw Error("Enter a JSON sample array.");
    state.customSamples = samples;
    state.rawDirty = false;
    await refreshWindow();
    message("Edited sample values applied to the demonstration.");
  });
$("downloadSamples").onclick = () => {
  if (!state.last) return;
  const file = {
    data_origin: state.source,
    player_id: profile().player_id,
    source: state.source === "demonstration" ? "synthetic" : "sensor",
    samples: state.last.samples,
  };
  const link = document.createElement("a");
  link.href = URL.createObjectURL(
    new Blob([JSON.stringify(file, null, 2)], { type: "application/json" }),
  );
  link.download = `${state.source}-window.json`;
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
};
$("trainingSession").value = uid("train");
$("gameSession").value = uid("game");
(async () => {
  try {
    const health = await api("/health");
    $("connection").textContent = health.ai_database_enabled
      ? "AI service connected"
      : "AI service · database unavailable";
    await refreshHistory();
    await refreshWindow();
  } catch (error) {
    $("connection").textContent = "Service needs attention";
    message(error.message, true);
  } finally {
    syncControls();
  }
})();
