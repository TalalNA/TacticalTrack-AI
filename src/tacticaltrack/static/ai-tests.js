"use strict";
// Local AI test harness, not the product frontend. Scenario inputs are explicit
// what-if conditions. /lab/inspect never saves them; /lab/checks creates and
// removes its own fixture database. Render results as text so coach wording and
// imported JSON cannot inject page markup.
(() => {
  let lastTest = null;
  const el = (id) => document.getElementById(id);
  const value = (id) => el(id).value;
  const num = (id) => {
    if (!value(id).trim() || !Number.isFinite(Number(value(id))))
      throw Error(
        `Enter a valid number for ${el(id).labels?.[0]?.textContent ?? id}.`,
      );
    return Number(value(id));
  };
  const json = (id, fallback) =>
    value(id).trim() ? JSON.parse(value(id)) : fallback;
  const show = (id, data) => {
    el(id).textContent =
      typeof data === "string" ? data : JSON.stringify(data, null, 2);
  };
  function keepResult(result) {
    lastTest = result;
    el("downloadTestResult").disabled = false;
    show("testRaw", result);
  }
  function rows(id, data) {
    const body = el(id);
    body.replaceChildren();
    for (const cells of data) {
      const row = body.insertRow();
      for (const text of cells) row.insertCell().textContent = text ?? "—";
    }
  }
  function drawHeatmap(result, settings) {
    const canvas = el("testHeatmap"),
      ctx = canvas.getContext("2d");
    const bins = result.positioning.heatmap_seconds;
    const max = Math.max(1, ...bins.flat());
    const w = canvas.width,
      h = canvas.height;
    ctx.fillStyle = "#fff";
    ctx.fillRect(0, 0, w, h);
    bins.forEach((row, y) =>
      row.forEach((seconds, x) => {
        ctx.fillStyle = `rgba(25,100,170,${(seconds / max) * 0.85})`;
        ctx.fillRect((x * w) / 12, (y * h) / 8, w / 12, h / 8);
      }),
    );
    const a = settings.assignment;
    ctx.strokeStyle = "#087526";
    ctx.lineWidth = 3;
    ctx.strokeRect(
      (a.x_min_m / a.pitch_length_m) * w,
      (a.y_min_m / a.pitch_width_m) * h,
      ((a.x_max_m - a.x_min_m) / a.pitch_length_m) * w,
      ((a.y_max_m - a.y_min_m) / a.pitch_width_m) * h,
    );
    ctx.strokeStyle = "#555";
    ctx.lineWidth = 1;
    ctx.strokeRect(0, 0, w, h);
  }
  function inspectionBody(samples) {
    const objective = value("testObjective");
    const goal = {
      instruction_id: "test-goal",
      instruction: value("testCoachText"),
      objective,
      phase: value("testGoalPhase"),
      minimum_observation_seconds: num("testMinimumTime"),
    };
    if (["forward_runs", "recovery_runs"].includes(objective))
      Object.assign(goal, {
        minimum_runs_per_minute: num("testRunRate"),
        minimum_run_progress_m: num("testRunProgress"),
        minimum_run_speed_kmh: num("testRunSpeed"),
      });
    else goal.target_occupancy_percent = num("testOccupancy");
    const body = {
      settings: {
        player: profile(),
        assignment: {
          role: value("testRole"),
          pitch_length_m: num("testPitchLength"),
          pitch_width_m: num("testPitchWidth"),
          x_min_m: num("testXMin"),
          x_max_m: num("testXMax"),
          y_min_m: num("testYMin"),
          y_max_m: num("testYMax"),
          attack_direction: value("testAttack"),
          instructions: json("testGoalsJson", [goal]),
        },
        policy: { max_gps_accuracy_m: num("testGpsLimit") },
      },
      samples,
      feedback: {
        play_phase: value("testCurrentPhase"),
        forward_lane: value("testLane"),
        response_to_instructions: value("testResponse"),
        recovery_minutes: num("testRecovery"),
        recovery_trend: value("testRecoveryTrend"),
        pain_or_dizziness: el("testPain").checked,
        unresponsive: el("testUnresponsive").checked,
      },
      phase_segments: json("testPhaseSegments", []),
      prediction_workspace: state.source,
      fatigue_mode: value("testFatigueMode"),
      persistent_high: el("testPersistent").checked,
      recording_starts_session: el("testCompleteHistory").checked,
    };
    if (value("testRpe").trim()) body.feedback.rpe_0_10 = num("testRpe");
    if (body.fatigue_mode === "manual_simulation")
      body.simulated_fatigue_0_10 = num("testFatigue");
    return body;
  }
  function renderInspection(result, settings) {
    keepResult(result);
    const tactics = result.tactical_advice;
    show(
      "testSummary",
      `SIMULATION / READ ONLY · ${tactics.status} · ${result.positioning.valid_position_seconds.toFixed(1)} reliable position seconds · ${result.suggestions.length} suggestion(s). No data saved.`,
    );
    show("testFeatureValues", result.features);
    show("testNumbers", {
      fatigue: result.fatigue,
      public_session_model: result.public_session_model,
      history_scope: result.history_scope,
      player_context: tactics.player_context,
    });
    rows(
      "testGoalRows",
      tactics.goal_evaluations.map((g) => [
        g.instruction_id,
        g.status,
        g.detected_runs_per_minute != null
          ? `${g.detected_runs} runs (${g.detected_runs_per_minute.toFixed(2)}/min)`
          : g.possibly_in_target_percent != null
            ? `${g.definitely_in_target_percent.toFixed(1)}–${g.possibly_in_target_percent.toFixed(1)}% in target`
            : "Not enough applicable data",
        g.target_runs_per_minute != null
          ? `${g.target_runs_per_minute}/min`
          : g.target_occupancy_percent != null
            ? `${g.target_occupancy_percent}%`
            : "—",
        g.eligible_seconds.toFixed(1),
        g.actionable_in_current_phase ? "Yes" : "No",
      ]),
    );
    el("testAdvice").replaceChildren();
    for (const advice of result.suggestions) {
      const li = document.createElement("li"),
        basis = document.createElement("small");
      li.textContent = `${advice.priority}: ${advice.instruction}`;
      basis.textContent = advice.basis ?? "";
      li.append(basis);
      el("testAdvice").append(li);
    }
    if (!result.suggestions.length) {
      const li = document.createElement("li");
      li.textContent = "No actionable suggestion for these test conditions.";
      el("testAdvice").append(li);
    }
    drawHeatmap(result, settings);
    el("testResults").scrollIntoView({ block: "start" });
  }
  el("inspectAi").onclick = () =>
    action(async () => {
      show("testSummary", "Inspecting supplied test conditions…");
      try {
        let samples;
        if (value("testSampleSource") === "current")
          samples = (await refreshWindow()).samples;
        else {
          const recording = json("testRecording", null);
          samples = Array.isArray(recording) ? recording : recording?.samples;
          if (!Array.isArray(samples))
            throw Error(
              "Load a scenario/file or enter a JSON sample array first.",
            );
        }
        const body = inspectionBody(samples);
        const result = await api("/lab/inspect", body);
        renderInspection(result, body.settings);
        message(
          "Read-only AI inspection complete. Test outputs are shown below the controls.",
        );
      } catch (error) {
        show("testSummary", `Input needs correction: ${error.message}`);
        throw error;
      }
    });
  el("runAllChecks").onclick = () =>
    action(async () => {
      show(
        "checkStatus",
        "Running isolated checks, including model fitting. Please wait…",
      );
      try {
        const result = await api("/lab/checks", {});
        keepResult(result);
        const counts = (status) =>
          result.checks.filter((c) => c.status === status).length;
        show(
          "checkStatus",
          `${result.status.toUpperCase()} · ${counts("passed")} passed, ${counts("failed")} failed, ${counts("unavailable")} unavailable. All generated training data were temporary.`,
        );
        rows(
          "checkRows",
          result.checks.map((c) => [c.feature, c.status, c.summary]),
        );
        [...el("checkRows").rows].forEach((row, i) => {
          row.cells[1].className = `test-${result.checks[i].status === "passed" ? "pass" : result.checks[i].status === "failed" ? "fail" : "unavailable"}`;
        });
        const metadata = result.details.learning_evaluation ?? {};
        const selection = metadata.model_selection ?? {};
        show(
          "candidateSummary",
          `Available: ${result.details.available_algorithms.join(", ")}. Selected on inner session: ${selection.selected_candidate ?? "none"}. Outer test error: ${displayNumber(metadata.mae_0_10)} /10. These labels are hypothetical.`,
        );
        rows(
          "checkCandidateRows",
          (selection.candidate_results ?? []).map((c) => [
            c.candidate,
            c.status,
            c.status === "evaluated" ? displayNumber(c.mae_0_10, 3) : c.reason,
            c.within_one_point_fraction == null
              ? "—"
              : `${(100 * c.within_one_point_fraction).toFixed(1)}%`,
          ]),
        );
        show(
          "publicReplay",
          result.details.public_replay ?? "No public replay was requested.",
        );
        show("testNumbers", {
          sample_prediction: result.details.sample_prediction,
          update_status: result.details.update_result?.status,
        });
        message(
          "Isolated checks complete. Review passed, failed and unavailable items; real-player data were not changed.",
        );
      } catch (error) {
        show("checkStatus", `Checks could not complete: ${error.message}`);
        throw error;
      }
    });
  el("inspectAiTop").onclick = () => el("inspectAi").click();
  el("downloadTestResult").onclick = () => {
    if (!lastTest) {
      message("Run an inspection or isolated checks first.", true);
      return;
    }
    const link = document.createElement("a");
    link.href = URL.createObjectURL(
      new Blob([JSON.stringify(lastTest, null, 2)], {
        type: "application/json",
      }),
    );
    link.download = "ai-test-result.json";
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 1000);
  };
  el("testRecordingFile").onchange = () =>
    action(async () => {
      const file = el("testRecordingFile").files[0];
      if (!file) return;
      const recording = JSON.parse(await file.text());
      if (
        recording.player_id != null &&
        String(recording.player_id) !== profile().player_id
      )
        throw Error(
          "The recording player ID differs from the selected player.",
        );
      const samples = Array.isArray(recording) ? recording : recording.samples;
      if (!Array.isArray(samples))
        throw Error("The file needs a sample array or a samples property.");
      el("testRecording").value = JSON.stringify(samples, null, 2);
      el("testSampleSource").value = "recording";
      el("testCompleteHistory").checked = false;
      show(
        "scenarioExpectation",
        `${file.name}: ${samples.length} read-only test samples. Confirm whether the recording starts the session.`,
      );
    });
  el("loadTestScenario").onclick = () =>
    action(async () => {
      const scenario = value("testScenario");
      const presets = {
        testRole: "Right winger",
        testAttack: "increasing_x",
        testXMin: 40,
        testXMax: 80,
        testYMin: 0,
        testYMax: 15,
        testCoachText: "Stay in the assigned wide lane.",
        testObjective: "maintain_width",
        testGoalPhase: "any",
        testCurrentPhase: "in_possession",
        testOccupancy: 70,
        testRunRate: 2,
        testRunProgress: 8,
        testRunSpeed: 12,
        testMinimumTime: 30,
        testGpsLimit: 5,
        testFatigueMode: "unavailable",
        testFatigue: 3,
        testRpe: "",
        testResponse: "unknown",
        testRecovery: 0,
        testRecoveryTrend: "unknown",
        testLane: "unknown",
        testGoalsJson: "",
        testPhaseSegments: "",
        testPitchLength: 105,
        testPitchWidth: 68,
      };
      for (const [id, v] of Object.entries(presets)) el(id).value = v;
      for (const id of ["testPersistent", "testPain", "testUnresponsive"])
        el(id).checked = false;
      const duration = scenario === "full_session" ? 600 : 60;
      const samples = [];
      for (let t = 0; t <= duration; t++) {
        let x = 60,
          y = scenario === "aligned" || scenario === "full_session" ? 8 : 34;
        let accuracy = scenario === "bad_gps" ? 50 : 2;
        let speed = 7.2;
        if (scenario === "boundary") y = 15;
        if (scenario === "forward" || scenario === "recovery") {
          const progress = Math.min(t, 40) * 2;
          x = scenario === "forward" ? 10 + progress : 95 - progress;
          speed = t <= 40 ? 7.2 : 0;
        }
        if (scenario === "phase_history" && t > 30) y = 8;
        if (scenario === "full_session") {
          const path = (20 + t * 2) % 210;
          x = path <= 105 ? path : 210 - path;
        }
        samples.push({
          timestamp_s: t,
          speed_kmh: speed,
          total_distance_km:
            Math.min(
              t,
              scenario === "forward" || scenario === "recovery" ? 40 : duration,
            ) * 0.002,
          linear_acceleration_mps2: 0,
          x_m: x,
          y_m: y,
          gps_accuracy_m: accuracy,
        });
      }
      const notes = {
        drift:
          "Preset expectation: outside the assigned width; a correction with occupancy evidence.",
        aligned: "Preset expectation: width target met; no width correction.",
        boundary:
          "Preset expectation: boundary uncertainty; no definite positioning failure.",
        bad_gps:
          "Preset expectation: insufficient position data; no tactical verdict.",
        forward:
          "Preset expectation: one continuous forward effort. Lower the minimum run speed to 6 km/h to count this 7.2 km/h example.",
        recovery:
          "Preset expectation: one continuous backward effort. Lower the minimum run speed to 6 km/h to count this 7.2 km/h example.",
        phase_history:
          "Preset expectation: earlier in-possession drift remains visible, but advice is deferred during the current out-of-possession phase.",
        full_session:
          "Preset expectation: history features and a whole-session public exertion estimate, if the public model is loaded.",
      };
      if (["forward", "recovery"].includes(scenario)) {
        el("testObjective").value =
          scenario === "forward" ? "forward_runs" : "recovery_runs";
        el("testRunSpeed").value = "6";
        el("testCoachText").value =
          scenario === "forward"
            ? "Time forward runs with play."
            : "Recover toward the defensive shape.";
        notes[scenario] =
          "Preset expectation: one continuous effort (1/min) below the coach-selected target of 2/min. A conditional review, not proof of poor execution.";
      }
      if (scenario === "phase_history") {
        el("testGoalPhase").value = "in_possession";
        el("testCurrentPhase").value = "out_of_possession";
        el("testPhaseSegments").value = JSON.stringify([
          { start_timestamp_s: 0, phase: "in_possession" },
          { start_timestamp_s: 31, phase: "out_of_possession" },
        ]);
      }
      el("testRecording").value = JSON.stringify(samples, null, 2);
      el("testSampleSource").value = "recording";
      el("testCompleteHistory").checked = true;
      show("scenarioExpectation", notes[scenario]);
      show(
        "testSummary",
        "Scenario loaded. Click Run read-only AI inspection. Changes to the form can change the preset expectation.",
      );
    });
  (async () => {
    try {
      const capabilities = await api("/lab/capabilities");
      show(
        "checkStatus",
        `Available algorithms: ${capabilities.algorithms.join(", ")}. Public model: ${capabilities.public_model_loaded ? "loaded" : "unavailable"}. Ready to run isolated checks.`,
      );
    } catch (error) {
      show("checkStatus", error.message);
    }
  })();
})();
