"""Browser test using temporary databases and the installed Chrome browser.

Run: .venv/bin/python scripts/test_learning_console.py
Requires the optional browser extra. No fixture data enters project databases.
"""

import json
import os
import shutil
import socket
import subprocess
import tempfile
import time
from pathlib import Path

import httpx
from playwright.sync_api import expect, sync_playwright


def main():
    root = Path(__file__).resolve().parents[1]
    chrome = shutil.which("google-chrome") or shutil.which("chromium")
    if not chrome:
        raise SystemExit(
            "Install Chrome/Chromium or configure a browser before running this test."
        )
    with tempfile.TemporaryDirectory(prefix="tacticaltrack-ui-test-") as folder:
        base = Path(folder)
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        env = {
            **os.environ,
            "TACTICALTRACK_DATABASE_URL": f"sqlite:///{base}/measured.sqlite3",
            "TACTICALTRACK_DEMO_DATABASE_URL": f"sqlite:///{base}/demo.sqlite3",
            "TACTICALTRACK_PERSONAL_MODELS_ROOT": str(base / "personal-models"),
            "TACTICALTRACK_DEMO_MODELS_ROOT": str(base / "demo-models"),
            "TACTICALTRACK_SETTINGS": str(base / "settings.json"),
            "TACTICALTRACK_MODEL": str(base / "missing.joblib"),
            "TACTICALTRACK_PUBLIC_MODEL": str(base / "missing-public.joblib"),
        }
        server = subprocess.Popen(
            [
                str(root / ".venv/bin/python"),
                "-m",
                "uvicorn",
                "tacticaltrack.api:app",
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
            ],
            cwd=root,
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            address = f"http://127.0.0.1:{port}"
            for _ in range(100):
                if server.poll() is not None:
                    raise RuntimeError(server.stderr.read())
                try:
                    if httpx.get(address + "/health").status_code == 200:
                        break
                except httpx.ConnectError:
                    pass
                time.sleep(0.1)
            else:
                raise RuntimeError("Temporary AI service did not start.")
            httpx.put(
                address + "/settings",
                json={"player": {"player_id": "8", "height_cm": 175, "weight_kg": 70}},
            ).raise_for_status()
            with sync_playwright() as p:
                browser = p.chromium.launch(executable_path=chrome, headless=True)
                page = browser.new_page(
                    viewport={"width": 1440, "height": 1100}, reduced_motion="reduce"
                )
                errors = []
                page.on("pageerror", lambda error: errors.append(str(error)))
                page.goto(address)
                expect(page.locator("#connection")).to_have_text("AI service connected")
                expect(page.locator("#windowMetrics .metric")).to_have_count(6)
                page.locator("#quickExamples").click()
                expect(page.locator("#modelState")).to_have_text(
                    "Active", timeout=45000
                )
                expect(page.locator("#seedExamples")).to_be_enabled(timeout=45000)
                expect(page.locator("#sessionCount")).to_contain_text("4 / 4")
                expect(page.locator("#labelCount")).to_contain_text("24 / 20")
                with page.expect_response(
                    lambda r: (
                        r.url.endswith("/lab/preview") and r.request.method == "POST"
                    )
                ) as response:
                    page.locator("#lowPreset").click()
                low_response = response.value.json()
                low = low_response["prediction_0_10"]
                expect(page.locator("#predictionValue")).to_have_text(f"{low:.3f}")
                page.locator("#pinPrediction").click()
                with page.expect_response(
                    lambda r: (
                        r.url.endswith("/lab/preview") and r.request.method == "POST"
                    )
                ) as response:
                    page.locator("#highPreset").click()
                high = response.value.json()["prediction_0_10"]
                assert high - low > 3, (low, high)
                expect(page.locator("#comparison")).to_contain_text("Same model")
                # A fatigue answer is a training target, not a predictor input.
                page.locator("#fatigueAnswer").fill("9")
                expect(page.locator("#answerHelp")).to_contain_text("not learned yet")
                expect(page.locator("#updateStatus")).to_contain_text(
                    "Training answer changed"
                )
                page.locator("#predictButton").click()
                expect(page.locator("#predictButton")).to_be_enabled()
                expect(page.locator("#predictionValue")).to_have_text(f"{high:.3f}")
                # A physically capped target must explain why changing speed
                # alone leaves both generated movement and prediction unchanged.
                for field, value in [
                    ("acceleration", "0.3"),
                    ("braking", "0.4"),
                    ("cycles", "6"),
                    ("speed", "18"),
                ]:
                    with page.expect_response(
                        lambda r: (
                            r.url.endswith("/lab/preview")
                            and r.request.method == "POST"
                        )
                    ) as capped_response:
                        page.locator("#" + field).fill(value)
                capped = capped_response.value.json()
                with page.expect_response(
                    lambda r: (
                        r.url.endswith("/lab/preview") and r.request.method == "POST"
                    )
                ) as response:
                    page.locator("#speed").fill("30")
                assert (
                    response.value.json()["input_fingerprint"]
                    == capped["input_fingerprint"]
                )
                expect(page.locator("#controlFeedback")).to_contain_text(
                    "Speed is capped"
                )
                expect(page.locator("#predictionValue")).to_have_text(
                    f"{capped['prediction_0_10']:.3f}"
                )
                # Invalid edits must not masquerade as an unchanged estimate.
                with page.expect_response(
                    lambda r: (
                        r.url.endswith("/lab/preview") and r.request.method == "POST"
                    )
                ) as response:
                    page.locator("#speed").fill("99")
                assert response.value.status == 422
                expect(page.locator("#predictionValue")).to_have_text("—")
                with page.expect_response(
                    lambda r: (
                        r.url.endswith("/lab/preview") and r.request.method == "POST"
                    )
                ):
                    page.locator("#highPreset").click()
                expect(page.locator("#predictionValue")).to_have_text(f"{high:.3f}")
                # Valid raw JSON edits apply without clicking an extra Apply button.
                page.get_by_text("Sample values / advanced JSON", exact=True).click()
                with page.expect_response(
                    lambda r: (
                        r.url.endswith("/lab/preview") and r.request.method == "POST"
                    )
                ) as response:
                    page.locator("#rawSamples").fill(
                        json.dumps(low_response["samples"])
                    )
                raw_response = response.value.json()
                expect(page.locator("#predictionValue")).to_have_text(f"{low:.3f}")
                assert raw_response["prediction_0_10"] == low
                assert "samples" in response.value.request.post_data_json
                assert "controls" not in response.value.request.post_data_json
                # The serving recipe averages bounded RF and Linear SVR
                # outputs; a forest-only tree mean is no longer the estimate.
                calculation = raw_response["calculation"]
                ensemble = calculation["base_ensemble_explanation"]
                assert [c["weight"] for c in ensemble["components"]] == [0.5, 0.5]
                assert ensemble["components"][0]["n_estimators"] == 250
                components = ensemble["component_predictions_0_10"]
                assert all(0 <= value <= 10 for value in components.values())
                blended = (
                    0.5 * components["random_forest"] + 0.5 * components["linear_svr"]
                )
                assert abs(blended - ensemble["base_prediction"]) < 1e-9
                expected_prediction = min(
                    10, max(0, blended + calculation["player_correction"])
                )
                assert abs(expected_prediction - low) < 1e-9
                expect(page.locator("#liveEquation")).to_contain_text("0.5 × RF")
                expect(page.locator("#liveEquation")).to_contain_text("Linear SVR")
                # Changing only speed also changes the learned estimate over a meaningful range.
                with page.expect_response(
                    lambda r: (
                        r.url.endswith("/lab/preview") and r.request.method == "POST"
                    )
                ):
                    page.locator("#lowPreset").click()
                with page.expect_response(
                    lambda r: (
                        r.url.endswith("/lab/preview") and r.request.method == "POST"
                    )
                ) as response:
                    page.locator("#speed").fill("18")
                single_edit = response.value.json()["prediction_0_10"]
                assert abs(single_edit - low) > 0.2
                expect(page.locator("#predictionValue")).to_have_text(
                    f"{single_edit:.3f}"
                )
                page.get_by_text("Sample values / advanced JSON", exact=True).click()
                version_before = page.locator("#modelVersion").inner_text()
                page.locator("#extraSession").click()
                expect(page.locator("#sessionCount")).to_contain_text(
                    "5 / 4", timeout=45000
                )
                expect(page.locator("#extraSession")).to_be_enabled(timeout=45000)
                assert page.locator("#modelVersion").inner_text() != version_before
                expect(page.locator("#labelCount")).to_contain_text("30 / 20")
                # Exercise the actual manual labeling controls as well as examples.
                page.locator("#startTraining").click()
                expect(page.locator("#startTraining")).to_be_enabled()
                page.locator("#saveTraining").click()
                expect(page.locator("#saveTraining")).to_be_enabled()
                expect(page.locator("#labelCount")).to_contain_text("31 / 20")
                old_session = page.locator("#trainingSession").input_value()
                active_version = page.locator("#modelVersion").inner_text()
                page.locator("#restartTraining").click()
                expect(page.locator("#restartTraining")).to_be_enabled()
                assert page.locator("#trainingSession").input_value() != old_session
                expect(page.locator("#fatigueAnswer")).to_have_value("")
                expect(page.locator("#trainingNote")).to_contain_text("0 saved windows")
                assert page.locator("#modelVersion").inner_text() == active_version
                lab = httpx.get(address + "/lab/players/7").json()
                assert (
                    next(
                        row
                        for row in lab["sessions"]
                        if row["session_id"] == old_session
                    )["status"]
                    == "abandoned"
                )
                assert lab["eligible_labeled_windows"] == 30
                page.locator("#fatigueAnswer").fill("7")
                page.locator("#saveTraining").click()
                expect(page.locator("#saveTraining")).to_be_enabled()
                expect(page.locator("#labelCount")).to_contain_text("32 / 20")
                page.reload()
                expect(page.locator("#labelCount")).to_contain_text("32 / 20")
                page.locator("#sessionRows button").first.click()
                expect(page.locator("#refreshHistory")).to_be_enabled(timeout=30000)
                expect(page.locator("#sessionRows button")).to_have_count(0)
                page.get_by_text("Record a game window", exact=True).click()
                with page.expect_response(
                    lambda r: (
                        r.url.endswith("/lab/windows") and r.request.method == "POST"
                    )
                ) as response:
                    page.locator("#saveGame").click()
                body = response.value.request.post_data_json
                assert body["mode"] == "inference" and "fatigue_0_10" not in body
                expect(page.locator("#saveGame")).to_be_enabled()
                expect(page.locator("#labelCount")).to_contain_text("32 / 20")
                page.locator("#finishGame").click()
                expect(page.locator("#finishGame")).to_be_enabled()
                page.locator("#dataSource").select_option("measured")
                expect(page.locator("#sessionCount")).to_contain_text("0 / 4")
                expect(page.locator("#manualEditor")).to_be_hidden()
                expect(page.locator("#playerId")).to_have_value("8")
                assert (
                    httpx.get(address + "/ai/players/7/history").json()["saved_windows"]
                    == 0
                )
                page.locator("#dataSource").select_option("demonstration")
                expect(page.locator("#modelState")).to_have_text("Active")
                expect(page.locator("#playerId")).to_have_value("7")
                expect(page.locator("#dataSource")).to_be_enabled()
                with page.expect_response(
                    lambda r: (
                        r.url.endswith("/lab/preview") and r.request.method == "POST"
                    )
                ):
                    page.locator("#lowPreset").click()
                page.locator("#pinPrediction").click()
                with page.expect_response(
                    lambda r: (
                        r.url.endswith("/lab/preview") and r.request.method == "POST"
                    )
                ):
                    page.locator("#highPreset").click()
                # Exercise the new read-only controls, not just the older RF demo.
                page.locator("#runAllChecks").click()
                expect(page.locator("#checkStatus")).to_contain_text(
                    "PASSED", timeout=60000
                )
                expect(page.locator("#runAllChecks")).to_be_enabled()
                assert page.locator("#checkCandidateRows tr").count() >= 2
                assert (
                    httpx.get(address + "/ai/players/7/history").json()["saved_windows"]
                    == 0
                )

                expected = {
                    "drift": "below_position_target",
                    "aligned": "observed_target_met",
                    "boundary": "boundary_uncertainty",
                    "bad_gps": "insufficient_position_data",
                    "forward": "recorded_runs_below_target",
                    "recovery": "recorded_runs_below_target",
                    "phase_history": "below_position_target",
                }
                for scenario, status in expected.items():
                    page.locator("#testScenario").select_option(scenario)
                    page.locator("#loadTestScenario").click()
                    expect(page.locator("#inspectAiTop")).to_be_enabled()
                    with page.expect_response(
                        lambda r: r.url.endswith("/lab/inspect")
                    ) as response:
                        page.locator("#inspectAiTop").click()
                    result = response.value.json()
                    assert result["simulation_only"] and not result["saved"]
                    assert (
                        result["tactical_advice"]["goal_evaluations"][0]["status"]
                        == status
                    ), result
                    expect(page.locator("#testGoalRows")).to_contain_text(status)
                    expect(page.locator("#inspectAiTop")).to_be_enabled()
                    if scenario == "phase_history":
                        assert not result["tactical_advice"]["goal_evaluations"][0][
                            "actionable_in_current_phase"
                        ]

                page.locator("#testFatigueMode").select_option("manual_simulation")
                page.locator("#testFatigue").fill("9")
                with page.expect_response(
                    lambda r: r.url.endswith("/lab/inspect")
                ) as response:
                    page.locator("#inspectAi").click()
                assert (
                    response.value.json()["tactical_advice"]["status"]
                    == "load_review_first"
                )
                expect(page.locator("#testSummary")).to_contain_text(
                    "load_review_first"
                )
                expect(page.locator("#inspectAi")).to_be_enabled()

                # A full recording exercises history; the test server deliberately
                # lacks a public model, so that branch must say unavailable.
                page.locator("#testScenario").select_option("full_session")
                page.locator("#loadTestScenario").click()
                expect(page.locator("#inspectAi")).to_be_enabled()
                with page.expect_response(
                    lambda r: r.url.endswith("/lab/inspect")
                ) as response:
                    page.locator("#inspectAi").click()
                assert response.value.json()["features"]["history_observed_s"] == 600
                assert (
                    response.value.json()["public_session_model"]["status"]
                    == "unavailable"
                )
                expect(page.locator("#inspectAi")).to_be_enabled()
                with page.expect_download() as download:
                    page.locator("#downloadTestResult").click()
                assert download.value.suggested_filename == "ai-test-result.json"
                assert (
                    httpx.get(address + "/ai/players/7/history").json()["saved_windows"]
                    == 0
                )
                page.screenshot(
                    path="/tmp/tacticaltrack-learning-lab.png", full_page=True
                )
                page.set_viewport_size({"width": 390, "height": 844})
                page.screenshot(
                    path="/tmp/tacticaltrack-learning-lab-mobile.png", full_page=True
                )
                if not page.evaluate(
                    "document.documentElement.scrollWidth <= window.innerWidth"
                ):
                    print(
                        page.evaluate(
                            'Array.from(document.querySelectorAll("body *")).filter(e=>e.getBoundingClientRect().right>innerWidth+1).map(e=>({tag:e.tagName,id:e.id,class:e.className,width:e.getBoundingClientRect().width})).slice(0,20)'
                        )
                    )
                    raise AssertionError("Mobile page overflows horizontally")
                assert not errors, errors
                browser.close()
                print(
                    json.dumps(
                        {
                            "browser_flow": "PASS",
                            "low_input_prediction": round(low, 2),
                            "high_input_prediction": round(high, 2),
                            "cumulative_model_update": True,
                            "game_request_contains_answer": False,
                            "measured_database_untouched": True,
                            "mobile_layout": "PASS",
                            "manual_json_auto_applies": True,
                            "single_speed_edit_changes_prediction": True,
                            "session_restart_preserves_experience": True,
                            "isolated_algorithm_checks": "PASS",
                            "tactical_scenarios": list(expected),
                            "fatigue_override": "PASS",
                            "complete_recording_history": "PASS",
                            "test_result_download": "PASS",
                            "screenshots": [
                                "/tmp/tacticaltrack-learning-lab.png",
                                "/tmp/tacticaltrack-learning-lab-mobile.png",
                            ],
                        },
                        indent=2,
                    )
                )
        finally:
            server.terminate()
            try:
                server.communicate(timeout=10)
            except subprocess.TimeoutExpired:
                server.kill()
                server.communicate()


if __name__ == "__main__":
    main()
