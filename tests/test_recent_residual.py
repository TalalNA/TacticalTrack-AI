import pandas as pd
import pytest
from test_personal_learning import add_session, url

from tacticaltrack.ai_store import AIStore
from tacticaltrack.fatigue_models import RECENT_BLEND, RF_SVR_BLEND, fit_candidate
from tacticaltrack.personal_learning import CONTINUOUS_RECENT, PersonalLearner
from tacticaltrack.regression import predict_report_with_reliability


@pytest.mark.parametrize("algorithm", [RECENT_BLEND, RF_SVR_BLEND])
def test_single_pass_and_session_weighting(algorithm, monkeypatch):
    frame = pd.DataFrame(
        {
            "player_id": "p",
            "session_id": list("ddacbb"),
            "session_started_at": [4, 4, 1, 3, 2, 2],
            "speed": [2, 1, 2, 4, 3, 2],
            "fatigue_0_10": [9, 8, 0, 6, 3, 4],
        }
    )
    model = fit_candidate((algorithm, False, False), frame, ["speed"], None, None)
    residual = frame.fatigue_0_10 - model.base_.predict(frame[["speed"]])
    offset = 0.0
    if algorithm == RECENT_BLEND:
        offset = residual.groupby(frame.session_id).mean().loc[list("bcd")].mean() / 2
        assert model.recent_offset_ == pytest.approx(offset)
    expected = model.predict(frame[["speed"]].iloc[:1])[0]
    calls = []
    predict = model.base_.forest_.predict

    def count(x):
        calls.append(1)
        return predict(x)

    monkeypatch.setattr(model.base_.forest_, "predict", count)
    artifact = {"model": model, "metadata": {"feature_names": ["speed"]}}
    value, details = predict_report_with_reliability(artifact, {"speed": 2})
    assert calls == [1]
    assert value == expected
    assert details.get("recent_session_offset", 0) == pytest.approx(offset)


@pytest.mark.parametrize("shift", [1, -1, 2])
def test_activation_requires_improvement_over_original(tmp_path, shift):
    store = AIStore(url(tmp_path / "temp.sqlite3"))
    learner = PersonalLearner(
        store, tmp_path / "models", learning_policy=CONTINUOUS_RECENT
    )
    try:
        for i in range(4):
            add_session(store, "p", str(i), label_offset=shift if i == 3 else 0)
        result = learner.train_player("p")
        if shift != 1:
            assert result["status"] == "rejected"
            assert store.active_model("p") is None
            meta = result["evaluation"]
            control = meta["model_selection"]["uncorrected_blend_mae_0_10"]
            if shift == 2:
                assert meta["mean_baseline_mae_0_10"] <= meta["mae_0_10"] < control
            else:
                assert meta["mae_0_10"] >= control
        else:
            assert result["status"] == "activated"
            meta = learner.active_artifact("p")["metadata"]
            assert (
                meta["mae_0_10"] < meta["model_selection"]["uncorrected_blend_mae_0_10"]
            )
            add_session(store, "p", "4")
            learner.train_player("p")
            meta = learner.active_artifact("p")["metadata"]
            assert meta["ensemble"]["recent_residual_correction"]["session_ids"] == [
                "2",
                "3",
                "4",
            ]
    finally:
        learner.close()
        store.close()


def test_adaptive_choice_is_frozen_before_outer_holdout_and_refits(
    tmp_path, monkeypatch
):
    from tacticaltrack import personal_learning as learning

    store = AIStore(url(tmp_path / "adaptive.sqlite3"))
    learner = PersonalLearner(
        store, tmp_path / "models", learning_policy=learning.CONTINUOUS_ADAPTIVE
    )
    try:
        for i in range(15):
            add_session(store, "p", str(i))
        observed = []
        choose = learning.choose_recent_correction

        def track(training, columns=None):
            observed.append(set(training.session_id))
            return choose(training, columns)

        monkeypatch.setattr(learning, "choose_recent_correction", track)
        assert learner.train_player("p")["status"] == "activated"
        saved = learner.active_artifact("p")["metadata"]["model_selection"]
        assert saved["inner_sessions"] == 6
        assert saved["inner_corrected_mae"] < saved["inner_original_mae"]
        assert saved["algorithm"] == RECENT_BLEND
        add_session(store, "p", "15", label_offset=2)
        assert learner.train_player("p")["status"] == "activated"
        assert learner.active_artifact("p")["metadata"]["model_selection"] == saved
        assert observed == [{str(i) for i in range(11)}]
    finally:
        learner.close()
        store.close()
