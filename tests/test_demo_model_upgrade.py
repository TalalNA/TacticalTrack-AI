"""Explicit demo upgrade: existing fixture answers only, no measured promotion."""

import numpy as np
import pytest
from test_personal_learning import add_session

from tacticaltrack.ai_store import AIStore
from tacticaltrack.personal_learning import PersonalLearner


def test_explicit_upgrade_refits_legacy_demo_without_inventing_validation(
    tmp_path, monkeypatch
):
    import tacticaltrack.personal_learning as module

    store = AIStore(
        f"sqlite:///{tmp_path / 'demo.sqlite3'}", data_origin="demonstration"
    )
    learner = PersonalLearner(store, tmp_path / "models")
    try:
        for day in range(4):
            add_session(store, "7", str(day))
        with monkeypatch.context() as patch:
            patch.setattr(module, "LEARNING_VERSION", 3)
            old = learner.train_player("7")
        assert old["status"] == "activated"
        before, _ = store.training_snapshot("7")
        result = learner.upgrade_demo_player("7")
        assert result["status"] == "activated"
        metadata = result["evaluation"]
        assert metadata["learning_version"] == 6
        assert metadata["learning_policy"] == "personal_rf_svr_50_50_continuous"
        assert metadata["model_version"] != old["model_version"]
        assert metadata["mae_0_10"] is None
        assert metadata["evaluation_test_rows"] == 0
        assert metadata["upgrade"]["fresh_accuracy_evidence"] is False
        assert metadata["upgrade"]["new_labels_created"] == 0
        assert store.training_snapshot("7")[0] == before
        assert len(store.history("7")["models"]) == 2
        assert learner.train_player("7")["status"] == "unchanged"
        assert learner.upgrade_demo_player("7")["status"] == "unchanged"
        assert np.isfinite(list(metadata["model_feature_importance"].values())).all()
    finally:
        learner.close()
        store.close()


def test_explicit_upgrade_never_bypasses_measured_model_gates(tmp_path):
    store = AIStore(f"sqlite:///{tmp_path / 'measured.sqlite3'}")
    learner = PersonalLearner(store, tmp_path / "models")
    try:
        with pytest.raises(ValueError, match="demonstration"):
            learner.upgrade_demo_player("7")
        assert store.active_model("7") is None
    finally:
        learner.close()
        store.close()
