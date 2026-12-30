"""Cumulative supervised learning for each player, without labels at inference."""

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from pickle import UnpicklingError
from threading import RLock
from uuid import uuid4

import joblib
import numpy as np
import pandas as pd

from tacticaltrack.ai_store import utc_now
from tacticaltrack.fatigue_models import (
    CONTEXT_FEATURES,
    LEARNING_VERSION,
    RECENT_BLEND,
    RF_SVR_BLEND,
    RandomForestSVRBlend,
    feature_columns,
    fit_candidate,
    known_before,
    metrics,
    select_candidate,
    session_weights,
    validate_public_artifact,
)
from tacticaltrack.hardware import (
    ALL_HARDWARE_FEATURES,
    HARDWARE_FEATURE_VERSION,
    PERSONAL_WORKLOAD_FEATURE_VERSION,
    PERSONAL_WORKLOAD_FEATURES,
    SPRINT_BAND_SPEED_MPS,
)
from tacticaltrack.numerics import bounded_report_predictions
from tacticaltrack.recovery import (
    LOW_ACTIVITY_SPEED_MPS,
    RECOVERY_FEATURE_VERSION,
    RECOVERY_FEATURES,
    RECOVERY_HORIZONS_S,
    STATIONARY_SPEED_MPS,
)
from tacticaltrack.uncertainty import calibration_from_saved_reports

CONTINUOUS_RF = "personal_rf_continuous"
CONTINUOUS_BLEND = "personal_rf_svr_50_50_continuous"
CONTINUOUS_RECENT = "personal_rf_svr_recent_v1"
CONTINUOUS_ADAPTIVE = "personal_rf_svr_adaptive_v2"
CONTINUOUS_POLICIES = frozenset(
    {CONTINUOUS_RF, CONTINUOUS_BLEND, CONTINUOUS_RECENT, CONTINUOUS_ADAPTIVE}
)
EVALUATED_SELECTION = "evaluated_selection"


def continuous_algorithm(policy):
    if policy not in CONTINUOUS_POLICIES:
        raise ValueError("Not a continuous personal learning policy.")
    if policy == CONTINUOUS_ADAPTIVE:
        raise ValueError("Adaptive selection requires earlier player sessions.")
    if policy == CONTINUOUS_RECENT:
        return RECENT_BLEND
    return RF_SVR_BLEND if policy == CONTINUOUS_BLEND else "random_forest"


def continuous_selection(policy, protocol):
    algorithm = continuous_algorithm(policy)
    return {
        "selection_protocol": protocol,
        "selected_candidate": f"{algorithm}/personal/local_only",
        "available_algorithms": [algorithm],
        "shared_candidates_available": False,
        "public_transfer_candidate_available": False,
    }


def choose_recent_correction(training, columns=None):
    """Choose once on earlier sessions. Reserve the outer block for activation."""
    starts = training.groupby("session_id").session_started_at.min().sort_values()
    errors = []
    # Bound the one-time fitting cost for players with long histories.
    for session, cutoff in starts.iloc[len(starts) // 2 :].tail(64).items():
        prior = known_before(training.loc[training.session_started_at < cutoff], cutoff)
        if prior.session_id.nunique() < 3:
            continue
        check = training.loc[training.session_id == session]
        # Benchmark columns are fixed by its schema. Local optional inputs
        # must be selected anew within each chronological training fold.
        inputs = feature_columns(prior) if columns is None else columns
        if check.reindex(columns=inputs).isna().any().any():
            continue
        model = fit_candidate((RECENT_BLEND, False, False), prior, inputs, None, None)
        original = bounded_report_predictions(model.base_, check[inputs])
        corrected = np.clip(original + model.recent_offset_, 0, 10)
        truth = check.fatigue_0_10.to_numpy()
        errors.append(
            (
                float(np.abs(original - truth).mean()),
                float(np.abs(corrected - truth).mean()),
            )
        )
    original_mae, corrected_mae = (
        map(float, np.mean(errors, axis=0)) if errors else (None, None)
    )
    use_recent = len(errors) >= 6 and corrected_mae < original_mae
    return {
        "inner_sessions": len(errors),
        "inner_original_mae": original_mae,
        "inner_corrected_mae": corrected_mae,
        "algorithm": RECENT_BLEND if use_recent else RF_SVR_BLEND,
    }


class PersonalLearner:
    def __init__(
        self,
        store,
        models_root,
        *,
        public_artifact=None,
        experiment_mode=False,
        learning_policy=None,
    ):
        self.store = store
        if experiment_mode and store.data_origin != "demonstration":
            raise ValueError(
                "Algorithm experiments require an isolated demonstration database."
            )
        self.learning_policy = learning_policy or (
            EVALUATED_SELECTION if experiment_mode else CONTINUOUS_BLEND
        )
        if self.learning_policy not in {*CONTINUOUS_POLICIES, EVALUATED_SELECTION}:
            raise ValueError("Unknown personal learning policy.")
        self.full_comparison = self.learning_policy == EVALUATED_SELECTION and (
            store.data_origin == "measured" or experiment_mode
        )
        if public_artifact is not None:
            validate_public_artifact(public_artifact)
        # The API also exposes the public exertion model independently. Keep it
        # available, even though continuous personal policies never use it.
        self.public_artifact = public_artifact
        self.public_hash = (
            joblib.hash(self.public_artifact) if self.public_artifact else None
        )
        self.models_root = Path(models_root).resolve()
        self.models_root.mkdir(parents=True, exist_ok=True)
        self.executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="ai-personal-training"
        )
        self.lock = RLock()
        self.cache = {}
        self.futures = {}

    def schedule(self, player_id):
        with self.lock:
            if len(self.futures) >= 64:
                # Completed jobs/results remain in the durable store. Keep only
                # pending futures instead of retaining one object per session
                # for the lifetime of a long-running AI process.
                self.futures = {
                    key: future
                    for key, future in self.futures.items()
                    if not future.done()
                }
            identifier = self.store.queue_job(player_id)
            if identifier not in self.futures or self.futures[identifier].done():
                self.futures[identifier] = self.executor.submit(
                    self._run_job, identifier, player_id
                )
            return identifier

    def recover(self):
        with self.lock:
            for identifier, player_id in self.store.recover_jobs():
                self.futures[identifier] = self.executor.submit(
                    self._run_job, identifier, player_id
                )

    def _run_job(self, identifier, player_id):
        if not self.store.claim_job(identifier):
            return
        try:
            result = self.train_player(player_id)
            self.store.finish_job(identifier, result["status"], result)
        except Exception as error:
            # Preserve the working model and the durable job on failures.
            self.store.finish_job(
                identifier,
                "failed",
                {
                    "error_type": type(error).__name__,
                    "message": "Training failed; the active model was preserved. Inspect the AI service logs.",
                },
            )
            import logging

            logging.getLogger(__name__).exception(
                "Personal AI training failed for job %s", identifier
            )

    def active_artifact(self, player_id):
        active = self.store.active_model(player_id)
        if active is None:
            return None
        with self.lock:
            cached = self.cache.get(player_id)
            if cached and cached["metadata"]["model_version"] == active["version"]:
                return cached
            path = Path(active["artifact_path"]).resolve()
            if not path.is_relative_to(self.models_root):
                raise ValueError(
                    "Registered model is outside the configured AI model directory."
                )
            try:
                artifact = joblib.load(path)
            except (
                EOFError,
                UnpicklingError,
                KeyError,
                IndexError,
                TypeError,
                ValueError,
            ) as error:
                # Joblib can expose pickle decoding errors as KeyError/IndexError.
                # Normalize invalid artifacts at the loading boundary so sensor
                # collection can continue without a personal prediction.
                raise ValueError(
                    "Registered personal model file is invalid."
                ) from error
            if not isinstance(artifact, dict) or not isinstance(
                artifact.get("metadata"), dict
            ):
                raise ValueError("Registered personal model metadata is invalid.")
            metadata = artifact["metadata"]
            if (
                metadata.get("player_id") != player_id
                or metadata.get("model_version") != active["version"]
                or metadata.get("hardware_feature_version") != HARDWARE_FEATURE_VERSION
                or metadata.get("task") != "window_fatigue"
                or metadata.get("history_feature_version") not in (None, 1)
                or metadata.get("personal_workload_feature_version")
                not in (None, PERSONAL_WORKLOAD_FEATURE_VERSION)
                or metadata.get("recovery_feature_version")
                not in (None, RECOVERY_FEATURE_VERSION)
            ):
                raise ValueError(
                    "Registered personal model identity or feature contract is invalid."
                )
            if metadata.get("data_origin", "measured") != self.store.data_origin:
                raise ValueError(
                    "Personal model and database have different data origins."
                )
            names = metadata.get("feature_names")
            if (
                not isinstance(names, list)
                or not names
                or any(not isinstance(name, str) or not name for name in names)
                or len(set(names)) != len(names)
                or not callable(getattr(artifact.get("model"), "predict", None))
            ):
                raise ValueError(
                    "Registered personal model inputs or estimator are invalid."
                )
            self.cache[player_id] = artifact
            return artifact

    def train_player(self, player_id):
        records, own_hash = self.store.training_snapshot(player_id)
        # Avoid loading this player's rows twice, or loading any population
        # rows for the personal-only manual demonstration workflow.
        donor_records = (
            self.store.training_snapshot(exclude_player_id=player_id)[0]
            if self.full_comparison
            else []
        )
        # Pool/public changes invalidate snapshots too, but cannot turn already
        # learned target sessions into fresh evaluation data.
        fingerprint = self._snapshot_hash(own_hash, donor_records)
        sessions = list(dict.fromkeys(row["session_id"] for row in records))
        active = self.store.active_model(player_id)
        if active and active["dataset_hash"] == fingerprint:
            return {"status": "unchanged", "model_version": active["version"]}
        if (
            self.learning_policy in CONTINUOUS_POLICIES
            and active
            and active["metadata"].get("learning_policy") == self.learning_policy
        ):
            return self._continuous_update(player_id, records, fingerprint, active)
        rejected = self.store.previous_rejection(player_id, fingerprint)
        if rejected:
            return {
                "status": "rejected",
                "candidate_version": rejected,
                "active_model_preserved": active["version"] if active else None,
                "message": "This exact labeled snapshot was already evaluated; collect a new session.",
            }
        if len(records) < 20 or len(sessions) < 4:
            return {
                "status": "waiting_for_data",
                "labeled_windows": len(records),
                "sessions": len(sessions),
                "minimum_labeled_windows": 20,
                "minimum_sessions": 4,
                "message": "Collect multiple labeled training sessions; no current-fatigue model was invented.",
            }
        frame = pd.DataFrame(records)
        if frame.fatigue_0_10.nunique() < 3:
            return {
                "status": "waiting_for_data",
                "message": "Collect at least three distinct reported fatigue levels.",
            }
        previous_evaluation = self.store.latest_evaluation(player_id)
        # Changes to donors, public artifacts or libraries cannot turn an old
        # outer test into new evidence. This applies to rejected candidates too.
        previous_cutoff = (
            previous_evaluation.get(
                "evaluation_latest_session_started_at",
                previous_evaluation.get("evaluation_cutoff_utc"),
            )
            if previous_evaluation
            else None
        )
        fresh_sessions = [
            s
            for s in sessions
            if previous_cutoff is None
            or frame.loc[frame.session_id == s, "session_started_at"].min()
            > previous_cutoff
        ]
        if active:
            seen = set(active["metadata"]["training_session_ids"])
            unseen = [
                s
                for s in fresh_sessions
                if s not in seen
                and frame.loc[frame.session_id == s, "session_started_at"].min()
                > active["metadata"]["trained_at_utc"]
            ]
            # Earlier rejected sessions can become training data once a newer
            # session is available. Otherwise the learner could never adapt to
            # a changed player response after rejecting the first shifted day.
            validation_sessions = unseen[-max(1, int(np.ceil(len(unseen) * 0.25))) :]
        else:
            validation_sessions = fresh_sessions[
                -max(1, int(np.ceil(len(fresh_sessions) * 0.25))) :
            ]
        if not validation_sessions:
            return {
                "status": "waiting_for_new_session",
                "message": "Complete a new labeled session for an unseen-session comparison.",
            }
        is_validation = frame.session_id.isin(validation_sessions)
        test = frame.loc[is_validation]
        cutoff = test.session_started_at.min()
        training = known_before(frame.loc[~is_validation], cutoff)
        if training.session_id.nunique() < 3 or min(len(training), len(test)) < 5:
            return {
                "status": "waiting_for_data",
                "message": "Need three earlier completed sessions with labels known before validation and five examples in both splits.",
            }
        donors = pd.DataFrame(donor_records)
        past_donors = known_before(donors, cutoff)
        columns = feature_columns(training)
        if self.learning_policy == CONTINUOUS_ADAPTIVE:
            choice = choose_recent_correction(training)
            if choice["inner_sessions"] < 6:
                return {
                    "status": "waiting_for_data",
                    "message": "Adaptive calibration requires six earlier validation sessions.",
                }
            algorithm = choice["algorithm"]
            selected = (algorithm, False, False)
            selection = {
                **choice,
                "selection_protocol": "earlier_session_choice_then_frozen_feedback",
                "selected_candidate": f"{algorithm}/personal/local_only",
                "available_algorithms": [RF_SVR_BLEND, RECENT_BLEND],
                "shared_candidates_available": False,
                "public_transfer_candidate_available": False,
            }
        elif self.learning_policy in CONTINUOUS_POLICIES:
            # Fix the architecture before seeing this player's evaluation labels.
            # Do not switch algorithms or reweight shared trees after each answer.
            selected = (continuous_algorithm(self.learning_policy), False, False)
            selection = continuous_selection(
                self.learning_policy,
                "fixed_personal_recipe_then_prospective_feedback",
            )
        else:
            selected, selection = select_candidate(
                training, donors, self.public_artifact, measured=self.full_comparison
            )
        if test.reindex(columns=columns).isna().any().any():
            return {
                "status": "waiting_for_data",
                "message": "Validation lacks measurements required by the training feature contract.",
            }
        model = fit_candidate(
            selected, training, columns, past_donors, self.public_artifact
        )
        predicted = bounded_report_predictions(model, test[columns])
        evaluation = metrics(test.fatigue_0_10, predicted, test)
        candidate_mae = evaluation["mae_0_10"]
        mean_report = float(
            np.average(training.fatigue_0_10, weights=session_weights(training))
        )
        baseline_mae = metrics(
            test.fatigue_0_10, np.full(len(test), mean_report), test
        )["mae_0_10"]
        incumbent_mae = None
        if active:
            incumbent = self.active_artifact(player_id)
            names = incumbent["metadata"]["feature_names"]
            if test.reindex(columns=names).isna().any().any():
                return {
                    "status": "waiting_for_data",
                    "message": "New measurements lack inputs for a fair incumbent comparison.",
                }
            incumbent_mae = metrics(
                test.fatigue_0_10,
                bounded_report_predictions(incumbent["model"], test[names]),
                test,
            )["mae_0_10"]
        approved = candidate_mae < baseline_mae and (
            incumbent_mae is None or candidate_mae <= incumbent_mae + 1e-12
        )
        if selected[0] == RECENT_BLEND:
            original = bounded_report_predictions(model.base_, test[columns])
            control_mae = metrics(test.fatigue_0_10, original, test)["mae_0_10"]
            selection["uncorrected_blend_mae_0_10"] = control_mae
            approved = approved and candidate_mae < control_mae
        version = str(uuid4())
        uses_public = selected[2]
        uses_shared = selected[1]
        used_donors = donors if uses_shared else donors.iloc[:0]
        metadata = {
            "model_version": version,
            "player_id": player_id,
            "player_ids": [player_id],
            "data_origin": self.store.data_origin,
            "learning_version": LEARNING_VERSION,
            "learning_policy": self.learning_policy,
            "update_protocol": "expanding_completed_sessions_predict_score_then_refit",
            "initial_calibration_passed": approved,
            "task": "window_fatigue",
            "target": "fatigue_0_10",
            "label_definition": "player-reported current fatigue; 0=no fatigue, 10=maximum fatigue",
            "hardware_feature_version": HARDWARE_FEATURE_VERSION,
            **feature_contract_metadata(columns),
            "workload_definition": {
                "distance_units": "metres",
                "time_units": "seconds",
                "sprint_band_speed_mps": SPRINT_BAND_SPEED_MPS,
                "sprint_band_speed_kmh": SPRINT_BAND_SPEED_MPS * 3.6,
                "sprint_time_scope": "observed intervals only; gaps over two seconds excluded",
                "reported_total_distance_scope": "device cumulative distance since session start",
                "importance": "learned from fatigue labels; no fixed fatigue weights",
            },
            "feature_names": columns,
            "trained_at_utc": utc_now(),
            "dataset_hash": fingerprint,
            "beats_mean_baseline": candidate_mae < baseline_mae,
            "mae_0_10": candidate_mae,
            "mean_baseline_mae_0_10": baseline_mae,
            "evaluation_metrics": evaluation,
            "model_selection": selection,
            "incumbent_mae_on_same_unseen_sessions": incumbent_mae,
            "evaluation_train_session_ids": sessions_from(training),
            "evaluation_unseen_session_ids": validation_sessions,
            "evaluation_train_rows": len(training),
            "evaluation_test_rows": len(test),
            "evaluation_cutoff_utc": cutoff,
            "evaluation_latest_session_started_at": test.session_started_at.max(),
            "evaluation_shared_training_rows": len(past_donors) if uses_shared else 0,
            "evaluation_shared_session_keys": past_donors[["player_id", "session_id"]]
            .drop_duplicates()
            .values.tolist()
            if uses_shared
            else [],
            "training_session_ids": sessions,
            "training_rows": len(frame),
            "training_window_ids": frame.window_id.tolist(),
            "shared_training_player_ids": sorted(
                used_donors.player_id.unique().tolist()
            )
            if uses_shared
            else [],
            "shared_training_session_keys": used_donors[["player_id", "session_id"]]
            .drop_duplicates()
            .values.tolist()
            if uses_shared
            else [],
            "shared_training_rows": len(used_donors),
            "evaluation_stage": "before_refitting_approved_model_on_all_completed_labeled_sessions",
            "heldout_predictions": [
                {
                    "session_id": r.session_id,
                    "timestamp_s": float(r.sample_end_timestamp_s),
                    "reported": float(r.fatigue_0_10),
                    "predicted": float(value),
                }
                for (_, r), value in zip(test.iterrows(), predicted)
            ],
            "experimental_only": True,
            "provenance": {
                "source": "player_database_reports"
                if self.store.data_origin == "measured"
                else "demonstration_database",
                "label_source": "player"
                if self.store.data_origin == "measured"
                else "hypothetical_manual_answer",
                "public_exertion_labels_used": False,
                "public_transfer_used": uses_public,
                "public_artifact_hash": self.public_hash if uses_public else None,
                "public_model_provenance": self.public_artifact["metadata"].get(
                    "provenance"
                )
                if uses_public
                else None,
                "public_response_role": "auxiliary response only; local fatigue labels train the output"
                if uses_public
                else None,
                "public_to_window_domain_shift": uses_public,
            },
        }
        if not approved:
            self.store.save_model(
                player_id=player_id,
                version=version,
                status="rejected",
                artifact_path=None,
                dataset_hash=fingerprint,
                metadata=metadata,
            )
            return {
                "status": "rejected",
                "candidate_version": version,
                "active_model_preserved": active["version"] if active else None,
                "evaluation": metadata,
            }
        # Architecture is frozen before outer evaluation. Only approved models
        # refit on the complete current snapshot, for testing on NEXT sessions.
        model = fit_candidate(selected, frame, columns, donors, self.public_artifact)
        return self._activate(player_id, model, frame, metadata, fingerprint)

    def _snapshot_hash(self, own_hash, donor_records):
        return hashlib.sha256(
            json.dumps(
                {
                    "own": own_hash,
                    "donors": donor_records,
                    "public": self.public_hash if self.full_comparison else None,
                    "learning_version": LEARNING_VERSION,
                    "learning_policy": self.learning_policy,
                    "full_comparison": self.full_comparison,
                },
                sort_keys=True,
                allow_nan=False,
            ).encode()
        ).hexdigest()

    def upgrade_demo_player(self, player_id):
        """Explicitly rebuild a calibrated DEMO artifact from existing answers.

        This is a software/model-schema upgrade, not fresh validation. Never
        bypass the measured learner's independent-session promotion rules.
        Missing earlier activity is not reconstructed from isolated windows.
        """
        if self.store.data_origin != "demonstration" or self.learning_policy not in {
            CONTINUOUS_RF,
            CONTINUOUS_BLEND,
            CONTINUOUS_RECENT,
        }:
            raise ValueError(
                "Explicit upgrades require an isolated continuous-personal demonstration workspace."
            )
        active = self.store.active_model(player_id)
        if active is None:
            raise ValueError("Calibrate this demo player before upgrading an artifact.")
        previous = self.active_artifact(player_id)["metadata"]
        if not (
            previous.get("initial_calibration_passed")
            or previous.get("beats_mean_baseline")
        ):
            raise ValueError(
                "The previous demo model did not pass initial calibration."
            )
        records, own_hash = self.store.training_snapshot(player_id)
        fingerprint = self._snapshot_hash(own_hash, [])
        if active["dataset_hash"] == fingerprint:
            return {"status": "unchanged", "model_version": active["version"]}
        frame = pd.DataFrame(records)
        if len(frame) < 20 or frame.session_id.nunique() < 4:
            raise ValueError("Insufficient completed demo calibration data.")
        columns = feature_columns(frame)
        model = fit_candidate(
            (continuous_algorithm(self.learning_policy), False, False),
            frame,
            columns,
            pd.DataFrame(),
            None,
        )
        metadata = {
            **previous,
            "model_version": str(uuid4()),
            "trained_at_utc": utc_now(),
            "learning_version": LEARNING_VERSION,
            "learning_policy": self.learning_policy,
            "update_protocol": "expanding_completed_sessions_predict_score_then_refit",
            "initial_calibration_passed": True,
            "initial_calibration_model_version": previous.get(
                "initial_calibration_model_version", active["version"]
            ),
            "initial_calibration_metrics": previous.get(
                "initial_calibration_metrics", previous.get("evaluation_metrics")
            ),
            "dataset_hash": fingerprint,
            "feature_names": columns,
            "training_rows": len(frame),
            "training_session_ids": sessions_from(frame),
            "training_window_ids": frame.window_id.tolist(),
            "mae_0_10": None,
            "evaluation_metrics": None,
            "heldout_predictions": [],
            "evaluation_stage": "explicit_demo_schema_upgrade_no_new_validation",
            "evaluation_test_rows": 0,
            "model_selection": continuous_selection(
                self.learning_policy, "fixed_architecture_explicit_demo_upgrade"
            ),
            "upgrade": {
                "previous_model_version": active["version"],
                "new_features": sorted(set(columns) - set(previous["feature_names"])),
                "new_labels_created": 0,
                "fresh_accuracy_evidence": False,
            },
        }
        for key in (
            "beats_mean_baseline",
            "mean_baseline_mae_0_10",
            "incumbent_mae_on_same_unseen_sessions",
            "evaluation_cutoff_utc",
            "evaluation_latest_session_started_at",
        ):
            metadata.pop(key, None)
        return self._activate(player_id, model, frame, metadata, fingerprint)

    def _continuous_update(self, player_id, records, fingerprint, active):
        """Score saved pre-answer forecasts, then refit on all genuine answers.

        Calibration retains its baseline/incumbent gate. Once calibrated, a
        difficult new session is feedback, not a reason to freeze adaptation.
        No same-session refit score is presented as prospective accuracy.
        """
        frame = pd.DataFrame(records)
        previous = active["metadata"]
        seen = set(previous["training_window_ids"])
        new = frame.loc[~frame.window_id.isin(seen)]
        if new.empty:
            return {"status": "unchanged", "model_version": active["version"]}
        # A scored forecast must already have been saved with the measured
        # window, before its real answer was attached. Missing forecasts stay
        # unavailable; never reconstruct them using a newly fitted model.
        scored = new.loc[
            new.pre_feedback_prediction.notna() & new.pre_feedback_model_version.notna()
        ]
        evaluation = (
            metrics(scored.fatigue_0_10, scored.pre_feedback_prediction, scored)
            if not scored.empty
            else None
        )
        columns = feature_columns(frame)
        if self.learning_policy == CONTINUOUS_ADAPTIVE:
            algorithm = previous["model_selection"]["algorithm"]
            if algorithm not in {RF_SVR_BLEND, RECENT_BLEND}:
                raise ValueError("Invalid calibrated adaptive model.")
        else:
            algorithm = continuous_algorithm(self.learning_policy)
        model = fit_candidate(
            (algorithm, False, False),
            frame,
            columns,
            pd.DataFrame(),
            None,
        )
        metadata = {
            **previous,
            "learning_version": LEARNING_VERSION,
            "learning_policy": self.learning_policy,
            "model_version": str(uuid4()),
            "trained_at_utc": utc_now(),
            "dataset_hash": fingerprint,
            "feature_names": columns,
            "training_rows": len(frame),
            "training_session_ids": sessions_from(frame),
            "training_window_ids": frame.window_id.tolist(),
            "mae_0_10": evaluation["mae_0_10"] if evaluation else None,
            "evaluation_metrics": evaluation,
            "evaluation_stage": "saved_predictions_before_feedback_and_refit",
            "evaluation_train_session_ids": previous["training_session_ids"],
            "evaluation_unseen_session_ids": sessions_from(
                new.loc[~new.session_id.isin(previous["training_session_ids"])]
            ),
            "evaluation_train_rows": previous["training_rows"],
            "evaluation_test_rows": len(scored),
            "feedback_rows_added": len(new),
            "feedback_rows_without_pre_answer_prediction": len(new) - len(scored),
            "initial_calibration_model_version": previous.get(
                "initial_calibration_model_version", active["version"]
            ),
            "initial_calibration_metrics": previous.get(
                "initial_calibration_metrics", previous["evaluation_metrics"]
            ),
            "heldout_predictions": [
                {
                    "window_id": row.window_id,
                    "session_id": row.session_id,
                    "timestamp_s": float(row.sample_end_timestamp_s),
                    "reported": float(row.fatigue_0_10),
                    "predicted": float(row.pre_feedback_prediction),
                    "model_version": row.pre_feedback_model_version,
                    "absolute_error_0_10": abs(
                        float(row.fatigue_0_10 - row.pre_feedback_prediction)
                    ),
                }
                for row in scored.itertuples()
            ],
        }
        # These were calibration comparisons, not measurements of the updated
        # model. Preserve their meaning explicitly rather than reusing scores.
        for key in (
            "beats_mean_baseline",
            "mean_baseline_mae_0_10",
            "incumbent_mae_on_same_unseen_sessions",
            "evaluation_cutoff_utc",
            "evaluation_latest_session_started_at",
        ):
            metadata.pop(key, None)
        return self._activate(player_id, model, frame, metadata, fingerprint)

    def _activate(self, player_id, model, frame, metadata, fingerprint):
        """Validate before atomically registering an immutable player artifact."""
        columns = metadata["feature_names"]
        bounded_report_predictions(model, frame[columns])
        version = metadata["model_version"]
        metadata.update(feature_contract_metadata(columns))
        if {"reported_total_distance_m", "distance_from_speed_m"}.issubset(columns):
            prior = (
                frame.reported_total_distance_m - frame.distance_from_speed_m
            ).clip(lower=0)
            metadata["training_workload_coverage"] = {
                "prior_distance_proxy_definition": "device total minus speed-integrated current-window distance; not reconstructed activity history",
                "prior_distance_proxy_min_m": float(prior.min()),
                "prior_distance_proxy_max_m": float(prior.max()),
                "prior_distance_varied": bool(prior.max() - prior.min() > 1e-6),
                "recovery_features_available": bool(
                    metadata["recovery_feature_version"]
                ),
            }
        x = frame[columns].astype(float)
        metadata["training_feature_ranges"] = {
            c: {"min": float(x[c].min()), "max": float(x[c].max())} for c in columns
        }
        # Genuine pre-answer forecasts provide empirical error ranges. Never
        # use in-sample refit errors or hypothetical demonstration answers.
        if self.store.data_origin == "measured":
            try:
                metadata["prediction_interval_calibration"] = (
                    calibration_from_saved_reports(
                        frame, before=metadata["trained_at_utc"]
                    )
                )
            except ValueError:
                metadata["prediction_interval_calibration"] = {
                    "available": False,
                    "reason": "saved_forecast_calibration_failed_validation",
                }
        else:
            metadata["prediction_interval_calibration"] = {
                "available": False,
                "reason": "demonstration_is_not_measured_calibration",
            }
        metadata["model_feature_importance"] = (
            model.model_feature_importance_
            if hasattr(model, "model_feature_importance_")
            else dict(zip(columns, map(float, model.feature_importances_)))
        )
        base = getattr(model, "base_", model)
        if isinstance(base, RandomForestSVRBlend):
            metadata["ensemble"] = base.recipe()
            if getattr(model, "algorithm", None) == RECENT_BLEND:
                metadata["ensemble"]["recent_residual_correction"] = {
                    "session_ids": model.recent_sessions_,
                    "fraction": 0.5,
                    "offset": model.recent_offset_,
                }
        directory = self.models_root / hashlib.sha256(player_id.encode()).hexdigest()
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{version}.joblib"
        temporary = path.with_suffix(".tmp")
        joblib.dump({"model": model, "metadata": metadata}, temporary)
        temporary.replace(path)
        path.with_suffix(".metrics.json").write_text(
            json.dumps(metadata, indent=2, allow_nan=False) + "\n"
        )
        self.store.save_model(
            player_id=player_id,
            version=version,
            status="active",
            artifact_path=path,
            dataset_hash=fingerprint,
            metadata=metadata,
        )
        return {"status": "activated", "model_version": version, "evaluation": metadata}

    def wait(self, identifier, timeout=30):
        with self.lock:
            future = self.futures.get(identifier)
        if future:
            future.result(timeout=timeout)
        return self.store.job(identifier)

    def close(self):
        self.executor.shutdown(wait=True)


def sessions_from(frame):
    return frame.session_id.drop_duplicates().tolist()


def feature_contract_metadata(columns):
    """One contract for calibration, rejected candidates and continuous refits."""
    return {
        "history_feature_version": 1
        if any(c in CONTEXT_FEATURES for c in columns)
        else None,
        "personal_workload_feature_version": (
            PERSONAL_WORKLOAD_FEATURE_VERSION
            if any(c in PERSONAL_WORKLOAD_FEATURES for c in columns)
            else None
        ),
        "recovery_feature_version": (
            RECOVERY_FEATURE_VERSION
            if any(c in RECOVERY_FEATURES for c in columns)
            else None
        ),
        "excluded_unavailable_features": [
            c
            for c in [
                *ALL_HARDWARE_FEATURES,
                *PERSONAL_WORKLOAD_FEATURES,
                *CONTEXT_FEATURES,
            ]
            if c not in columns
        ],
        "recovery_definition": {
            "target": "player-reported current fatigue, including during recovery",
            "horizons_s": list(RECOVERY_HORIZONS_S),
            "stationary_speed_below_mps": STATIONARY_SPEED_MPS,
            "low_activity_speed_below_mps": LOW_ACTIVITY_SPEED_MPS,
            "memory": "squared-speed exponential features on observed time; not physiological recovery constants",
            "gaps": "over two seconds are unknown; no memory decay or rest accrual",
            "personalization": "learned from this player's genuine movement AND recovery fatigue answers",
            "game_inference": "sensor history evolves without answers; parameters update only with genuine training labels",
            "validation": "not yet validated on real within-game fatigue/recovery trajectories",
        },
    }
