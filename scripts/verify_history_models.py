"""Independently rescore historical AI forecasts and audit answer/donor cutoffs."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
POLICIES = (
    "baseline_50_50",
    "matched_history_baseline",
    "temporal_blend",
    "personal_baseline_residual",
    "past_error_correction",
    "shared_personal_residual",
)
METRICS = (
    "mae_scale_points_0_10",
    "rmse_scale_points_0_10",
    "within_one_scale_point_fraction",
    "bias_scale_points_0_10",
    "high_report_underestimated_over_one_scale_point_fraction",
)


def independently_score(source, predictions):
    """Session-balanced, then player-balanced; no benchmark scoring helper."""
    frame = predictions.merge(
        source[["target_native", "participant_id", "session_id"]],
        left_on="sample_id",
        right_index=True,
        validate="one_to_one",
    )
    per = []
    for _, person in frame.groupby("participant_id"):
        e = person.prediction_native.to_numpy() - person.target_native.to_numpy()
        w = 1 / person.groupby("session_id").sample_id.transform("size").to_numpy(float)
        high = person.target_native.to_numpy() > 6
        per.append(
            [
                np.average(abs(e), weights=w),
                np.average(e**2, weights=w),
                np.average(abs(e) <= 1, weights=w),
                np.average(e, weights=w),
                np.average(e[high] < -1, weights=w[high]) if high.any() else np.nan,
            ]
        )
    values = np.nanmean(per, axis=0)
    values[1] = np.sqrt(values[1])
    return dict(zip(METRICS, values, strict=True))


def audit_cutoff(source, audit, query_ids, player):
    query = source.loc[query_ids]
    cutoff = query.session_order_start.min()
    own = source.loc[audit["personal_training_ids"]]
    assert own.participant_id.eq(player).all(), "Mixed personal history"
    assert set(audit["context_training_ids"]) <= set(own.index), (
        "Unknown context history"
    )
    assert set(own.index).isdisjoint(query_ids), "Query answer enters training"
    assert own.session_order_end.max() < cutoff, "Unfinished personal session"
    assert own.report_order.max() < cutoff, "Unavailable personal answer"
    donor = source.loc[audit["donor_training_ids"]]
    assert not donor.participant_id.eq(player).any(), "Target player enters shared base"
    assert donor.split.eq("train").all(), "Reserved donor test enters shared base"
    assert donor.session_order_end.max() < cutoff, "Unfinished donor session"
    assert donor.report_order.max() < cutoff, "Unavailable donor answer"


def audit_corrections(source, predictions, query_ids, corrections, residuals):
    indexed = predictions.set_index(["policy", "sample_id"])
    q = source.loc[query_ids].sort_values(["session_order_start", "session_id"])
    sessions = list(q.groupby("session_id", sort=False))
    assert len(sessions) == len(corrections), "Missing correction provenance"
    for (session, answer), audit in zip(sessions, corrections, strict=True):
        assert str(session) == audit["session_id"]
        assert audit["prior_resolved_sessions"] == len(residuals)
        recent = residuals[-20:]
        offset = sum(recent) / (len(recent) + 10)
        assert abs(offset - audit["correction"]) < 1e-12, (
            "Correction used different history"
        )
        base = indexed.loc[
            ("baseline_50_50", answer.index.tolist()), "prediction_native"
        ].to_numpy()
        corrected = indexed.loc[
            ("past_error_correction", answer.index.tolist()), "prediction_native"
        ].to_numpy()
        np.testing.assert_allclose(
            corrected, np.clip(base + offset, 0, 10), rtol=0, atol=1e-12
        )
        residuals.append(float(np.mean(answer.target_native.to_numpy() - base)))


def verify(output, dataset):
    data = pd.read_csv(
        dataset / "observations.csv",
        dtype={"sample_id": str, "participant_id": str, "session_id": str},
    )
    data = data.loc[
        data.track_id.eq("soccermon_session_rpe") & data.benchmark_eligible
    ].copy()
    for key in ("session_order_start", "session_order_end", "report_order"):
        data[key] = pd.to_datetime(data[key], utc=True, errors="raise")
    source = data.set_index("sample_id", drop=False)
    predictions = pd.read_csv(output / "predictions.csv")
    scores = json.loads((output / "scores.json").read_text())
    assert set(predictions.policy) == set(POLICIES) | {"earlier_selected"}
    expected = set(data.loc[data.split.eq("test"), "sample_id"])
    for policy, frame in predictions.groupby("policy"):
        assert (
            not frame.sample_id.duplicated().any() and set(frame.sample_id) == expected
        )
        assert np.isfinite(frame.prediction_native).all()
        assert frame.prediction_native.between(0, 10).all()
        recomputed = independently_score(source, frame)
        for key, value in recomputed.items():
            assert abs(value - scores[policy][key]) < 1e-12, (policy, key)
    inner_checks, outer_checks, identities = 0, 0, set()
    for path in (output / "checkpoints").glob("*.json"):
        result = json.loads(path.read_text())
        player = result["participant"]
        assert player not in identities
        identities.add(player)
        personal = data.loc[data.participant_id.eq(player)]
        initial = set(personal.loc[personal.split.eq("train"), "sample_id"])
        inner = pd.DataFrame(result["inner_predictions"])
        assert not inner.duplicated(["policy", "sample_id"]).any()
        residuals = []
        validation_ids = set()
        for audit in result["inner_folds"]:
            ids = audit["validation_ids"]
            assert (
                set(ids) <= initial and set(audit["personal_training_ids"]) <= initial
            )
            assert set(ids).isdisjoint(validation_ids)
            validation_ids.update(ids)
            audit_cutoff(source, audit, ids, player)
            audit_corrections(source, inner, ids, audit["corrections"], residuals)
            inner_checks += 1
        recomputed_inner = {}
        for policy, frame in inner.groupby("policy"):
            assert set(frame.sample_id) == validation_ids
            recomputed_inner[policy] = independently_score(source, frame)
            for key in METRICS:
                assert (
                    abs(
                        recomputed_inner[policy][key]
                        - result["inner_scores"][policy][key]
                    )
                    < 1e-12
                )
        chosen = min(
            POLICIES,
            key=lambda p: (
                recomputed_inner[p][METRICS[0]],
                recomputed_inner[p][METRICS[1]],
                POLICIES.index(p),
            ),
        )
        assert chosen == result["selected_policy"], (
            "Selection disagrees with earlier scores"
        )
        rows = pd.DataFrame(result["predictions"])
        current = predictions.loc[predictions.sample_id.isin(personal.sample_id)]
        pd.testing.assert_frame_equal(
            rows.sort_values(["policy", "sample_id"]).reset_index(drop=True),
            current.sort_values(["policy", "sample_id"]).reset_index(drop=True),
            check_exact=False,
            atol=1e-12,
            rtol=0,
        )
        indexed = rows.set_index(["policy", "sample_id"])
        own_test = set(personal.loc[personal.split.eq("test"), "sample_id"])
        np.testing.assert_allclose(
            indexed.loc[("earlier_selected", sorted(own_test)), "prediction_native"],
            indexed.loc[(chosen, sorted(own_test)), "prediction_native"],
            atol=1e-12,
            rtol=0,
        )
        seen = set(initial)
        for audit in result["forecast_audits"]:
            ids = audit["forecast_ids"]
            assert set(audit["personal_training_ids"]) == seen, (
                "Incorrect expanding training history"
            )
            assert set(ids) <= own_test and set(ids).isdisjoint(seen)
            audit_cutoff(source, audit, ids, player)
            audit_corrections(source, rows, ids, audit["corrections"], residuals)
            seen.update(ids)
            outer_checks += 1
        assert seen == initial | own_test
    assert identities == set(data.participant_id)
    # Preserve the evaluated source, even when subsequent validation is hardened.
    provenance = json.loads((output / "provenance.json").read_text())
    for name, digest in provenance["hashes"].items():
        original = Path(name)
        snapshot = output / "source-snapshot" / original.name
        if original.suffix == ".py" and snapshot.exists():
            original = snapshot
        assert hashlib.sha256(original.read_bytes()).hexdigest() == digest, (
            "Experiment input changed"
        )
    per = pd.read_csv(output / "per-player.csv")
    base = per.loc[per.policy.eq("baseline_50_50")].set_index("participant_id")
    contrasts = {}
    for policy, frame in per.groupby("policy"):
        own = frame.set_index("participant_id")
        delta = own.mae_scale_points_0_10 - base.mae_scale_points_0_10
        contrasts[policy] = {
            "mae_change": float(delta.mean()),
            "players_improved": int((delta < 0).sum()),
            "players_worsened": int((delta > 0).sum()),
        }
    return {
        "independent_aggregate_metrics_reproduced": len(scores) * len(METRICS),
        "inner_folds_audited": inner_checks,
        "outer_forecasts_audited": outer_checks,
        "corrections_reconstructed_from_prior_answers": True,
        "selection_reconstructed_from_earlier_scores": True,
        "donor_target_exclusion_and_cutoffs_verified": True,
        "experiment_source_and_data_hashes_verified": True,
        "contrasts": contrasts,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "reports/history-models")
    parser.add_argument(
        "--dataset", type=Path, default=ROOT / "data/benchmarks/fatigue-suite-v2"
    )
    args = parser.parse_args()
    result = verify(args.output, args.dataset)
    (args.output / "independent-verification.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
