"""Audit sequence source membership, earlier selection and independent scores."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from verify_history_models import METRICS, independently_score

ROOT = Path(__file__).resolve().parents[1]
FAMILIES = ("minirocket", "minirocket_with_context", "flattened_ridge_with_context")
CONTROLS = ("baseline_50_50", "personal_baseline_residual", "matched_residual")


def verify(output, dataset):
    raw = pd.read_csv(
        dataset / "observations.csv",
        dtype={"sample_id": str, "participant_id": str, "session_id": str},
    )
    raw = raw.loc[
        raw.track_id.eq("soccermon_session_rpe") & raw.benchmark_eligible
    ].copy()
    for column in ("session_order_start", "session_order_end", "report_order"):
        raw[column] = pd.to_datetime(raw[column], utc=True, errors="raise")
    source = raw.set_index("sample_id", drop=False)
    scores = json.loads((output / "scores.json").read_text())
    predictions = pd.read_csv(output / "predictions.csv")
    expected = set(raw.loc[raw.split.eq("test"), "sample_id"])
    assert set(scores) == set(FAMILIES) | set(CONTROLS) | {"earlier_selected"}
    assert set(predictions.policy) == set(scores)
    for policy, rows in predictions.groupby("policy"):
        assert not rows.sample_id.duplicated().any() and set(rows.sample_id) == expected
        assert (
            np.isfinite(rows.prediction_native).all()
            and rows.prediction_native.between(0, 10).all()
        )
        actual = independently_score(source, rows)
        for name in METRICS:
            assert abs(actual[name] - scores[policy][name]) < 1e-12, (policy, name)
    counts = dict(
        sequence_windows_audited=0,
        inner_folds_audited=0,
        outer_forecasts_audited=0,
        inner_trials_rescored=0,
        aggregate_metrics_rescored=len(scores) * len(METRICS),
    )
    players = set()
    for checkpoint in (output / "checkpoints").glob("*.json"):
        result = json.loads(checkpoint.read_text())
        player = result["participant"]
        assert player not in players
        players.add(player)
        person = raw.loc[raw.participant_id.eq(player)]
        initial = set(person.loc[person.split.eq("train"), "sample_id"])
        test = set(person.loc[person.split.eq("test"), "sample_id"])
        eligible = None
        for length, windows in result["sequence_sources"].items():
            length = int(length)
            eligible = (
                set(windows) if eligible is None else eligible.intersection(windows)
            )
            for sample, ids in windows.items():
                assert (
                    len(ids) == length and ids[-1] == sample and len(set(ids)) == length
                )
                query = source.loc[sample]
                previous = (
                    person.loc[
                        ~person.session_id.eq(query.session_id)
                        & (person.session_order_end < query.session_order_start)
                    ]
                    .sort_values(["session_order_start", "session_id"])
                    .tail(length - 1)
                )
                assert ids[:-1] == previous.sample_id.tolist(), (
                    "Sequence contains wrong/foreign/future sessions"
                )
                assert source.loc[ids].participant_id.eq(player).all()
                counts["sequence_windows_audited"] += 1
        inner = pd.DataFrame(result["inner_predictions"])
        assert not inner.duplicated(["family", "config", "sample_id"]).any()
        validation_ids = set()
        for fold in result["inner_folds"]:
            t, v = set(fold["training_ids"]), set(fold["validation_ids"])
            assert t <= initial and v <= initial and t.isdisjoint(v)
            assert v.isdisjoint(validation_ids)
            validation_ids.update(v)
            assert set(fold["sequence_target_ids"]) == t.intersection(eligible)
            cutoff = source.loc[list(v)].session_order_start.min()
            assert source.loc[list(t)].session_order_end.max() < cutoff
            assert source.loc[list(t)].report_order.max() < cutoff
            counts["inner_folds_audited"] += 1
        trials = {}
        for (family, config), rows in inner.groupby(["family", "config"]):
            assert set(rows.sample_id) == validation_ids
            trials[(family, int(config))] = independently_score(
                source, rows.rename(columns={"family": "policy"})
            )
            counts["inner_trials_rescored"] += 1
        assert len(trials) == 21
        for trial in result["trials"]:
            actual = trials[(trial["family"], trial["config"])]
            for metric in METRICS:
                assert abs(actual[metric] - trial["score"][metric]) < 1e-12
        choices = {}
        for family in FAMILIES:
            options = [key for key in trials if key[0] == family]
            choices[family] = min(
                options,
                key=lambda key: (
                    trials[key][METRICS[0]],
                    trials[key][METRICS[1]],
                    key[1],
                ),
            )
            assert choices[family][1] == result["choices"][family]["config"]
        candidates = [*choices.values(), *[(family, -1) for family in CONTROLS]]
        chosen = min(
            candidates,
            key=lambda key: (trials[key][METRICS[0]], trials[key][METRICS[1]], key[0]),
        )
        assert chosen == (result["selected"]["family"], result["selected"]["config"])
        rows = pd.DataFrame(result["predictions"])
        saved = predictions.loc[predictions.sample_id.isin(test)]
        pd.testing.assert_frame_equal(
            rows.sort_values(["policy", "sample_id"]).reset_index(drop=True),
            saved.sort_values(["policy", "sample_id"]).reset_index(drop=True),
            check_exact=False,
            atol=1e-12,
            rtol=0,
        )
        indexed = rows.set_index(["policy", "sample_id"])
        np.testing.assert_allclose(
            indexed.loc[("earlier_selected", sorted(test)), "prediction_native"],
            indexed.loc[(chosen[0], sorted(test)), "prediction_native"],
            rtol=0,
            atol=1e-12,
        )
        seen = set(initial)
        for audit in result["forecast_audits"]:
            ids = audit["forecast_ids"]
            assert set(audit["training_ids"]) == seen
            assert set(audit["sequence_target_ids"]) == seen.intersection(eligible)
            assert set(ids) <= test and set(ids).isdisjoint(seen)
            cutoff = source.loc[ids].session_order_start.min()
            assert source.loc[list(seen)].session_order_end.max() < cutoff
            assert source.loc[list(seen)].report_order.max() < cutoff
            seen.update(ids)
            counts["outer_forecasts_audited"] += 1
        assert seen == initial | test
    assert players == set(raw.participant_id)
    provenance = json.loads((output / "provenance.json").read_text())
    for path, digest in provenance["input_hashes"].items():
        original = Path(path)
        if original.suffix == ".py":
            original = output / "source-snapshot" / original.name
        assert hashlib.sha256(original.read_bytes()).hexdigest() == digest, (
            "Experiment source/data changed"
        )
    per = pd.read_csv(output / "per-player.csv")
    baseline = per.loc[per.policy.eq("baseline_50_50")].set_index("participant_id")
    residual = per.loc[per.policy.eq("personal_baseline_residual")].set_index(
        "participant_id"
    )
    contrasts = {}
    for policy, rows in per.groupby("policy"):
        own = rows.set_index("participant_id")
        diff = own.mae_scale_points_0_10 - baseline.mae_scale_points_0_10
        contrasts[policy] = dict(
            mae_change_vs_production=float(diff.mean()),
            mae_change_vs_residual=float(
                (own.mae_scale_points_0_10 - residual.mae_scale_points_0_10).mean()
            ),
            players_improved_vs_production=int((diff < 0).sum()),
            players_worsened_vs_production=int((diff > 0).sum()),
        )
    return dict(
        **counts,
        sequence_source_ids_verified=True,
        earlier_selection_verified=True,
        source_hashes_verified=True,
        contrasts=contrasts,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "reports/sequence-models")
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
