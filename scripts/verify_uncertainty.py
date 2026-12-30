"""Independent interval reconstruction, chronological audit and risk rescoring."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from verify_history_models import METRICS, independently_score

ROOT = Path(__file__).resolve().parents[1]
POINTS = ("baseline_50_50", "residual", "quantile_50", "quantile_65", "quantile_80")


def verify(output, dataset):
    raw = pd.read_csv(
        dataset / "observations.csv",
        dtype={"sample_id": str, "participant_id": str, "session_id": str},
    )
    raw = raw.loc[
        raw.track_id.eq("soccermon_session_rpe") & raw.benchmark_eligible
    ].copy()
    for key in ("session_order_start", "session_order_end", "report_order"):
        raw[key] = pd.to_datetime(raw[key], utc=True, errors="raise")
    source = raw.set_index("sample_id", drop=False)
    predictions = pd.read_csv(output / "predictions.csv")
    intervals = pd.DataFrame(json.loads((output / "intervals.json").read_text()))
    point_scores = json.loads((output / "point-scores.json").read_text())
    interval_scores = json.loads((output / "interval-scores.json").read_text())
    expected = set(raw.loc[raw.split.eq("test"), "sample_id"])
    for policy, rows in predictions.groupby("policy"):
        assert set(rows.sample_id) == expected and not rows.sample_id.duplicated().any()
        stats = independently_score(source, rows)
        for metric in METRICS:
            assert abs(stats[metric] - point_scores[policy][metric]) < 1e-12
        f = rows.merge(
            source[["participant_id", "target_native"]],
            left_on="sample_id",
            right_index=True,
            validate="one_to_one",
        )
        costs = []
        overs = []
        for _, p in f.groupby("participant_id"):
            error = p.prediction_native.to_numpy() - p.target_native.to_numpy()
            costs.append(
                np.mean(
                    abs(error)
                    + 2 * np.maximum(-error - 1, 0) * (p.target_native.to_numpy() > 6)
                )
            )
            overs.append(np.mean(error > 1))
        assert abs(np.mean(costs) - point_scores[policy]["risk_cost"]) < 1e-12
        assert (
            abs(np.mean(overs) - point_scores[policy]["overestimate_over_one_fraction"])
            < 1e-12
        )
    for policy, rows in intervals.groupby("policy"):
        assert set(rows.sample_id) == expected and not rows.sample_id.duplicated().any()
        assert rows.available.all(), "This replay unexpectedly lost interval coverage"
        f = rows.merge(
            source[["participant_id", "target_native"]],
            left_on="sample_id",
            right_index=True,
            validate="one_to_one",
        )
        values = []
        for _, p in f.groupby("participant_id"):
            y = p.target_native.to_numpy()
            lower = p.lower.to_numpy(float)
            upper = p.upper.to_numpy(float)
            assert (
                np.isfinite([lower, upper]).all()
                and ((0 <= lower) & (lower <= upper) & (upper <= 10)).all()
            )
            below = np.maximum(lower - y, 0)
            above = np.maximum(y - upper, 0)
            high = y > 6
            values.append(
                [
                    np.mean((below == 0) & (above == 0)),
                    np.mean(upper - lower),
                    np.mean(upper - lower + 20 * (below + above)),
                    np.mean(below > 0),
                    np.mean(above > 0),
                    np.mean(above[high] > 0) if high.any() else np.nan,
                ]
            )
        for key, value in zip(
            (
                "coverage",
                "mean_width",
                "interval_score_90",
                "lower_miss",
                "upper_miss",
                "high_report_upper_miss",
            ),
            np.nanmean(values, axis=0),
            strict=True,
        ):
            assert abs(value - interval_scores[policy][key]) < 1e-12, (policy, key)
    counts = dict(
        point_metrics_rescored=len(point_scores) * 7,
        interval_metrics_rescored=len(interval_scores) * 6,
        inner_folds_audited=0,
        outer_forecasts_audited=0,
        intervals_reconstructed=0,
    )
    players = set()
    for path in (output / "checkpoints").glob("*.json"):
        result = json.loads(path.read_text())
        player = result["participant"]
        assert player not in players
        players.add(player)
        person = raw.loc[raw.participant_id.eq(player)]
        initial = set(person.loc[person.split.eq("train"), "sample_id"])
        inner = pd.DataFrame(result["inner_predictions"])
        assert not inner.duplicated(["policy", "sample_id"]).any()
        indexed = inner.set_index(["policy", "sample_id"])
        validations = []
        for fold in result["inner_folds"]:
            training = set(fold["training_ids"])
            validation = fold["validation_ids"]
            assert (
                training <= initial
                and set(validation) <= initial
                and training.isdisjoint(validation)
            )
            assert set(validation).isdisjoint(validations)
            validations.extend(validation)
            cutoff = source.loc[validation].session_order_start.min()
            assert source.loc[list(training)].session_order_end.max() < cutoff
            assert source.loc[list(training)].report_order.max() < cutoff
            counts["inner_folds_audited"] += 1
        calibration = {name: [] for name in (*POINTS, "cqr")}
        for sample in validations:
            truth = float(source.loc[sample, "target_native"])
            for name in POINTS:
                calibration[name].append(
                    dict(
                        sample_id=sample,
                        score=abs(
                            truth
                            - float(indexed.loc[(name, sample), "prediction_native"])
                        ),
                    )
                )
            low = float(indexed.loc[("raw_lower", sample), "prediction_native"])
            high = float(indexed.loc[("raw_upper", sample), "prediction_native"])
            calibration["cqr"].append(
                dict(sample_id=sample, score=max(low - truth, truth - high, 0.0))
            )
        for name, items in calibration.items():
            stored = result["initial_calibration"][name]
            assert [r["sample_id"] for r in items] == [r["sample_id"] for r in stored]
            np.testing.assert_allclose(
                [r["score"] for r in items],
                [r["score"] for r in stored],
                rtol=0,
                atol=1e-12,
            )
        choice = {}
        for name in POINTS:
            f = inner.loc[inner.policy.eq(name)]
            assert set(f.sample_id) == set(validations)
            y = source.loc[f.sample_id, "target_native"].to_numpy()
            e = f.prediction_native.to_numpy() - y
            choice[name] = (
                float(np.mean(abs(e) + 2 * np.maximum(-e - 1, 0) * (y > 6))),
                float(np.mean(abs(e))),
            )
            np.testing.assert_allclose(
                choice[name],
                [result["inner_choices"][name][k] for k in ("risk_cost", "mae")],
                rtol=0,
                atol=1e-12,
            )
        selected = min(POINTS, key=lambda n: (*choice[n], POINTS.index(n)))
        assert selected == result["selected"]
        points = pd.DataFrame(result["predictions"]).set_index(["policy", "sample_id"])
        bands = {r["sample_id"]: r for r in result["raw_bounds"]}
        interval_records = {
            (r["policy"], r["sample_id"]): r for r in result["intervals"]
        }
        for record in result["predictions"]:
            match = predictions.loc[
                predictions.policy.eq(record["policy"])
                & predictions.sample_id.eq(record["sample_id"])
            ]
            assert (
                len(match) == 1
                and abs(match.prediction_native.iloc[0] - record["prediction_native"])
                < 1e-12
            )
        seen = set(initial)
        for audit in result["forecast_audits"]:
            samples = audit["forecast_ids"]
            assert set(audit["training_ids"]) == seen
            assert set(samples).isdisjoint(seen)
            cutoff = source.loc[samples].session_order_start.min()
            assert source.loc[list(seen)].session_order_end.max() < cutoff
            assert source.loc[list(seen)].report_order.max() < cutoff
            for sample in samples:
                truth = float(source.loc[sample, "target_native"])
                raw_band = bands[sample]
                assert raw_band["raw_lower"] == min(
                    raw_band[n] for n in ("quantile_05", "quantile_50", "quantile_95")
                )
                assert raw_band["raw_upper"] == max(
                    raw_band[n] for n in ("quantile_05", "quantile_50", "quantile_95")
                )
                assert (
                    abs(
                        points.loc[
                            ("earlier_cost_selected", sample), "prediction_native"
                        ]
                        - points.loc[(selected, sample), "prediction_native"]
                    )
                    < 1e-12
                )
                current = [
                    r for (name, i), r in interval_records.items() if i == sample
                ]
                assert len(current) == 9
                for r in current:
                    policy = r["policy"]
                    name, method = policy.split("/")
                    point = float(points.loc[(name, sample), "prediction_native"])
                    assert abs(point - r["point"]) < 1e-12
                    if method in ("rolling_90", "learned_calibrated_90"):
                        items = calibration[
                            "cqr" if method == "learned_calibrated_90" else name
                        ][-50:]
                        ids = [item["sample_id"] for item in items]
                        assert r["calibration_ids"] == ids and sample not in ids
                        assert source.loc[ids].session_order_end.max() < cutoff
                        assert source.loc[ids].report_order.max() < cutoff
                        rank = math.ceil((len(items) + 1) * 0.9)
                        radius = sorted(item["score"] for item in items)[rank - 1]
                        assert r["rank"] == rank and abs(r["radius"] - radius) < 1e-12
                        low, high = (
                            (point, point)
                            if method == "rolling_90"
                            else (raw_band["raw_lower"], raw_band["raw_upper"])
                        )
                        lower = max(0, low - radius)
                        upper = min(10, high + radius)
                    elif method == "learned_raw_90":
                        lower, upper = raw_band["raw_lower"], raw_band["raw_upper"]
                        assert not r["calibration_ids"]
                    else:
                        assert method == "fixed_one_point" and not r["calibration_ids"]
                        lower, upper = max(0, point - 1), min(10, point + 1)
                    np.testing.assert_allclose(
                        [lower, upper], [r["lower"], r["upper"]], rtol=0, atol=1e-12
                    )
                    counts["intervals_reconstructed"] += 1
                for name in POINTS:
                    calibration[name].append(
                        dict(
                            sample_id=sample,
                            score=abs(
                                truth
                                - float(points.loc[(name, sample), "prediction_native"])
                            ),
                        )
                    )
                calibration["cqr"].append(
                    dict(
                        sample_id=sample,
                        score=max(
                            raw_band["raw_lower"] - truth,
                            truth - raw_band["raw_upper"],
                            0.0,
                        ),
                    )
                )
            seen.update(samples)
            counts["outer_forecasts_audited"] += 1
        assert seen == set(person.sample_id)
        # Checkpoints and exported interval JSON must agree exactly.
        exported = {
            (r["policy"], r["sample_id"]): r
            for r in intervals.loc[intervals.sample_id.isin(person.sample_id)].to_dict(
                "records"
            )
        }
        assert set(exported) == set(interval_records)
        for key, r in interval_records.items():
            for field in ("lower", "upper", "radius", "calibration_ids"):
                assert exported[key][field] == r[field]
    assert players == set(raw.participant_id)
    provenance = json.loads((output / "provenance.json").read_text())
    for name, digest in provenance["input_hashes"].items():
        path = Path(name)
        if path.suffix == ".py":
            path = output / "source-snapshot" / path.name
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
    return dict(
        **counts,
        calibration_answers_strictly_earlier=True,
        earlier_cost_selection_verified=True,
        source_and_data_hashes_verified=True,
        nominal_coverage_is_not_guaranteed=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=ROOT / "reports/uncertainty-risk"
    )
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
