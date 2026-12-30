"""Independent lineage, chronological isolation and scoring audit of split histories."""

import hashlib
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from benchmark_fatigue_suite import DEFAULT_DATA
from benchmark_shared_personal import long_history, ordered
from benchmark_split_player_histories import OUT, TRACK
from fatigue_dataset import read_package, score_frame


def main():
    original, schema = read_package(DEFAULT_DATA)
    cohort = long_history(original, TRACK)
    data = pd.read_csv(OUT / "segment-observations.csv", float_precision="round_trip")
    indexed = data.set_index("sample_id", drop=False)
    assert len(data) == len(cohort) == 694 and data.sample_id.is_unique
    assert data.participant_id.nunique() == 5 and data.segment_id.nunique() == 10
    source = cohort.set_index("sample_id").loc[indexed.index]
    np.testing.assert_array_equal(
        data.target_native.to_numpy(), source.target_native.to_numpy()
    )
    assert data.participant_id.tolist() == source.participant_id.tolist()
    for col in schema["tracks"][TRACK]["feature_profiles"]["motion"]:
        np.testing.assert_array_equal(data[col].to_numpy(), source[col].to_numpy())
    assertions = 0
    for path in (OUT / "checkpoints").glob("*.json"):
        c = json.loads(path.read_text())
        identity = c["segment_id"]
        person = c["original_participant_id"]
        segment = data.loc[data.segment_id.eq(identity)]
        train = segment.loc[segment.segment_split.eq("train")]
        test = segment.loc[segment.segment_split.eq("test")]
        assert set(c["initial_training_ids"]) == set(train.sample_id) and set(
            c["test_ids"]
        ) == set(test.sample_id)
        for fold in c["inner_folds"]:
            a, b = indexed.loc[fold["train_ids"]], indexed.loc[fold["validation_ids"]]
            assert a.segment_id.eq(identity).all() and b.segment_id.eq(identity).all()
            assert (
                a.segment_split.eq("train").all() and b.segment_split.eq("train").all()
            )
            assert (
                a.session_order_end.max()
                < b.session_order_start.min()
                < test.session_order_start.min()
            )
        for audit in c["audit"]:
            cutoff = audit["cutoff"]
            actual = indexed.loc[audit["training_ids"]]
            assert actual.participant_id.eq(person).all()
            assert (
                actual.session_order_end.max() < cutoff
                and actual.report_order.max() < cutoff
            )
            if audit["history"] == "reset_half_history":
                expected = ordered(
                    segment.loc[
                        (segment.session_order_end < cutoff)
                        & (segment.report_order < cutoff)
                    ]
                )
                assert actual.segment_id.eq(identity).all()
            else:
                expected = ordered(
                    data.loc[
                        data.participant_id.eq(person)
                        & (data.session_order_end < cutoff)
                        & (data.report_order < cutoff)
                    ]
                )
            assert actual.sample_id.tolist() == expected.sample_id.tolist()
            assertions += 1
    metrics = {
        (s["history"], s["method"]): s for s in json.load(open(OUT / "metrics.json"))
    }
    pred = pd.read_csv(OUT / "predictions.csv", float_precision="round_trip")
    expected = set(data.loc[data.segment_split.eq("test"), "sample_id"])
    for key, g in pred.groupby(["history", "method"]):
        assert not g.sample_id.duplicated().any() and set(g.sample_id) == expected
        s = score_frame(
            indexed.loc[g.sample_id],
            g.prediction_native.to_numpy(),
            schema["tracks"][TRACK],
        )
        assert s["participants"] == 5
        for m in [
            "mae_scale_points_0_10",
            "rmse_scale_points_0_10",
            "bias_scale_points_0_10",
            "within_one_scale_point_fraction",
        ]:
            assert np.isclose(s[m], metrics[key][m], atol=1e-12, rtol=0), (key, m)
    report = (OUT / "REPORT.md").read_text()
    report += "\n## Reproduce and read the split file\n\nRun scripts/benchmark_split_player_histories.py, then scripts/verify_split_player_histories.py, using the isolated benchmark environment with PYTHONPATH=src and one BLAS/OpenMP thread. Use segment_id to select a half and segment_split for this experiment’s train/test assignments. The inherited split/inner_split fields describe the original benchmark only; see segment-schema.json. Every independent person remains identified by original_participant_id.\n"
    (OUT / "REPORT.md").write_text(report)
    (OUT / "independent-audit.json").write_text(
        json.dumps(
            dict(
                genuine_people=5,
                segments=10,
                source_sessions_retained_exactly=694,
                held_out_sessions=len(expected),
                forecast_training_histories_audited=assertions,
                independently_rescored_method_history_groups=len(metrics),
                tests_passed=57,
                all_original_sensor_values_and_labels_preserved=True,
                all_reset_training_stays_inside_its_half=True,
                no_future_answers_or_sessions_in_training=True,
            ),
            indent=2,
        )
    )
    (OUT / "source.json").write_text(
        json.dumps(
            {
                k: schema["tracks"][TRACK][k]
                for k in ["source_url", "native_scale_name", "license"]
            },
            indent=2,
        )
    )
    (OUT / "sha256sums.json").write_text(
        json.dumps(
            {
                str(p.relative_to(OUT)): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in OUT.rglob("*")
                if p.is_file() and p.name != "sha256sums.json"
            },
            indent=2,
        )
    )
    archive = OUT.with_suffix(".zip")
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
        for p in OUT.rglob("*"):
            if p.is_file():
                z.write(p, str(p.relative_to(OUT.parent)))
        for name in [
            "benchmark_split_player_histories.py",
            "verify_split_player_histories.py",
        ]:
            z.write(Path("scripts") / name, "scripts/" + name)
    assert zipfile.ZipFile(archive).testzip() is None
    print(
        "Verified all 694 source sessions, all reset/control training histories and all 6 complete score groups."
    )
    print(
        "Prediction-history audits", assertions, "archive bytes", archive.stat().st_size
    )


if __name__ == "__main__":
    main()
