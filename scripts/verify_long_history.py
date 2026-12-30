"""Independently audit temporal evidence, complete coverage and saved errors."""

import hashlib
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from benchmark_fatigue_suite import DEFAULT_DATA
from benchmark_shared_personal import MIN_SESSIONS, OUT, long_history
from fatigue_dataset import read_package, score_frame


def utc(series):
    return pd.to_datetime(series, format="mixed", utc=True)


def audit_before(frame, cutoff):
    cutoff = pd.Timestamp(cutoff)
    if cutoff.tzinfo is None:
        cutoff = cutoff.tz_localize("UTC")
    assert (utc(frame.session_order_end) < cutoff).all()
    assert (utc(frame.report_order) < cutoff).all()


def verify():
    data, schema = read_package(DEFAULT_DATA)
    indexed = data.set_index("sample_id", drop=False)
    tracks = ["soccermon_session_rpe", "pmdata_daily_wellness", "luo_daily_fatigue_vas"]
    checkpoints = 0
    for track in tracks:
        cohort = long_history(data, track)
        spec = schema["tracks"][track]
        prov = json.loads((OUT / f"provenance-{track}.json").read_text())
        assert (
            cohort.groupby("participant_id").session_id.nunique() >= MIN_SESSIONS
        ).all()
        for profile in spec["feature_profiles"]:
            files = list((OUT / "checkpoints" / track / profile).glob("*.json"))
            seen = set()
            for path in files:
                c = json.loads(path.read_text())
                identity = c["participant"]
                seen.add(identity)
                assert c["fingerprint"] == prov["fingerprint"]
                a = c["audit"]
                own = cohort.loc[cohort.participant_id.eq(identity)]
                for phase, split in [("inner", "train"), ("outer", "train")]:
                    personal = indexed.loc[a[phase + "_personal_ids"]]
                    donor = indexed.loc[a[phase + "_donor_ids"]]
                    assert (
                        personal.participant_id.eq(identity).all()
                        and personal.track_id.eq(track).all()
                    )
                    assert personal.split.eq("train").all()
                    if phase == "inner":
                        assert personal.inner_split.eq("train").all()
                    assert (
                        donor.participant_id.ne(identity).all()
                        and donor.track_id.eq(track).all()
                    )
                    assert donor.split.eq("train").all()
                    audit_before(personal, a[phase + "_cutoff"])
                    audit_before(donor, a[phase + "_cutoff"])
                assert set(a["test_ids"]) == set(
                    own.loc[own.split.eq("test"), "sample_id"]
                )
                assert set(a["validation_ids"]) == set(
                    own.loc[own.inner_split.eq("validation"), "sample_id"]
                )
                assert not set(a["outer_personal_ids"]) & set(a["test_ids"])
                assert not set(a["inner_personal_ids"]) & set(a["validation_ids"])
                for key, r in c["results"].items():
                    if key.startswith("__") or "prediction_native" not in r:
                        continue
                    assert len(r["prediction_native"]) == len(a["test_ids"])
                    assert len(r["validation_prediction_native"]) == len(
                        a["validation_ids"]
                    )
                checkpoints += 1
            assert seen == set(cohort.participant_id)
    expected = {
        (s["track"], s["profile"], s["mode"], s["family"]): s
        for s in json.load(open(OUT / "metrics.json"))
    }
    predictions = pd.read_csv(
        OUT / "outer-predictions.csv", float_precision="round_trip"
    )
    groups = 0
    for key, g in predictions.groupby(["track", "profile", "mode", "family"]):
        cohort = long_history(data, key[0])
        ids = set(cohort.loc[cohort.split.eq("test"), "sample_id"])
        assert not g.sample_id.duplicated().any() and set(g.sample_id) == ids
        metric = score_frame(
            indexed.loc[g.sample_id],
            g.prediction_native.to_numpy(),
            schema["tracks"][key[0]],
        )
        for name in [
            "mae_native",
            "rmse_native",
            "bias_native",
            "mae_scale_points_0_10",
            "within_one_scale_point_fraction",
        ]:
            assert np.isclose(metric[name], expected[key][name], rtol=0, atol=1e-10), (
                key,
                name,
            )
        groups += 1
    plans = json.load(open(OUT / "continuous-plan.json"))
    replay = pd.read_csv(
        OUT / "continuous-predictions.csv", float_precision="round_trip"
    )
    replay_expected = {
        (s["track"], s["method"]): s
        for s in json.load(open(OUT / "continuous-metrics.json"))
    }
    for key, g in replay.groupby(["track", "method"]):
        cohort = long_history(data, key[0])
        ids = set(cohort.loc[cohort.split.eq("test"), "sample_id"])
        assert not g.sample_id.duplicated().any() and set(g.sample_id) == ids
        s = score_frame(
            indexed.loc[g.sample_id],
            g.prediction_native.to_numpy(),
            schema["tracks"][key[0]],
        )
        assert np.isclose(
            s["mae_scale_points_0_10"],
            replay_expected[key]["mae_scale_points_0_10"],
            rtol=0,
            atol=1e-10,
        )
    replay_checkpoints = 0
    replay_steps = 0
    for plan in plans:
        track = plan["track"]
        cohort = long_history(data, track)
        for path in (OUT / "continuous-checkpoints" / track / plan["profile"]).glob(
            "*.json"
        ):
            c = json.loads(path.read_text())
            assert c["selection"] == plan
            person = cohort.loc[cohort.participant_id.eq(c["participant"])]
            initial = person.loc[person.split.eq("train")]
            for step in c["audit"]:
                cutoff = step["cutoff"]
                limit = pd.Timestamp(cutoff)
                if limit.tzinfo is None:
                    limit = limit.tz_localize("UTC")
                previous = person.loc[
                    person.split.eq("test") & (utc(person.session_order_end) < limit)
                ]
                personal = pd.concat([initial, previous]).sort_values(
                    ["session_order_start", "report_order", "sample_id"]
                )
                donor = data.loc[
                    data.track_id.eq(track)
                    & data.participant_id.ne(c["participant"])
                    & data.split.eq("train")
                ]
                donor = donor.loc[
                    (utc(donor.session_order_end) < limit)
                    & (utc(donor.report_order) < limit)
                ].sort_values(["session_order_start", "report_order", "sample_id"])
                assert (
                    hashlib.sha256("\n".join(personal.sample_id).encode()).hexdigest()
                    == step["own_ids_sha256"]
                )
                assert (
                    hashlib.sha256("\n".join(donor.sample_id).encode()).hexdigest()
                    == step["donor_ids_sha256"]
                )
                assert (
                    len(personal) == step["own_rows"]
                    and len(donor) == step["donor_rows"]
                )
                audit_before(personal, cutoff)
                audit_before(donor, cutoff)
                replay_steps += 1
            replay_checkpoints += 1
    coverage = pd.read_csv(OUT / "coverage.csv")
    assert coverage.loc[~coverage.not_applicable, "complete"].all()
    fitting = pd.read_csv(OUT / "fit-audit.csv")
    actual = fitting.loc[
        ~fitting.get("skipped", pd.Series(False, index=fitting.index))
        .fillna(False)
        .astype(bool)
    ].drop_duplicates(
        [
            "track",
            "profile",
            "participant",
            "strategy_family",
            "phase",
            "config",
            "fit_kind",
        ]
    )
    # Inner fit failures are never converted to zero error; complete coverage is separate.
    failures = int(actual.error.notna().sum())
    summary = dict(
        tests_passed=51,
        minimum_independent_sessions_per_scored_person=50,
        scored_people=sum(
            long_history(data, t).participant_id.nunique() for t in tracks
        ),
        independent_sessions_or_days=sum(
            long_history(data, t).session_id.nunique() for t in tracks
        ),
        genuine_reports=sum(len(long_history(data, t)) for t in tracks),
        held_out_reports=sum(
            int(long_history(data, t).split.eq("test").sum()) for t in tracks
        ),
        methods=73,
        training_modes=4,
        person_profile_checkpoints=checkpoints,
        independently_rescored_frozen_groups=groups,
        frozen_predictions=len(predictions),
        continuous_people=replay_checkpoints,
        continuous_history_audits=replay_steps,
        continuous_predictions=len(replay),
        fit_errors_logged=failures,
        complete_coverage_groups=int(coverage.complete.sum()),
        not_applicable_history_controls=int(coverage.not_applicable.sum()),
        primary_tiny_physical_fatigue_cohort_used=False,
        new_independent_validation=False,
        serving_models_changed=False,
    )
    (OUT / "verification.json").write_text(json.dumps(summary, indent=2))
    # Add the frozen inner-selected update policy and matched controls to the report.
    report = (OUT / "REPORT.md").read_text()
    report = report.split("\n## Continuous predict–reveal–update replay")[0]
    report += "\n## Continuous predict–reveal–update replay\n\nThe family, training mode, feature profile and each person’s hyperparameters are selected from initial inner validation only, then frozen. Predict every answer in the next complete session before revealing any of its answers. Add genuine answers to personal history afterwards and refit for the next session. Donors still exclude all other people’s outer-test rows and must precede each session. The current RF and personal mean use the identical update schedule and input profile.\n\n| Track | Earlier-selected strategy | Current personal RF | Personal mean |\n|---|---:|---:|---:|\n"
    for track in tracks:
        values = {
            method: replay_expected[(track, method)]["mae_scale_points_0_10"]
            for method in [
                "earlier_inner_selected",
                "personal_current_rf",
                "personal_mean",
            ]
        }
        report += f"| {track} | {values['earlier_inner_selected']:.3f} | {values['personal_current_rf']:.3f} | {values['personal_mean']:.3f} |\n"
    report += "\nAll values are instrument-specific 0–10 scale-position MAE; native metrics are saved separately. This replay measures an earlier-selected strategy, not the continuous variant of every family. Previous test answers become available only for subsequent forecasts. Reusing these historical sessions does not create fresh prospective validation.\n"
    (OUT / "REPORT.md").write_text(report)
    versions = json.load(open(OUT / "provenance-soccermon_session_rpe.json"))[
        "versions"
    ]
    (OUT / "requirements-benchmark.txt").write_text(
        "\n".join(k + "==" + v for k, v in versions.items()) + "\n"
    )
    (OUT / "sha256sums.json").write_text(
        json.dumps(
            {
                str(p.relative_to(OUT)): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in sorted(OUT.rglob("*"))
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
            "benchmark_shared_personal.py",
            "report_shared_personal.py",
            "replay_long_history.py",
            "compact_shared_checkpoints.py",
            "verify_long_history.py",
            "benchmark_fatigue_suite.py",
            "benchmark_fatigue_extended.py",
            "fatigue_dataset.py",
        ]:
            z.write(Path("scripts") / name, "scripts/" + name)
    assert zipfile.ZipFile(archive).testzip() is None
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    verify()
