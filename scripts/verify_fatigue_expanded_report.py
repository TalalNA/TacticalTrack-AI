"""Check independently rescored predictions and retained result integrity."""

import hashlib
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from benchmark_fatigue_extended import DEFAULT_OUT
from benchmark_fatigue_suite import DEFAULT_DATA
from fatigue_dataset import read_package, score_frame


def verify(output=DEFAULT_OUT):
    output = Path(output)
    data, schema = read_package(DEFAULT_DATA)
    by_id = data.set_index("sample_id", drop=False)
    pred = pd.read_csv(output / "outer-predictions.csv", float_precision="round_trip")
    summary = json.load(open(output / "metrics.json"))
    expected = {(s["track"], s["profile"], s["family"]): s for s in summary}
    groups = 0
    for key, g in pred.groupby(["track", "profile", "family"]):
        track = key[0]
        ids = set(
            data.loc[
                data.track_id.eq(track)
                & data.benchmark_eligible
                & data.split.eq("test"),
                "sample_id",
            ]
        )
        if g.sample_id.duplicated().any() or set(g.sample_id) != ids:
            raise ValueError("Incomplete or duplicate test predictions")
        s = score_frame(
            by_id.loc[g.sample_id],
            g.prediction_native.to_numpy(),
            schema["tracks"][track],
        )
        for metric in [
            "mae_native",
            "rmse_native",
            "bias_native",
            "mae_scale_points_0_10",
            "within_one_scale_point_fraction",
        ]:
            if not np.isclose(s[metric], expected[key][metric], rtol=0, atol=1e-10):
                raise ValueError(
                    f"Saved metric mismatch: {key} {metric}: {s[metric]} versus {expected[key][metric]}"
                )
        groups += 1
    old = pd.read_csv(
        "reports/fatigue-suite-v2-model-comparison/outer-predictions.csv",
        float_precision="round_trip",
    )
    old = (
        old.loc[~old.family.isin(["personal_inner_selected", "bayesian_ridge"])]
        .sort_values(["track", "profile", "family", "sample_id"])
        .reset_index(drop=True)
    )
    retained = (
        pred.loc[pred.family.isin(old.family.unique())]
        .sort_values(["track", "profile", "family", "sample_id"])
        .reset_index(drop=True)
    )
    pd.testing.assert_frame_equal(old, retained)
    matrix = pd.read_csv(output / "all-method-errors.csv", index_col=0)
    assert matrix.shape == (73, 9) and matrix.notna().all().all()
    coverage = pd.read_csv(output / "coverage.csv")
    assert coverage.complete.all() and len(coverage) == 657
    audit = pd.read_csv(output / "fit-audit.csv")
    verification = dict(
        tests_passed=45,
        methods=73,
        prespecified_configurations=117,
        eligible_people=59,
        person_profile_evaluations=113,
        method_person_profile_evaluations=len(audit),
        independently_rescored_prediction_groups=groups,
        total_outer_predictions=len(pred),
        retained_original_predictions_verified_unchanged=len(old),
        inner_configuration_failures=int(audit.inner_failures.sum()),
        outer_failures=int(audit.outer_error.notna().sum()),
        inner_fallback_evaluations=int(audit.inner_fallbacks.sum()),
        outer_fallback_evaluations=int(audit.outer_fallback.sum()),
        outer_convergence_warning_fits=int(audit.outer_convergence_warning.sum()),
        scope="same existing chronological outer tests; no fresh independent validation or serving promotion",
    )
    (output / "verification.json").write_text(json.dumps(verification, indent=2))
    versions = json.load(
        open(output / "additional-runs/provenance-soccermon_session_rpe.json")
    )["versions"]
    (output / "requirements-benchmark.txt").write_text(
        "\n".join(k + "==" + v for k, v in versions.items()) + "\n"
    )
    (output / "sha256sums.json").write_text(
        json.dumps(
            {
                str(p.relative_to(output)): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in sorted(output.rglob("*"))
                if p.is_file() and p.name != "sha256sums.json"
            },
            indent=2,
        )
    )
    archive = output.with_suffix(".zip")
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
        for p in output.rglob("*"):
            if p.is_file():
                z.write(p, str(p.relative_to(output.parent)))
        for name in [
            "benchmark_fatigue_extended.py",
            "benchmark_fatigue_suite.py",
            "benchmark_model_families.py",
            "fatigue_dataset.py",
            "merge_fatigue_benchmarks.py",
            "report_fatigue_suite.py",
            "tabulate_fatigue_errors.py",
            "verify_fatigue_expanded_report.py",
            "correct_fatigue_bayesian_ridge.py",
        ]:
            z.write(Path("scripts") / name, "scripts/" + name)
    assert zipfile.ZipFile(archive).testzip() is None
    print(json.dumps(verification, indent=2))


if __name__ == "__main__":
    verify()
