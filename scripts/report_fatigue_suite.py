"""Audit full coverage and report independent-track research benchmark results."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from benchmark_fatigue_suite import DEFAULT_DATA, DEFAULT_OUT
from fatigue_dataset import read_package, score_frame


def build(dataset=DEFAULT_DATA, output=DEFAULT_OUT):
    output = Path(output)
    data, schema = read_package(dataset)
    expanded = (output / "comparison-origins.json").exists()
    summary, predictions, inner_predictions, audits, selections = [], [], [], [], []
    coverage = []
    for track, spec in schema["tracks"].items():
        eligible = data.loc[data.track_id.eq(track) & data.benchmark_eligible]
        test = eligible.loc[eligible.split.eq("test")].set_index(
            "sample_id", drop=False
        )
        validation = eligible.loc[eligible.inner_split.eq("validation")].set_index(
            "sample_id", drop=False
        )
        provenance = json.loads((output / f"provenance-{track}.json").read_text())
        families = list(provenance["families"])
        for profile in spec["feature_profiles"]:
            checkpoints = [
                json.loads(p.read_text())
                for p in sorted(
                    (output / "checkpoints" / track / profile).glob("*.json")
                )
            ]
            if {c["participant"] for c in checkpoints} != set(eligible.participant_id):
                raise ValueError(f"Incomplete people: {track}/{profile}")
            if any(c["fingerprint"] != provenance["fingerprint"] for c in checkpoints):
                raise ValueError("Stale checkpoint")
            by_family, inner_by_family = (
                {f: [] for f in families},
                {f: [] for f in families},
            )
            strategy = []
            for c in checkpoints:
                person_candidates = []
                for family, r in c["results"].items():
                    audits.append(
                        dict(
                            track=track,
                            profile=profile,
                            participant=c["participant"],
                            family=family,
                            chosen_config=r.get("chosen_config"),
                            inner_mae=r.get("inner_mae"),
                            outer_error=r.get("outer_error"),
                            inner_failures=sum("error" in a for a in r["attempts"]),
                            inner_fallbacks=sum(
                                bool(a.get("fallback")) for a in r["attempts"]
                            ),
                            outer_fallback=bool(r.get("outer_fit", {}).get("fallback")),
                            outer_warning_count=len(
                                r.get("outer_fit", {}).get("warnings", [])
                            ),
                            outer_convergence_warning=any(
                                "ConvergenceWarning" in z
                                for z in r.get("outer_fit", {}).get("warnings", [])
                            ),
                            warning_count=sum(
                                len(a.get("warnings", [])) for a in r["attempts"]
                            )
                            + len(r.get("outer_fit", {}).get("warnings", [])),
                        )
                    )
                    if "prediction_native" not in r:
                        continue
                    records = [
                        dict(sample_id=i, prediction_native=p)
                        for i, p in zip(
                            r["test_ids"], r["prediction_native"], strict=True
                        )
                    ]
                    by_family[family].extend(records)
                    chosen = r["attempts"][r["chosen_config"]]
                    inner_records = [
                        dict(sample_id=i, prediction_native=p)
                        for i, p in zip(
                            r["validation_ids"],
                            chosen["prediction_native"],
                            strict=True,
                        )
                    ]
                    inner_by_family[family].extend(inner_records)
                    person_candidates.append(
                        (
                            chosen["mae"],
                            chosen["rmse"],
                            families.index(family),
                            family,
                            records,
                        )
                    )
                selected = min(person_candidates)
                strategy.extend(selected[-1])
                selections.append(
                    dict(
                        track=track,
                        profile=profile,
                        participant=c["participant"],
                        family=selected[-2],
                        inner_mae=selected[0],
                    )
                )
            for family in families:
                records = by_family[family]
                complete = len(records) == len(test) and {
                    r["sample_id"] for r in records
                } == set(test.index)
                coverage.append(
                    dict(
                        track=track,
                        profile=profile,
                        family=family,
                        test_predictions=len(records),
                        expected=len(test),
                        complete=complete,
                    )
                )
                if not complete:
                    continue
                scores = score_frame(
                    test.loc[[r["sample_id"] for r in records]],
                    np.array([r["prediction_native"] for r in records]),
                    spec,
                )
                ir = inner_by_family[family]
                inner_scores = score_frame(
                    validation.loc[[r["sample_id"] for r in ir]],
                    np.array([r["prediction_native"] for r in ir]),
                    spec,
                )
                summary.append(
                    dict(
                        track=track,
                        profile=profile,
                        family=family,
                        inner_mae=inner_scores["mae_scale_points_0_10"],
                        **scores,
                    )
                )
                predictions.extend(
                    dict(track=track, profile=profile, family=family, **r)
                    for r in records
                )
                inner_predictions.extend(
                    dict(track=track, profile=profile, family=family, **r) for r in ir
                )
            scores = score_frame(
                test.loc[[r["sample_id"] for r in strategy]],
                [r["prediction_native"] for r in strategy],
                spec,
            )
            summary.append(
                dict(
                    track=track,
                    profile=profile,
                    family="personal_inner_selected",
                    inner_mae=None,
                    **scores,
                )
            )
            predictions.extend(
                dict(
                    track=track, profile=profile, family="personal_inner_selected", **r
                )
                for r in strategy
            )
    pd.DataFrame(coverage).to_csv(output / "coverage.csv", index=False)
    pd.DataFrame(audits).to_csv(output / "fit-audit.csv", index=False)
    pd.DataFrame(predictions).to_csv(output / "outer-predictions.csv", index=False)
    pd.DataFrame(inner_predictions).to_csv(
        output / "inner-predictions.csv", index=False
    )
    pd.DataFrame(selections).to_csv(
        output / "personal-inner-selections.csv", index=False
    )
    (output / "metrics.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    leaderboard = pd.DataFrame(
        [{k: v for k, v in s.items() if k != "per_person"} for s in summary]
    )
    leaderboard.to_csv(output / "leaderboard.csv", index=False)
    decisions = {}
    rng = np.random.default_rng(42)
    for track in schema["tracks"]:
        local = [
            s
            for s in summary
            if s["track"] == track and s["family"] != "personal_inner_selected"
        ]
        # Prespecified selection rule: inner macro MAE; fixed registry/profile order breaks exact ties.
        chosen = min(local, key=lambda s: s["inner_mae"])
        observed = min(local, key=lambda s: s["mae_scale_points_0_10"])
        contrasts = {}
        for baseline in ("mean", "median", "random_forest_current"):
            ref = next(
                s
                for s in local
                if s["profile"] == chosen["profile"] and s["family"] == baseline
            )
            ref_errors = {
                p["participant_id"]: p["mae_scale_points_0_10"]
                for p in ref["per_person"]
            }
            differences = np.array(
                [
                    p["mae_scale_points_0_10"] - ref_errors[p["participant_id"]]
                    for p in chosen["per_person"]
                ]
            )
            interval = None
            if len(differences) > 1:
                bootstrap = rng.choice(
                    differences, size=(10000, len(differences)), replace=True
                ).mean(axis=1)
                interval = np.quantile(bootstrap, [0.025, 0.975]).tolist()
            contrasts[baseline] = dict(
                mean_mae_difference=float(differences.mean()),
                paired_person_bootstrap_95_interval=interval,
                people_better=int((differences < -1e-10).sum()),
                people_worse=int((differences > 1e-10).sum()),
                people_tied=int((abs(differences) <= 1e-10).sum()),
            )
        decisions[track] = dict(
            status="research_only_no_serving_promotion",
            selection_rule="minimum equal-person inner-validation MAE across complete-coverage families and profiles; fixed insertion order breaks exact ties",
            selected_family=chosen["family"],
            selected_profile=chosen["profile"],
            inner_mae=chosen["inner_mae"],
            outer_mae=chosen["mae_scale_points_0_10"],
            outer_native_mae=chosen["mae_native"],
            outer_rmse=chosen["rmse_scale_points_0_10"],
            outer_within_one_fraction=chosen["within_one_scale_point_fraction"],
            outer_high_underestimate_fraction=chosen[
                "high_report_underestimated_over_one_scale_point_fraction"
            ],
            descriptive_outer_best=dict(
                family=observed["family"],
                profile=observed["profile"],
                mae=observed["mae_scale_points_0_10"],
                native_mae=observed["mae_native"],
                rmse=observed["rmse_scale_points_0_10"],
            ),
            next_validation_candidate=dict(
                family=observed["family"],
                profile=observed["profile"],
                status="chosen_after_outer_inspection_requires_new_independent_validation",
            ),
            contrasts=contrasts,
        )
    (output / "research-model-selection.json").write_text(
        json.dumps(decisions, indent=2, allow_nan=False)
    )
    lines = [
        "# Fatigue suite: same-person future-session model comparison",
        "",
        "Research benchmark only. Each model uses one person’s earlier sessions and predicts that same person’s later complete sessions. No donor people, test-answer updates, serving-model changes or measured-store writes. Results are separate for the different instruments; their scale-position units do not establish equivalence.",
        "",
        f"{len(families)} methods/controls; {sum(len(v) for v in provenance['families'].values())} fixed configurations per person and input profile. Motion and motion plus physiology are tested separately. All attempted configurations, warnings, errors and fallback uses are recorded in checkpoints and fit-audit.csv. Complete outer coverage is required to enter the leaderboard.",
        "",
        "## Evaluation",
        "",
        "Version 2 adds the exact 694 SoccerMon sessions from the earlier football benchmark (five players, 558 training sessions, identical 136 later test sessions). SoccerMon retains 26 motion features and whole-session RPE labels; it has no physiology profile. Source session dates provide ordering, while exact UTC event/answer timestamps remain unavailable. Earlier answers are assumed available before the next session. Inner tuning uses the suite’s single later validation block, rather than the earlier report’s three chronological folds, so numerical rankings can differ.",
        "",
        (
            "Of the original 45 methods, 44 retain their fitted predictions with original provenance; BayesianRidge is corrected and refitted to restore the weighted target mean omitted by its disabled intercept. Another 28 methods are newly fitted on identical splits. Original and additional evaluations are combined with verified matching test/validation IDs and composition fingerprints. See comparison-origins.json and additional-runs/. These reused outer sessions are not fresh independent validation."
            if expanded
            else "Results on the original four tracks are carried forward with their original fingerprints and provenance after verifying all original row values and splits are unchanged. They are not newly independent validation results. See carried-forward-results.json."
        ),
        "",
        "Fixed dataset splits reserve later complete sessions. Each configuration is tuned only on an earlier inner train/validation split. Each person then gets a fresh fit on all outer training rows. Targets use their instrument’s fixed endpoint conversion to 0–10 during fitting; native predictions are recovered and bounded to the instrument range after rejecting nonfinite output. Preprocessing uses only the corresponding training fold: drop training-empty columns, weighted-median impute, weighted center and scale. All fit and evaluation weights give each independent session equal influence, with equal person influence in aggregate. Bayesian linear likelihoods use square-root weight transformation; Gaussian processes use inverse-weight observation noise. Constant or one-row histories use the same explicitly recorded training-mean fallback across sensor models.",
        "",
        "Selection is minimum inner-validation mean absolute error (MAE); configuration ties use inner RMSE then fixed order. Final research choice compares inner MAE across complete families and input profiles. The outer-best row is descriptive and does not receive an independent validation claim. The separately scored personal-inner-selected strategy lets each person choose their family from earlier validation data.",
        "",
        "## Research choices",
        "",
        "For the next independent current-fatigue validation, use the descriptive outer winner on FatigueSet as the research challenger. Its family and input profile are saved in research-model-selection.json. This is a choice for further testing after inspecting the outer results, so those same results cannot validate its superiority. Keep the current serving model until matching local measured data pass the existing gates. The earlier-data-only choices below show what selection could have achieved without seeing later answers.",
        "",
        "| Track | Earlier-data choice | Input profile | Outer MAE (0–10 position) | Native MAE | Descriptive outer best |",
        "|---|---|---|---:|---:|---|",
    ]
    for track, d in decisions.items():
        b = d["descriptive_outer_best"]
        lines.append(
            f"| {track} | {d['selected_family']} | {d['selected_profile']} | {d['outer_mae']:.3f} | {d['outer_native_mae']:.3f} | {b['family']}, {b['profile']}: {b['mae']:.3f} |"
        )
    for track in schema["tracks"]:
        lines += [
            "",
            f"## {track}",
            "",
            f"Native outcome: {schema['tracks'][track]['native_scale_name']}.",
        ]
        for profile in schema["tracks"][track]["feature_profiles"]:
            local = sorted(
                [s for s in summary if s["track"] == track and s["profile"] == profile],
                key=lambda s: s["mae_scale_points_0_10"],
            )
            lines += [
                "",
                f"### {profile}",
                "",
                "| Method | Inner MAE | Outer MAE | Outer RMSE | Within 1 | High-report underestimation >1 |",
                "|---|---:|---:|---:|---:|---:|",
            ]
            for s in local:
                im = "—" if s["inner_mae"] is None else f"{s['inner_mae']:.3f}"
                high = s["high_report_underestimated_over_one_scale_point_fraction"]
                hs = "—" if high is None else f"{high:.1%}"
                lines.append(
                    f"| {s['family']} | {im} | {s['mae_scale_points_0_10']:.3f} | {s['rmse_scale_points_0_10']:.3f} | {s['within_one_scale_point_fraction']:.1%} | {hs} |"
                )
    a = pd.DataFrame(audits)
    incomplete = [c for c in coverage if not c["complete"]]
    lines += [
        "",
        "## Coverage and fit audit",
        "",
        f"{len(a)} person/profile/family evaluations. Inner configuration failures: {int(a.inner_failures.sum())}. Outer refit failures: {int(a.outer_error.notna().sum())}. Recorded inner fallback fits: {int(a.inner_fallbacks.sum())}; outer fallback fits: {int(a.outer_fallback.sum())}. These are fallback predictions, not successful family fits.",
        "",
        f"Incomplete track/profile/family evaluations: {len(incomplete)}. See coverage.csv and checkpoint error messages. No failed family is ranked using a favorable partial cohort. fit-audit.csv also identifies outer fits with convergence warnings; a finite prediction is not proof that optimization converged.",
        "",
        "## Limits and applicability",
        "",
        "FatigueSet physical fatigue is closest to the suit’s current-fatigue task, but has only 12 people and three visits each (six training labels and three later test labels per person). Inner training has just three labels; two people have constant inner-label histories. The outer test contains only one report above 6/10 scale position, so severe-underestimation percentages cannot establish high-fatigue reliability. GeoFatigue has only one repeatedly measured eligible person; it cannot establish population-wide superiority. Daily PMData and Luo fatigue are supporting daily-wellness outcomes, not current within-session fatigue. Daily sensor alignment is conservative because clock/timezone and availability are uncertain. Several Luo histories are too small to identify sensor effects. Sensor summaries and self-reports have measurement limitations. No prospective local measured-label validation has occurred.",
        "",
        "This is a broad finite search, not every algorithm or hyperparameter in existence. Included: baseline/history controls, linear and sparse/Bayesian/robust/quantile models, support vectors, weighted neighbours, Gaussian processes and kernel methods, decision trees, bagging/forests, several boosting libraries and losses, spline/polynomial models, GAM, explainable boosting, small neural networks and a weighted chronological Hoeffding tree frozen at test time. RANSAC deliberately rejects some training outliers. Poisson is a tested nonnegative log-link alternative, not a claim that fatigue labels follow a count distribution.",
        "",
        "Excluded from this fixed-table regression comparison: classifiers/clustering (different objective), raw-sequence CNN/LSTM/transformers (raw sequence inputs and a separately designed benchmark required), large pretrained tabular/foundation models (external weights/access, pretraining overlap and reproducibility need a separate audit), and unbounded architecture/hyperparameter searches. Streaming adaptive forests without a verified per-session-weight interface are not substituted for the weighted tree test. Other specialized estimators remain possible future comparisons; none is claimed to have been tested here.",
        "",
        "Paired-person bootstrap intervals in research-model-selection.json describe uncertainty for the fixed selected model versus baseline on these people. They do not correct for searching many models, estimate uncertainty for a new population, or turn retrospective outer comparisons into prospective evidence. Native and scale-position MAE, RMSE, signed bias, high-score error and per-person details are available in metrics.json.",
        "",
        "## Reproduce",
        "",
        "Use the isolated .benchmark-venv; provenance files record dependency versions and model configurations. Run scripts/benchmark_fatigue_suite.py --track TRACK for each schema track, then scripts/report_fatigue_suite.py. Set PYTHONPATH=src and OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1. Checkpoints resume only when code, data, schema and dependency fingerprints match. Source data package: data/benchmarks/fatigue-suite-v2.",
    ]
    if expanded:
        lines += [
            "",
            "## Reproduce the expansion",
            "",
            "With the original v2 comparison retained, run scripts/benchmark_fatigue_extended.py --track TRACK for each of the five schema tracks, then scripts/correct_fatigue_bayesian_ridge.py, scripts/merge_fatigue_benchmarks.py, scripts/report_fatigue_suite.py --output reports/fatigue-suite-expanded-model-comparison, scripts/tabulate_fatigue_errors.py and scripts/verify_fatigue_expanded_report.py. Use the same isolated environment and thread settings. The correction script reruns only BayesianRidge; the other 44 original methods keep their predictions.",
            "",
            "## Additional model definitions",
            "",
            "The 28 added entries include least-angle and Lasso-LARS paths, BIC selection with fixed noise variance, orthogonal matching pursuit, weighted principal-component Ridge, Matérn/linear Gaussian processes, NuSVR/sigmoid SVR, random-feature/Nyström kernel approximations, Laplacian kernels, bagged Ridge, absolute-error forest and boosting variants, Poisson/Tweedie alternatives, Adam-trained MLP, fixed-threshold ordinal logistic reduction, epsilon-insensitive SGD, exponential-loss AdaBoost, radius neighbours, averaged univariate isotonic mappings, and two fixed equal-weight voting ensembles. These are representative models and loss/solver variants, not 73 wholly unrelated algorithm families. Ordinal reduction uses fixed half-point 0–10 positions, monotonic tail probabilities and their expected score; continuous labels are quantized only inside this candidate. LARS-based linear fits use centered square-root likelihood weights. PCA uses weighted covariance. Voting weights are fixed and never fitted against outer answers. Poisson/Tweedie losses are alternatives, not claims that fatigue follows those distributions.",
            "",
            "Every family’s motion-only and available motion-plus-physiology errors appear in all-method-errors.csv and ALL_ERRORS.md. Cells remain blank for unavailable profiles or incomplete-coverage methods. No averaged cross-instrument error is computed.",
        ]
    (output / "REPORT.md").write_text("\n".join(lines) + "\n")
    print(json.dumps(decisions, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default=str(DEFAULT_DATA))
    parser.add_argument("--output", default=str(DEFAULT_OUT))
    args = parser.parse_args()
    build(args.dataset, args.output)
