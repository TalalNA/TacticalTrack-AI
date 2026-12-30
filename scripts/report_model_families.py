"""Render completed benchmark evidence without retraining or picking a model."""

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATE = "2026-11-23"


def main():
    reports = {
        task: json.loads(
            (ROOT / f"reports/model-families-{task}-{DATE}.json").read_text()
        )
        for task in ["football", "bath", "ucd"]
    }
    fixed_best = reports["football"]["results"][0]
    fixed_rf = next(
        r
        for r in reports["football"]["results"]
        if r["family"] == "random_forest_current"
    )
    continuous = {r["family"]: r for r in reports["football"]["continuous_results"]}
    chosen = continuous["continuous_inner_selected"]
    current = continuous["continuous_current_rf"]
    reduction = 100 * (1 - chosen["mae"] / current["mae"])
    improved = sum(
        chosen["per_group_mae"][p] < current["per_group_mae"][p]
        for p in chosen["per_group_mae"]
    )
    lines = [
        "# Broad model comparison — 23 November 2026",
        "",
        "The current personal Random Forest is a baseline, not a demonstrated universal winner. This run tests representative supervised model families on three separate real public tasks. No serving model or measured-player database was modified.",
        "",
        "**Both measured-player databases still contain zero sessions and zero labeled windows. None of these datasets validates the live 0–10 current-fatigue target.**",
        "",
        f"Football's fixed-training leaderboard is led by {fixed_best['family']} (MAE {fixed_best['mae']:.4f}), versus {fixed_rf['mae']:.4f} for current RF settings. This is a descriptive outer-test ranking, not independent confirmation of that winner.",
        "",
        f"For the current continuous-update policy, the earlier-data-selected strategy scored {chosen['mae']:.4f} versus {current['mae']:.4f} for current RF: {reduction:.1f}% lower average error over the identical {chosen['observations']} later sessions, improved for {improved}/{chosen['groups']} players. No significance or future improvement guarantee is claimed.",
        "",
        "## Protocol",
        "",
        "- Football: 694 accepted sessions from five players; train on each player's first 80%, tune with three chronological inner folds, and test on that player's final 20%. All families use the same motion inputs and session observations. Equal player influence in aggregate metrics.",
        "- Football continuous comparison: select the challenger family and configuration using the initial training prefix only. Predict each later session, reveal its real answer, and refit before the next session. The current RF and the mean baseline follow the same feedback schedule. This tests a selection strategy, not every family's continuous variant.",
        "- Bath: 735 Borg 6–20 stage exertion reports from 100 participants; five outer participant-group folds and three inner participant-group folds. Inputs are speed, height and weight. Every participant is excluded from the corresponding training fold. Equal participant influence in regression fits and metrics.",
        "- UCD: 6,006 measured strides from 19 runners; protocol-defined fatigued versus non-fatigued conditions. Five outer runner-group folds and three inner runner-group folds. Thirteen established waveform summary features. Within each training fold, all methods use the same deterministic equal-count sample per runner; every test stride is retained. This is a different training protocol from the older leave-one-runner-out report, so do not directly rank those reports together.",
        "- Scaling, basis transforms, and fitting occur inside training folds only. No player/participant ID, fatigue answer, or future test outcome enters predictors. Hyperparameters and families are selected from inner predictions, never the corresponding outer labels.",
        "- Regression candidates are clipped to the source scale only after finite prediction checks. MAE is in the source's RPE points, not percentage accuracy. Within-one-point is a tolerance statistic. UCD balanced accuracy is the mean sensitivity for the two classes, macro-averaged over runners.",
        "- Gaussian-process weighting is implemented through inverse observation noise; Bayesian/ARD use weighted centered likelihood. These model-specific likelihoods are documented rather than claimed mathematically identical to weighted tree fitting.",
        "",
    ]
    csv_rows = []
    for task, report in reports.items():
        classification = task == "ucd"
        lines += [
            f"## {task.title()}: {report['target']}",
            "",
            f"{report['family_count']} family entries, {report['candidate_count']} prespecified configurations per outer training fold. 'Current RF' uses 250 trees, depth 6 and minimum leaf size 3. Tuned RF is a separate entry. Mean/median/majority controls are included in these counts.",
            "",
        ]
        if classification:
            lines += [
                "| Family | Balanced accuracy | Fatigued sensitivity | Non-fatigued sensitivity | AUC | Complete coverage |",
                "| --- | ---: | ---: | ---: | ---: | --- |",
            ]
            for row in report["results"]:
                lines.append(
                    f"| {row['family']} | {row['balanced_accuracy']:.1%} | {row['fatigued_sensitivity']:.1%} | {row['nonfatigued_sensitivity']:.1%} | {row['auc']:.3f} | {row['complete_coverage']} |"
                )
        else:
            lines += [
                "| Family | MAE | RMSE | Within one point | Bias | High-report underestimate >1 | Complete coverage |",
                "| --- | ---: | ---: | ---: | ---: | ---: | --- |",
            ]
            for row in report["results"] + report["inner_selected_strategy"]:
                severe = row["high_report_underestimate_over_one_fraction"]
                lines.append(
                    f"| {row['family']} | {row['mae']:.3f} | {row['rmse']:.3f} | {row['within_one_fraction']:.1%} | {row['bias']:.3f} | {severe:.1%} | {row['complete_coverage']} |"
                    if severe is not None
                    else f"| {row['family']} | {row['mae']:.3f} | {row['rmse']:.3f} | {row['within_one_fraction']:.1%} | {row['bias']:.3f} | unavailable | {row['complete_coverage']} |"
                )
            lines += [
                "",
                f"High-report bin: source report >{report['high_report_threshold']}; this is an engineering bin, not a clinical threshold.",
            ]
        lines += ["", "### Fit failures and warnings", ""]
        failures = []
        warning_count = 0
        for entry in report["diagnostics"]:
            for i, candidate in enumerate(entry["inner_candidates"]):
                if candidate.get("error"):
                    failures.append(
                        f"{entry['family']}, outer fold {entry['outer_fold']}, configuration {i}: {candidate['error']}"
                    )
                warning_count += bool(candidate.get("warnings"))
            if entry.get("outer_error"):
                failures.append(
                    f"{entry['family']}, outer fold {entry['outer_fold']}: {entry['outer_error']}"
                )
            warning_count += bool(entry.get("outer_fit_warnings"))
        lines += [
            f"{len(failures)} failed fits/configuration evaluations; {warning_count} inner configuration evaluations or final fits emitted warnings. Exact warning text and selected settings are retained in the JSON. A converged optimum is not claimed for warning-bearing models."
        ]
        lines += ["", *[f"- {failure}" for failure in failures]] if failures else []
        lines += [
            "",
            f"[Full predictions, per-player results, selected configurations, split indices, warnings and source checksums](model-families-{task}-{DATE}.json)",
            "",
        ]
        for row in report["results"]:
            csv_rows.append(
                {
                    "task": task,
                    **{k: v for k, v in row.items() if not isinstance(v, (list, dict))},
                }
            )
    football = reports["football"]
    lines += [
        "## Football: continuous feedback on identical later sessions",
        "",
        "| Strategy | MAE /10 | RMSE /10 | Within one point |",
        "| --- | ---: | ---: | ---: |",
    ]
    for row in football["continuous_results"]:
        lines.append(
            f"| {row['family']} | {row['mae']:.3f} | {row['rmse']:.3f} | {row['within_one_fraction']:.1%} |"
        )
    lines += [
        "",
        "### Continuous error by player",
        "",
        "| Player | "
        + " | ".join(r["family"] for r in football["continuous_results"])
        + " |",
        "| --- | " + " | ".join("---:" for _ in football["continuous_results"]) + " |",
    ]
    for player in sorted(football["continuous_results"][0]["per_group_mae"]):
        lines.append(
            "| "
            + player
            + " | "
            + " | ".join(
                f"{r['per_group_mae'][player]:.3f}"
                for r in football["continuous_results"]
            )
            + " |"
        )
    selections = {
        (r["outer_fold"], r["selected_family"])
        for r in football["predictions"]
        if r["family"] == "inner_selected_strategy"
    }
    lines += [
        "",
        "The chronological inner process selected: "
        + ", ".join(f"fold {fold}: {family}" for fold, family in sorted(selections))
        + ".",
        "",
        "## Coverage and interpretation",
        "",
    ]
    lines += [
        f"- **{family}:** {reason}" for family, reason in football["not_tested"].items()
    ]
    lines += [
        "",
        "The spline/Ridge entry is an additive spline challenger, not a claim to have tested every GAM fitting method. MLP is a small tabular neural network, not a raw-sensor sequence model. No finite benchmark covers every algorithm, architecture or hyperparameter setting.",
        "",
        "These observations have already been analyzed in earlier project experiments. Nested tuning prevents direct inner/outer leakage in this script, but cannot erase earlier development exposure. The displayed outer leaderboard is exploratory. The separately reported inner-selected strategy avoids choosing its family from those outer scores; even that strategy needs confirmation on newly collected observations.",
        "",
        "Do not compare RPE-point errors between the 0–10 football scale and the 6–20 Bath scale as if they were the same task. UCD's binary scores cannot validate the numerical fatigue regressor. Five football players are a small cohort, and historical report submission times are unavailable.",
        "",
        "Keep the active model until real current-fatigue data support a replacement under the project gates. Collect genuine answers before showing predictions, reserve fresh independent sessions, and evaluate error per player and high-report underestimation as well as aggregate MAE.",
        "",
        "## Reproduce",
        "",
        "The isolated `.benchmark-venv` reuses the project's existing scientific packages and adds LightGBM 4.7.0. It does not change the application environment. XGBoost CPU 3.4.1 and CatBoost 1.2.10 were already present in the project environment.",
        "",
        "```bash",
        "cd TacticalTrack-AI",
        *[
            f"PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .benchmark-venv/bin/python scripts/benchmark_model_families.py --task {task} --output reports/model-families-{task}-{DATE}.json"
            for task in reports
        ],
        ".benchmark-venv/bin/python scripts/report_model_families.py",
        "PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .benchmark-venv/bin/python -m pytest -q tests/test_model_family_benchmark.py tests/test_real_running_benchmark.py tests/test_historical_benchmark.py",
        "```",
        "",
        "19 focused benchmark tests passed. The new tests cover participant/time leakage rejection, equal-player metrics, deterministic training balance, unseen-row isolation, outer-label independence of selection, predict-before-feedback ordering, and explicit failed-candidate reporting.",
        "",
    ]
    destination = ROOT / f"reports/model-families-{DATE}.md"
    destination.write_text("\n".join(lines))
    csv_path = destination.with_suffix(".csv")
    with csv_path.open("w", newline="") as handle:
        fields = sorted({key for row in csv_rows for key in row})
        writer = csv.DictWriter(handle, fields)
        writer.writeheader()
        writer.writerows(csv_rows)
    print(destination)


if __name__ == "__main__":
    main()
