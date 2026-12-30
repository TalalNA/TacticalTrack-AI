"""Write tables and a standalone learning curve from a completed real-data run."""

import argparse
import csv
import json
from pathlib import Path


def write_report(path):
    report = json.loads(path.read_text())
    results = report["results"]
    methods = sorted(
        {row["method"] for result in results for row in result["full_remainder"]}
    )
    output = path.with_suffix(".md")
    lines = [
        "# Personal calibration percentages — real running data",
        "",
        "All training and test observations are real source-recorded ratings. Every scored runner has personal training/calibration answers. No uncalibrated-player prediction is reported. No serving model or measured-player database is changed.",
        "",
        "Source: [University of Bath BATH-01550](https://researchdata.bath.ac.uk/1550/), Rodriguez Rivadulla et al., CC BY 4.0. The source spreadsheet contains 735 stage ratings from 100 runner IDs. Target: recorded **Borg exertion 6–20**, not current fatigue 0–10.",
        "",
        "## Split and actual training counts",
        "",
        "For each runner, sort the recorded stages in their documented increasing-speed order. Use `ceil(number_of_ratings * fraction)` earliest answers for training/calibration and freeze the model. Predict all remaining stages without using their answers to update parameters. There are no overlapping raw windows in this stage-summary experiment.",
        "",
        "The source has only 3–12 ratings per runner. Fractions are percentages of observed ratings, not elapsed time, and must be rounded to whole answers. At 10%, 98 runners have one answer or a constant training target: personal-only algorithms explicitly fall back to that observed personal mean instead of pretending to have learned a relationship.",
        "",
        "| Requested training | Mean actual training | Answers per runner | Mean answers | Test ratings, whole remainder |",
        "| --- | ---: | --- | ---: | ---: |",
    ]
    for result in results:
        lines.append(
            f"| {result['requested_training_percent']}% | {result['mean_actual_training_percent']:.2f}% | "
            f"{result['calibration_answers_min']}–{result['calibration_answers_max']} | {result['calibration_answers_mean']:.2f} | "
            f"{result['full_remainder'][0]['observations']} |"
        )
    lines += [
        "",
        "## Average absolute error on the full remaining portion",
        "",
        "Lower is better. Units are Borg RPE points. Each runner contributes equally, regardless of their number of stages. A 1.5-point error means a prediction misses the reported exertion by about 1.5 points on average; it is not a percentage accuracy.",
        "",
    ]

    def table(view):
        matrix = [{row["method"]: row for row in result[view]} for result in results]
        out = [
            "| Method | 10% | 20% | 30% | 40% | 50% |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
        for method in methods:
            out.append(
                "| "
                + method
                + " | "
                + " | ".join(
                    f"{values[method]['mae_rpe_points']:.3f}" for values in matrix
                )
                + " |"
            )
        return out

    lines += table("full_remainder")
    lines += [
        "",
        "## Fair learning curve: same final stages at every percentage",
        "",
        "The full remainder changes with the training percentage. For example, 10% includes easier earlier stages that 50% does not. To measure the benefit of more calibration on identical observations, also evaluate every frozen model on the same final `N-ceil(N*0.5)` stages. Every entry below evaluates **342 ratings from the same 100 runners**.",
        "",
    ]
    lines += table("common_final_half")
    lines += [
        "",
        "![Learning curves](personal-calibration-percentages-2026-11-18.png)",
        "",
        "## Interpretation",
        "",
        "- Personal-only models learn exclusively from the target runner's prefix. A private tree trained on 1–6 early answers has little evidence and cannot reliably extrapolate beyond the early observed RPE range. The current Random Forest also uses a minimum of three samples per leaf; very small prefixes cannot form meaningful splits.",
        "- Shared-plus-personal models first fit a starting model on the other 99 runners, excluding the target runner completely. They then learn that runner's own correction or weights from the chosen personal prefix. These models do **not** score an uncalibrated player.",
        "- The simple personal speed trend is an extrapolation control. It learns an intercept and slope from earlier personal speed/RPE pairs; with only one answer it explicitly uses a constant fallback. Its favorable 40–50% result is specific to an incremental-speed protocol and does not establish that linear models are best for football's changing workloads.",
        "- Fixed settings are used throughout. No test answers tune hyperparameters or update the frozen models. Tree weights retain the earlier conservative bounds and objective; the faster numerical solver was checked against the original constrained optimizer, including a 250-tree real-data calibration case.",
        "- A nominal 50% here means only 2–6 answers, averaging 3.93 per runner. This is not sufficient evidence for production calibration or a claim that 50% is an optimal training requirement.",
        "- Within-test later-stage prediction does not establish accuracy on independent later-day sessions. Higher speed and accumulated exercise are confounded by this experiment. No missing distance, sprint duration or IMU was invented; inputs are speed, height and weight.",
        "- These are repeated exploratory uses of the same real dataset. Differences are descriptive, without a significance claim. Do not replace a serving model based on this table alone.",
        "",
        "## Reproduce",
        "",
        "```bash",
        "cd TacticalTrack-AI",
        "OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python scripts/benchmark_personal_percentages.py --output reports/personal-calibration-percentages-rerun.json",
        ".venv/bin/python scripts/report_personal_percentages.py reports/personal-calibration-percentages-rerun.json",
        ".venv/bin/python -m pytest -q tests/test_personal_percentage_benchmark.py",
        "```",
        "",
        f"Full predictions, per-runner errors, actual split stages, fallback counts and the source checksum: [{path.name}]({path.name}). The adjacent CSV contains MAE, RMSE, signed bias and within-one-point fraction for every method, percentage and evaluation scope.",
    ]
    # Use the selected report's basename for all artifacts, including reruns.
    lines = [
        line.replace(
            "personal-calibration-percentages-2026-11-18.png",
            path.with_suffix(".png").name,
        )
        for line in lines
    ]
    output.write_text("\n".join(lines) + "\n")
    with path.with_suffix(".csv").open("w", newline="") as handle:
        fields = [
            "requested_training_percent",
            "mean_actual_training_percent",
            "scope",
            "method",
            "mae_rpe_points",
            "rmse_rpe_points",
            "within_one_point_fraction",
            "bias_rpe_points",
            "participants",
            "observations",
        ]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for result in results:
            for scope in ["full_remainder", "common_final_half"]:
                for row in result[scope]:
                    writer.writerow(
                        {
                            "requested_training_percent": result[
                                "requested_training_percent"
                            ],
                            "mean_actual_training_percent": result[
                                "mean_actual_training_percent"
                            ],
                            "scope": scope,
                            **{key: row[key] for key in fields[3:]},
                        }
                    )
    plot(report, path)
    print(output)


def plot(report, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    results = report["results"]
    fractions = [result["requested_training_percent"] for result in results]
    matrix = [
        {row["method"]: row["mae_rpe_points"] for row in result["common_final_half"]}
        for result in results
    ]
    groups = [
        (
            "Trained only on that runner",
            [
                ("personal/random_forest", "Random Forest"),
                ("personal/ridge", "Ridge"),
                ("personal/catboost", "CatBoost"),
                ("personal/linear_speed_trend", "Personal speed trend"),
            ],
        ),
        (
            "Shared starting model + personal calibration",
            [
                ("shared_personal_correction/ridge", "Ridge + personal correction"),
                (
                    "shared_personal_correction/random_forest",
                    "Forest + personal correction",
                ),
                ("shared_personal_tree_weights/random_forest", "Personal tree weights"),
                (
                    "shared_tree_weights_plus_personal_correction/random_forest",
                    "Weights + personal correction",
                ),
            ],
        ),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for axis, (title, methods) in zip(axes, groups):
        for method, label in methods:
            axis.plot(
                fractions,
                [values[method] for values in matrix],
                marker="o",
                label=label,
            )
        axis.set(
            title=title,
            xlabel="Requested personal training share (%)",
            ylabel="Mean absolute error (Borg 6–20 points)",
        )
        axis.set_xticks(fractions)
        axis.set_ylim(bottom=0)
        axis.grid(alpha=0.25)
        axis.legend(fontsize=8)
    fig.suptitle(
        "Real running records: predict the same final stages at every training share"
    )
    fig.text(
        0.5,
        0.01,
        "100 runners · 342 common test ratings · rounded whole-answer prefixes · different y-axis scales",
        ha="center",
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    fig.savefig(path.with_suffix(".png"), dpi=160)
    fig.savefig(path.with_suffix(".svg"))
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    write_report(parser.parse_args().report)
