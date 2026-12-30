"""Export matched adaptive/frozen metrics and a standalone scientific plot."""

import argparse
import csv
import json
from pathlib import Path


def export(path):
    report = json.loads(path.read_text())
    fields = [
        "initial_training_percent",
        "scope",
        "mode",
        "method",
        "mae_0_10",
        "rmse_0_10",
        "within_one_point_fraction",
        "bias_0_10",
        "players",
        "sessions",
    ]
    with path.with_suffix(".csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for result in report["results"]:
            for scope in ["full_remainder", "common_final_half"]:
                for mode in ["adaptive", "frozen"]:
                    for row in result[scope][mode]:
                        writer.writerow(
                            {
                                "initial_training_percent": result[
                                    "initial_training_percent"
                                ],
                                "scope": scope,
                                "mode": mode,
                                **{k: row[k] for k in fields[3:]},
                            }
                        )
    comparison_fields = [
        "initial_training_percent",
        "scope",
        "method",
        "adaptive_mae",
        "frozen_mae",
        "mae_change",
        "relative_error_reduction_percent",
        "improved_players",
        "worsened_players",
        "tied_players",
    ]
    with path.with_name(path.stem + "-paired.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=comparison_fields)
        writer.writeheader()
        for result in report["results"]:
            for scope in ["full_remainder", "common_final_half"]:
                for row in result[scope]["paired"]:
                    writer.writerow(
                        {
                            "initial_training_percent": result[
                                "initial_training_percent"
                            ],
                            "scope": scope,
                            **{k: row[k] for k in comparison_fields[2:]},
                        }
                    )
    plot(report, path)
    notes = path.with_suffix(".md")
    text = notes.read_text()
    if "## Exports and figure" not in text:
        notes.write_text(
            text
            + f"\n## Exports and figure\n\n![Matched learning curves]({path.with_suffix('.png').name})\n\n[CSV metrics]({path.with_suffix('.csv').name}) · [Paired changes]({path.stem}-paired.csv) · [SVG figure]({path.with_suffix('.svg').name})\n"
        )
    print("Exported", notes)


def plot(report, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    fractions = [r["initial_training_percent"] for r in report["results"]]
    labels = [
        ("personal/random_forest", "Personal Random Forest"),
        ("personal/ridge", "Personal Ridge"),
        ("personal/catboost", "Personal CatBoost"),
    ]
    for method, label in labels:
        for mode, style in [("frozen", "-"), ("adaptive", "--")]:
            values = [
                next(
                    s["mae_0_10"]
                    for s in r["full_remainder"][mode]
                    if s["method"] == method
                )
                for r in report["results"]
            ]
            axes[0].plot(
                fractions, values, linestyle=style, marker="o", label=label + " " + mode
            )
    axes[0].set(
        title="All later sessions after the starting calibration",
        xlabel="Initial personal calibration (%)",
        ylabel="Mean absolute error (0–10 RPE points)",
        xticks=fractions,
        ylim=(0, None),
    )
    axes[0].legend(fontsize=7)
    names = [
        *labels,
        (
            "shared_personal_tree_weights/random_forest",
            "Shared forest +\npersonal weights",
        ),
        ("personal/mean", "Personal mean"),
    ]
    last = report["results"][-1]["common_final_half"]
    x = np.arange(len(names))
    for mode, shift, color in [
        ("frozen", -0.18, "#537da4"),
        ("adaptive", 0.18, "#ca7b35"),
    ]:
        values = [
            next(s["mae_0_10"] for s in last[mode] if s["method"] == method)
            for method, _ in names
        ]
        axes[1].bar(x + shift, values, width=0.36, color=color, label=mode)
    axes[1].set(
        title="Same final 346 sessions: frozen 50% vs adaptive",
        ylabel="Mean absolute error (0–10 RPE points)",
        ylim=(0, None),
    )
    axes[1].set_xticks(
        x,
        [label.replace("Personal ", "") for _, label in names],
        rotation=20,
        ha="right",
        fontsize=8,
    )
    axes[1].legend(fontsize=8)
    for axis in axes:
        axis.grid(axis="y", alpha=0.25)
    fig.suptitle(
        "Continuous personal feedback versus frozen models — same real SoccerMon dataset"
    )
    fig.text(
        0.5,
        0.01,
        "694 accepted sessions · five players · predict before revealing each answer · whole-session exertion, not instantaneous fatigue",
        ha="center",
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    fig.savefig(path.with_suffix(".png"), dpi=160)
    fig.savefig(path.with_suffix(".svg"))
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    export(parser.parse_args().report)
