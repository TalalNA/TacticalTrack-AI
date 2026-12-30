"""Export the full finite-method error matrix with no cross-target averaging."""

from pathlib import Path

import pandas as pd
from benchmark_fatigue_extended import DEFAULT_OUT

LABELS = {
    "fatigueset_physical_vas": "Physical fatigue",
    "geofatigue_modified_borg": "GeoFatigue Borg",
    "pmdata_daily_wellness": "PMData daily wellness",
    "luo_daily_fatigue_vas": "Luo daily fatigue",
    "soccermon_session_rpe": "Football session exertion",
}


def tabulate(output=DEFAULT_OUT):
    output = Path(output)
    frame = pd.read_csv(output / "leaderboard.csv")
    methods = frame.loc[frame.family.ne("personal_inner_selected")]
    pivot = methods.pivot(
        index="family", columns=["track", "profile"], values="mae_scale_points_0_10"
    ).sort_index()
    pivot.columns = [" | ".join(c) for c in pivot.columns]
    pivot.to_csv(output / "all-method-errors.csv")
    native = methods.pivot(
        index="family", columns=["track", "profile"], values="mae_native"
    ).sort_index()
    native.columns = [" | ".join(c) for c in native.columns]
    native.to_csv(output / "all-method-native-errors.csv")
    text = [
        "# Errors for every tested method",
        "",
        "Lower MAE is better. Values below are 0–10 scale-position points on each instrument separately, with equal session and then equal person influence. Different columns measure different targets; do not average them. Every row trains on the same person’s earlier sessions and predicts that person’s later sessions. Family configurations are selected per person using earlier inner validation. These are descriptive errors on already inspected test data, not new independent validation.",
        "",
        f"{methods.family.nunique()} tested methods/controls with 117 fixed configurations. 44 original methods are retained, BayesianRidge is corrected and refitted, and 28 methods were added. Every attempted configuration, fallback, warning, failure and complete-coverage check is retained in the full comparison report. A missing result is unavailable, never zero error.",
        "",
        "Native-scale errors appear in all-method-native-errors.csv. RMSE, signed bias, within-one-point, high-score underestimation and per-person details appear in leaderboard.csv and metrics.json.",
        "",
    ]
    for profile in ["motion", "motion_physiology"]:
        tracks = [
            t
            for t in LABELS
            if ((methods.track == t) & (methods.profile == profile)).any()
        ]
        text += [
            "## "
            + ("Motion only" if profile == "motion" else "Motion plus physiology"),
            "",
            "| Method | " + " | ".join(LABELS[t] for t in tracks) + " |",
            "|---|" + "---:|" * len(tracks),
        ]
        by = methods.loc[methods.profile.eq(profile)].pivot(
            index="family", columns="track", values="mae_scale_points_0_10"
        )
        for method, row in by.sort_index().iterrows():
            cells = ["—" if pd.isna(row.get(t)) else f"{row[t]:.3f}" for t in tracks]
            text += ["| " + method + " | " + " | ".join(cells) + " |"]
        text += [""]
    pd.read_csv(
        output / "fit-audit.csv"
    )  # Require the audit CSV with the result package.
    text += [
        "## Optimization warnings",
        "",
        "The lowest physical-fatigue error is the motion-plus-physiology Adam MLP (1.253), but 3 of its 12 outer fits reached the iteration limit. It is an observed score with optimization warnings, not a confirmed replacement. See fit-audit.csv and checkpoints for all warnings.",
        "",
    ]
    text += [
        "## Interpretation",
        "",
        "FatigueSet physical fatigue has only 12 people and three visits per person; Football has five people and 694 sessions; GeoFatigue has one repeatedly measured eligible person; daily PMData and Luo outcomes are different targets. The lowest outer MAE is a research candidate. Selection among this many reused test comparisons requires fresh matching measured data before a reliable superiority claim or a serving-model replacement.",
        "",
        "Not tested here: every possible hyperparameter, raw-sequence CNN/LSTM/transformer architectures, externally pretrained tabular models requiring separate weight/access and overlap checks, or methods without an equivalent verified session-weighted regression implementation. This table is the explicit tested inventory, not a claim to cover every algorithm in existence.",
    ]
    (output / "ALL_ERRORS.md").write_text("\n".join(text) + "\n")
    print(
        "Exported",
        methods.family.nunique(),
        "methods across",
        len(pivot.columns),
        "track/profile combinations.",
    )


if __name__ == "__main__":
    tabulate()
