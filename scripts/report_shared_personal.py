"""Report long-history strategy comparisons; select replay plans on inner data."""

import argparse
import json

import numpy as np
import pandas as pd
from benchmark_fatigue_suite import DEFAULT_DATA
from benchmark_shared_personal import MODES, OUT, long_history, registry
from fatigue_dataset import read_package, score_frame

TRACKS = ["soccermon_session_rpe", "pmdata_daily_wellness", "luo_daily_fatigue_vas"]


def build(tracks=TRACKS):
    data, schema = read_package(DEFAULT_DATA)
    family_order = list(registry())
    indexed = data.set_index("sample_id", drop=False)
    results = []
    predictions = []
    coverage = []
    audits = []
    histories = []
    personal_choices = []
    plans = []
    for track in tracks:
        cohort = long_history(data, track)
        spec = schema["tracks"][track]
        provenance = json.loads((OUT / f"provenance-{track}.json").read_text())
        for profile in spec["feature_profiles"]:
            directory = OUT / "checkpoints" / track / profile
            files = list(directory.glob("*.json"))
            checkpoints = [json.loads(p.read_text()) for p in files]
            if {p["participant"] for p in checkpoints} != set(cohort.participant_id):
                raise ValueError(f"Incomplete {track}/{profile}")
            if any(p["fingerprint"] != provenance["fingerprint"] for p in checkpoints):
                raise ValueError("Stale result")
            expected_test = set(cohort.loc[cohort.split.eq("test"), "sample_id"])
            expected_validation = set(
                cohort.loc[cohort.inner_split.eq("validation"), "sample_id"]
            )
            by = {}
            val_by = {}
            selected_records = []
            choices = {}
            for checkpoint in checkpoints:
                person = checkpoint["participant"]
                audit = checkpoint["audit"]
                histories.append(
                    dict(
                        track=track,
                        profile=profile,
                        participant=person,
                        personal_training_reports=len(audit["outer_personal_ids"]),
                        personal_training_sessions=indexed.loc[
                            audit["outer_personal_ids"], "session_id"
                        ].nunique(),
                        donor_reports=len(audit["outer_donor_ids"]),
                        donor_sessions=audit["outer_donor_sessions"],
                        donor_people=audit["outer_donor_people"],
                        test_reports=len(audit["test_ids"]),
                        inner_cutoff=audit["inner_cutoff"],
                        outer_cutoff=audit["outer_cutoff"],
                    )
                )
                options = []
                for key, r in checkpoint["results"].items():
                    if key.startswith("__attempts__/"):
                        for attempt in r:
                            for fit_kind, info in attempt["fit_audit"].items():
                                audits.append(
                                    dict(
                                        track=track,
                                        profile=profile,
                                        participant=person,
                                        strategy_family=key.split("/", 1)[1],
                                        phase="inner",
                                        config=attempt["config"],
                                        fit_kind=fit_kind,
                                        error=info.get("error"),
                                        warnings=len(info.get("warnings", [])),
                                        fallback=info.get("fallback"),
                                    )
                                )
                        continue
                    mode, family = key.split("/", 1)
                    if "prediction_native" not in r:
                        continue
                    records = [
                        dict(sample_id=i, prediction_native=p)
                        for i, p in zip(
                            audit["test_ids"], r["prediction_native"], strict=True
                        )
                    ]
                    validation = [
                        dict(sample_id=i, prediction_native=p)
                        for i, p in zip(
                            audit["validation_ids"],
                            r["validation_prediction_native"],
                            strict=True,
                        )
                    ]
                    by.setdefault(key, []).extend(records)
                    val_by.setdefault(key, []).extend(validation)
                    options.append(
                        (
                            r["inner_mae"],
                            r["inner_rmse"],
                            MODES.index(mode),
                            family_order.index(family),
                            key,
                            records,
                        )
                    )
                    choices[(person, key)] = dict(
                        config=r["config"], parameter=r["parameter"]
                    )
                    for kind, info in r["outer_audit"].items():
                        error = info.get("error")
                        if error and "personal_fit_not_requested" in error:
                            error = None
                        audits.append(
                            dict(
                                track=track,
                                profile=profile,
                                participant=person,
                                strategy_family=key,
                                phase="outer",
                                config=r["config"],
                                fit_kind=kind,
                                error=error,
                                skipped=bool(
                                    info.get("error")
                                    and "personal_fit_not_requested" in info["error"]
                                ),
                                warnings=len(info.get("warnings", [])),
                                fallback=info.get("fallback"),
                            )
                        )
                selected = min(options)
                selected_records.extend(selected[-1])
                personal_choices.append(
                    dict(
                        track=track,
                        profile=profile,
                        participant=person,
                        strategy_family=selected[-2],
                        inner_mae=selected[0],
                    )
                )
            for mode in MODES:
                for family in registry():
                    key = f"{mode}/{family}"
                    records = by.get(key, [])
                    excluded = mode != "personal" and family in [
                        "last_answer",
                        "recent_session_mean",
                        "exponential_session_mean",
                    ]
                    complete = {
                        r["sample_id"] for r in records
                    } == expected_test and len(records) == len(expected_test)
                    coverage.append(
                        dict(
                            track=track,
                            profile=profile,
                            mode=mode,
                            family=family,
                            expected=len(expected_test),
                            predictions=len(records),
                            complete=complete,
                            not_applicable=excluded,
                        )
                    )
                    if not complete:
                        continue
                    vr = val_by[key]
                    if set(r["sample_id"] for r in vr) != expected_validation:
                        raise ValueError("Incomplete inner predictions")
                    s = score_frame(
                        indexed.loc[[r["sample_id"] for r in records]],
                        [r["prediction_native"] for r in records],
                        spec,
                    )
                    inner = score_frame(
                        indexed.loc[[r["sample_id"] for r in vr]],
                        [r["prediction_native"] for r in vr],
                        spec,
                    )
                    results.append(
                        dict(
                            track=track,
                            profile=profile,
                            mode=mode,
                            family=family,
                            inner_mae=inner["mae_scale_points_0_10"],
                            **s,
                        )
                    )
                    predictions.extend(
                        dict(
                            track=track, profile=profile, mode=mode, family=family, **r
                        )
                        for r in records
                    )
            s = score_frame(
                indexed.loc[[r["sample_id"] for r in selected_records]],
                [r["prediction_native"] for r in selected_records],
                spec,
            )
            results.append(
                dict(
                    track=track,
                    profile=profile,
                    mode="personal_inner_selected_strategy",
                    family="inner_selected",
                    inner_mae=None,
                    **s,
                )
            )
            predictions.extend(
                dict(
                    track=track,
                    profile=profile,
                    mode="personal_inner_selected_strategy",
                    family="inner_selected",
                    **r,
                )
                for r in selected_records
            )
            # Plan choices are completely determined by earlier validation, not outer MAE.
            local = [
                r
                for r in results
                if r["track"] == track
                and r["profile"] == profile
                and r["inner_mae"] is not None
            ]
            selected = min(local, key=lambda r: r["inner_mae"])
            key = f"{selected['mode']}/{selected['family']}"
            plans.append(
                dict(
                    track=track,
                    profile=profile,
                    mode=selected["mode"],
                    family=selected["family"],
                    inner_mae=selected["inner_mae"],
                    config_by_person={
                        p: choices[(p, key)] for p in cohort.participant_id.unique()
                    },
                )
            )
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(coverage).to_csv(OUT / "coverage.csv", index=False)
    pd.DataFrame(audits).to_csv(OUT / "fit-audit.csv", index=False)
    pd.DataFrame(histories).to_csv(OUT / "history-counts.csv", index=False)
    pd.DataFrame(predictions).to_csv(OUT / "outer-predictions.csv", index=False)
    pd.DataFrame(personal_choices).to_csv(
        OUT / "personal-inner-selections.csv", index=False
    )
    (OUT / "metrics.json").write_text(json.dumps(results, indent=2, allow_nan=False))
    flat = pd.DataFrame(
        [{k: v for k, v in r.items() if k != "per_person"} for r in results]
    )
    flat.to_csv(OUT / "leaderboard.csv", index=False)
    eligible = [r for r in results if r["inner_mae"] is not None]
    # Replay one globally earlier-selected strategy per track (profile included).
    replay = []
    decisions = {}
    rng = np.random.default_rng(42)
    for track in tracks:
        candidates = [p for p in plans if p["track"] == track]
        selected = min(candidates, key=lambda p: p["inner_mae"])
        replay.append(selected)
        chosen = next(
            r
            for r in eligible
            if r["track"] == track
            and r["profile"] == selected["profile"]
            and r["mode"] == selected["mode"]
            and r["family"] == selected["family"]
        )
        observed = min(
            [r for r in eligible if r["track"] == track],
            key=lambda r: r["mae_scale_points_0_10"],
        )
        modes = []
        for profile in schema["tracks"][track]["feature_profiles"]:
            for mode in MODES:
                candidates = [
                    r
                    for r in eligible
                    if r["track"] == track
                    and r["profile"] == profile
                    and r["mode"] == mode
                ]
                best = min(candidates, key=lambda r: r["inner_mae"])
                modes.append(
                    {
                        k: best[k]
                        for k in [
                            "profile",
                            "mode",
                            "family",
                            "inner_mae",
                            "mae_scale_points_0_10",
                            "rmse_scale_points_0_10",
                            "mae_native",
                            "within_one_scale_point_fraction",
                            "bias_scale_points_0_10",
                            "high_report_underestimated_over_one_scale_point_fraction",
                        ]
                    }
                )
        ref = next(
            r
            for r in eligible
            if r["track"] == track
            and r["profile"] == selected["profile"]
            and r["mode"] == "personal"
            and r["family"] == "random_forest_current"
        )
        errors = {
            p["participant_id"]: p["mae_scale_points_0_10"] for p in ref["per_person"]
        }
        diff = np.array(
            [
                p["mae_scale_points_0_10"] - errors[p["participant_id"]]
                for p in chosen["per_person"]
            ]
        )
        boot = rng.choice(diff, size=(10000, len(diff)), replace=True).mean(axis=1)
        decisions[track] = dict(
            status="research_only_reused_outer_tests",
            selected_on_inner={
                k: chosen[k]
                for k in [
                    "mode",
                    "family",
                    "profile",
                    "inner_mae",
                    "mae_scale_points_0_10",
                    "rmse_scale_points_0_10",
                    "mae_native",
                ]
            },
            descriptive_outer_best={
                k: observed[k]
                for k in [
                    "mode",
                    "family",
                    "profile",
                    "mae_scale_points_0_10",
                    "rmse_scale_points_0_10",
                    "mae_native",
                ]
            },
            mode_comparison_selected_on_inner=modes,
            selected_vs_personal_current_rf=dict(
                mean_mae_difference=float(diff.mean()),
                paired_person_bootstrap_95_interval=np.quantile(
                    boot, [0.025, 0.975]
                ).tolist(),
                people_better=int((diff < 0).sum()),
                people_worse=int((diff > 0).sum()),
            ),
            participants=len(diff),
            test_reports=chosen["reports"],
        )
    (OUT / "continuous-plan.json").write_text(json.dumps(replay, indent=2))
    (OUT / "research-selection.json").write_text(json.dumps(decisions, indent=2))
    matrix = flat.loc[flat.inner_mae.notna()].pivot(
        index="family",
        columns=["track", "profile", "mode"],
        values="mae_scale_points_0_10",
    )
    matrix.columns = [" | ".join(c) for c in matrix.columns]
    matrix.to_csv(OUT / "all-method-errors.csv")
    lines = [
        "# Long-history known-person training strategies",
        "",
        "Main sport benchmark: 694 SoccerMon sessions from five players. Supporting daily-wellness benchmark: 1,721 independent days / 1,737 reports from sixteen PMData people. Secondary long-history Luo cohort: 213 days from three people. Every scored person has at least 50 independent sessions/days. FatigueSet and GeoFatigue are excluded from this model-selection experiment. This minimum is a fixed history filter, not proof of adequate population size or reliability.",
        "",
        "73 methods/controls and 117 base configurations; three personal-history controls have no shared variant. Four training strategies: personal-only, donor-only shared base, shared base plus regularized personal bias, and shared base plus personal Ridge residual correction. Shared bases exclude the target person. Every forecast is for a person with earlier calibration history; outer tests are later complete sessions, never held-out strangers.",
        "",
        "All original outer test sessions are reserved for all people. A donor must belong to another person’s outer-training prefix, and both its session end and answer order must precede the target’s inner/outer cutoff. Models, imputation/scaling, hyperparameters and corrections use earlier data only. Each independent session has equal training weight; test metrics give each session and then each person equal influence. Missing data remain unavailable in the source and are imputed only using the applicable training fold. Global cohort and per-person selections use inner MAE, then deterministic ties.",
        "",
        "This is a new training-strategy comparison on already inspected historical public observations. The outer tests are consumed, not fresh independent confirmation. Different instruments and sensor inputs remain distinct tracks. SoccerMon predicts whole-session exertion, PMData and Luo daily fatigue; none validates live current-fatigue prediction. Exact SoccerMon answer clocks and donor-label arrival are unverified; earlier-date availability is assumed. Small numbers of independent people limit population conclusions even with many sessions.",
        "",
        "## Earlier-data-selected training strategies",
        "",
        "| Track | Profile | Training strategy | Earlier-selected family | Later-test MAE /10 position | RMSE |",
        "|---|---|---|---|---:|---:|",
    ]
    for track, d in decisions.items():
        for row in d["mode_comparison_selected_on_inner"]:
            lines.append(
                f"| {track} | {row['profile']} | {row['mode']} | {row['family']} | {row['mae_scale_points_0_10']:.3f} | {row['rmse_scale_points_0_10']:.3f} |"
            )
    lines += [
        "",
        "## Descriptive lowest outer errors",
        "",
        "These rows are selected after inspecting the later-test errors. They are research candidates, not independently validated winners.",
        "",
        "| Track | Profile | Strategy | Method | MAE |",
        "|---|---|---|---|---:|",
    ]
    for track, d in decisions.items():
        r = d["descriptive_outer_best"]
        lines.append(
            f"| {track} | {r['profile']} | {r['mode']} | {r['family']} | {r['mae_scale_points_0_10']:.3f} |"
        )
    lines += [
        "",
        "## Full evidence",
        "",
        "- all-method-errors.csv: all 73 methods and available training modes, separately for each track/input profile. Blank history-control shared cells mean not applicable.",
        "- leaderboard.csv and metrics.json: native and converted MAE/RMSE/bias, within-one-point, high-score underestimation and per-person results.",
        "- history-counts.csv: actual donor and personal history sizes for every tested person/profile.",
        "- coverage.csv and fit-audit.csv: unavailable methods, incomplete coverage, errors, warnings and fallback counts. A method must cover the entire fixed cohort to be ranked.",
        "- checkpoints/: exact inner/outer personal and donor IDs, date cutoffs, chosen hyperparameters, correction parameters and predictions.",
        "- research-selection.json: inner-selected and descriptive outer choices; paired-person uncertainty estimates are exploratory and do not correct for searching these models.",
        "- continuous-plan.json: strategy/profile/family/config choices made from earlier validation only, frozen before the subsequent predict–reveal–update replay.",
        "",
        "## Reproduce",
        "",
        "With the isolated .benchmark-venv and PYTHONPATH=src, set OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1. Run scripts/benchmark_shared_personal.py --track TRACK --workers N for each included track; then scripts/report_shared_personal.py. No serving model or measured-player database is changed.",
    ]
    (OUT / "REPORT.md").write_text("\n".join(lines) + "\n")
    print(json.dumps(decisions, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tracks", nargs="+", default=TRACKS)
    args = parser.parse_args()
    build(args.tracks)
