"""Correct the no-intercept BayesianRidge candidate without refitting other models."""

import argparse

import benchmark_fatigue_extended as extra
from benchmark_fatigue_suite import DEFAULT_DATA
from benchmark_model_families import regression_specs


def corrected_registry():
    return {"bayesian_ridge": regression_specs()["bayesian_ridge"]}


if __name__ == "__main__":
    extra.registry = corrected_registry
    for track in [
        "fatigueset_physical_vas",
        "geofatigue_modified_borg",
        "pmdata_daily_wellness",
        "luo_daily_fatigue_vas",
        "soccermon_session_rpe",
    ]:
        extra.run(
            argparse.Namespace(
                track=track,
                dataset=str(DEFAULT_DATA),
                output=str(extra.DEFAULT_OUT / "bayesian-correction"),
            )
        )
