"""Replay the optional correction on reused SoccerMon session exertion outcomes."""

import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from fatigue_dataset import read_package, score_frame
from test_personal_blend_offline import ROOT, TRACK

from tacticaltrack.fatigue_models import RECENT_BLEND, fit_candidate
from tacticaltrack.personal_learning import choose_recent_correction


def replay(person, features):
    ordered = person.sort_values("session_order_start")
    history = ordered.loc[ordered.split.eq("train")]
    # Midnight encodes calendar ordering only. Sensor/report times are unknown.
    choice = choose_recent_correction(
        history.assign(
            player_id=history.participant_id,
            fatigue_0_10=history.target_native,
            session_started_at=history.session_order_start + "T00:00:00Z",
            session_completed_at=history.session_order_end + "T00:00:00Z",
            label_available_at=history.report_order + "T00:00:00Z",
        ),
        features,
    )
    results = []
    for _, session in ordered.loc[ordered.split.eq("test")].groupby(
        "session_id", sort=False
    ):
        cutoff = session.session_order_start.min()
        if max(history.session_order_end.max(), history.report_order.max()) >= cutoff:
            raise ValueError("Training evidence reaches the forecast cutoff")
        train = history.assign(
            player_id=history.participant_id,
            fatigue_0_10=history.target_native,
            session_started_at=history.session_order_start,
        )
        model = fit_candidate((RECENT_BLEND, False, False), train, features, None, None)
        x = session[features]
        original = model.base_.predict(x)
        corrected = model.predict(x)
        results.append(
            pd.DataFrame(
                dict(
                    sample_id=session.sample_id,
                    original=original,
                    corrected=corrected,
                    adaptive=corrected
                    if choice["algorithm"] == RECENT_BLEND
                    else original,
                    **choice,
                    offset=model.recent_offset_,
                    cutoff=cutoff,
                    training_rows=len(train),
                )
            )
        )
        history = pd.concat([history, session])
    return pd.concat(results)


def main():
    data, schema = read_package(ROOT / "data/benchmarks/fatigue-suite-v2")
    spec = schema["tracks"][TRACK]
    data = data.loc[data.track_id.eq(TRACK) & data.benchmark_eligible]
    with ProcessPoolExecutor(5) as pool:
        jobs = [
            pool.submit(replay, person, spec["feature_profiles"]["motion"])
            for _, person in data.groupby("participant_id")
        ]
        forecasts = pd.concat([job.result() for job in jobs]).set_index(
            "sample_id", verify_integrity=True
        )
    test = data.loc[data.split.eq("test")].set_index("sample_id", drop=False)
    if set(forecasts.index) != set(test.index):
        raise ValueError("Incomplete forecast coverage")
    forecasts = forecasts.loc[test.index]
    saved = pd.read_csv(ROOT / "reports/offline-blend-test/predictions.csv")
    reference = saved.loc[saved.method.eq("blend_50_50")].set_index("sample_id")
    np.testing.assert_allclose(
        forecasts.original,
        reference.loc[test.index, "prediction_native"],
        atol=1e-10,
        rtol=0,
    )
    scores = {
        name: score_frame(test, forecasts[name].to_numpy(), spec)
        for name in ("original", "corrected", "adaptive")
    }
    output = ROOT / "reports/recent-residual-v2"
    output.mkdir(exist_ok=True)
    forecasts.to_csv(output / "predictions.csv")
    (output / "scores.json").write_text(json.dumps(scores, indent=2) + "\n")
    for name, score in scores.items():
        print(name, score["mae_native"], score["rmse_native"])


if __name__ == "__main__":
    main()
