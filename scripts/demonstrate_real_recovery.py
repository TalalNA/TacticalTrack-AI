"""Replay real movement through recovery inputs without inventing fatigue labels.

No serving model/store is loaded or changed. The selected recording contains
an observed low-speed interval; it is not asserted to be a half-time break.
Selection was for visibility of effort/recovery inputs, not model evaluation.
"""

import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from prepare_longitudinal_soccermon import recording_seconds

from tacticaltrack.recovery import movement_recovery_features

ROOT = Path(__file__).resolve().parents[1]


def update_replay_data(content, payload, config):
    """Refresh JSON on first generation AND reruns of an existing replay.

    Replacing placeholder text only works once; subsequent demonstrations must
    update the actual script contents too, without overwriting the controls.
    """
    for marker, value in [
        (r'\bid="tt-recovery-data"', payload),
        (r"\bdata-viz-chart\b", config),
    ]:
        pattern = rf"(<script\b[^>]*{marker}[^>]*>)[\s\S]*?(</script>)"
        encoded = json.dumps(value, allow_nan=False).replace("<", "\\u003c")
        content, count = re.subn(
            pattern,
            lambda match: match[1] + encoded + match[2],
            content,
        )
        if count != 1:
            raise ValueError("Expected exactly one replay data and chart script.")
    return content


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("recording", type=Path, help="SoccerMon session parquet file")
    path = parser.parse_args().recording
    table = pq.read_table(path, columns=["time", "speed"])
    speed = (
        pd.DataFrame(
            {
                "second": recording_seconds(table["time"]),
                "speed": table["speed"].to_numpy(),
            }
        )
        .groupby("second", sort=True)
        .speed.median()
    )
    speed = speed.loc[speed.between(0, 15) & np.isfinite(speed.index)]
    t, v = speed.index.to_numpy(float), speed.to_numpy(float)
    t -= t[0]
    indices = sorted(
        set(np.searchsorted(t, np.arange(30, t[-1], 30), side="right") - 1)
        | {len(t) - 1}
    )
    rows = []
    for index in indices:
        if index < 1:
            continue
        features = movement_recovery_features(
            t[: index + 1], v[: index + 1], high_speed_mps=5.5
        )
        rows.append(
            {
                "elapsed_s": float(t[index]),
                "speed_kmh": float(v[index] * 3.6),
                "motion": "Standing / very slow"
                if v[index] < 0.5
                else "Walking / low speed"
                if v[index] < 2
                else "High-speed movement"
                if v[index] >= 5.5
                else "Moving",
                "observed_low_activity_streak_s": features[
                    "current_low_activity_streak_s"
                ],
                "observed_stationary_streak_s": features["current_stationary_streak_s"],
                "memory_60s": features["recovery_60s_effort_memory_m2_s2"],
                "memory_300s": features["recovery_300s_effort_memory_m2_s2"],
                "memory_900s": features["recovery_900s_effort_memory_m2_s2"],
                "coverage_300s": features["recovery_300s_coverage_ratio"],
                "unknown_s": features["history_unknown_s"],
                "predicted_current_fatigue_0_10": None,
            }
        )
    # Show an actual point during the long low-speed interval. No labels or
    # inferred fatigue are used to select this presentation-only starting point.
    default = min(range(len(rows)), key=lambda i: abs(rows[i]["elapsed_s"] - 5700))
    payload = {
        "source": str(path.relative_to(ROOT)),
        "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "source_url": "https://zenodo.org/records/10033832",
        "license": "CC BY 4.0",
        "source_date": "2020-06-24",
        "data_origin": "real_public_sensor_recording",
        "fatigue_predictions_available": False,
        "reason": "No personal model trained on matching real current-fatigue/recovery answers is available. Session RPE is not used as live fatigue.",
        "model_fits": 0,
        "fictional_labels": 0,
        "default_index": default,
        "rows": rows,
    }
    out = ROOT / "reports/real-recovery-demonstration-2026-11-18.json"
    out.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    pd.DataFrame(rows).to_csv(out.with_suffix(".csv"), index=False)
    # Chart rows preserve nulls, observed zeros and absolute recording time.
    chart_rows = [
        [r["elapsed_s"] / 60, r["memory_60s"], r["memory_300s"], r["memory_900s"]]
        for r in rows
    ]
    config = {
        "id": "real-recovery-history",
        "title": "Prior effort through movement and rest",
        "description": "Real SoccerMon sensor replay. Filtered squared-speed inputs, not predicted fatigue.",
        "height": 280,
        "columns": [
            "Minute",
            "60-second memory",
            "5-minute memory",
            "15-minute memory",
        ],
        "rows": chart_rows[: default + 1],
        "spec": {
            "type": "line",
            "x": "Minute",
            "y": ["60-second memory", "5-minute memory", "15-minute memory"],
            "xLabel": "Minutes from recording start",
            "yLabel": "Workload memory (m²/s²)",
            "xDomain": [0, rows[-1]["elapsed_s"] / 60],
            "yDomain": [0, float(np.ceil(max(max(r[1:]) for r in chart_rows)))],
            "showLegend": True,
            "valueFormat": {"style": "decimal", "maximumFractionDigits": 2},
        },
    }
    html = ROOT / "reports/real-recovery-replay.html"
    if html.exists():
        html.write_text(update_replay_data(html.read_text(), payload, config))
    for name, end in [("first", 1), ("last", len(rows))]:
        (ROOT / f"reports/real-recovery-chart-{name}.json").write_text(
            json.dumps({**config, "rows": chart_rows[:end]}, allow_nan=False)
        )
    print(
        json.dumps(
            {
                "snapshots": len(rows),
                "duration_minutes": t[-1] / 60,
                "model_fits": 0,
                "fictional_labels": 0,
                "selected_point": rows[default],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
