"""Convert labeled processed telemetry to features and create demo data."""

import csv
import json
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd

from tacticaltrack.features import (
    LABELS,
    WINDOW_SECONDS,
    Measurement,
    extract_model_features,
)

SAMPLE_COLUMNS = list(Measurement.model_fields)


def prepare(source: Path, destination: Path, stride_seconds: float = 30) -> int:
    if not np.isfinite(stride_seconds) or stride_seconds <= 0:
        raise ValueError("Stride must be finite and positive.")
    frame = pd.read_csv(source, dtype={"player_id": str, "session_id": str})
    required = [
        "player_id",
        "session_id",
        "label",
        "height_cm",
        "weight_kg",
        *SAMPLE_COLUMNS,
    ]
    missing = set(required) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing telemetry columns: {sorted(missing)}")
    if frame.empty or frame[required].isna().any().any():
        raise ValueError("Telemetry must contain complete, non-empty rows.")
    if not set(frame.label).issubset(LABELS):
        raise ValueError(f"Labels must use {LABELS}.")
    rows = []
    skipped = 0
    for (player, session), group in frame.groupby(
        ["player_id", "session_id"], sort=False
    ):
        if group.height_cm.nunique() != 1 or group.weight_kg.nunique() != 1:
            raise ValueError(
                "Height and weight must be constant within a recorded session."
            )
        samples = [
            Measurement.model_validate(row)
            for row in group[SAMPLE_COLUMNS].to_dict("records")
        ]
        if any(b.timestamp_s <= a.timestamp_s for a, b in zip(samples, samples[1:])):
            raise ValueError(
                f"Non-increasing timestamps for player {player}, session {session}."
            )
        if any(
            b.total_distance_m < a.total_distance_m
            for a, b in zip(samples, samples[1:])
        ):
            raise ValueError(
                f"Distance reset for player {player}, session {session}; use a new session ID."
            )
        if "data_kind" in group and group.data_kind.nunique(dropna=False) != 1:
            raise ValueError("Do not mix data kinds within a player session.")
        window = deque()
        next_end = samples[0].timestamp_s + WINDOW_SECONDS
        for sample, label in zip(samples, group.label, strict=True):
            window.append((sample, label))
            while (
                window
                and window[0][0].timestamp_s < sample.timestamp_s - WINDOW_SECONDS
            ):
                window.popleft()
            if sample.timestamp_s < next_end:
                continue
            next_end = sample.timestamp_s + stride_seconds
            # Ground truth must describe the entire window, not a later RPE report
            # silently copied backwards across an entire session.
            if len({label for _, label in window}) != 1:
                skipped += 1
                continue
            try:
                features = extract_model_features(
                    [point for point, _ in window],
                    group.height_cm.iloc[0],
                    group.weight_kg.iloc[0],
                )
            except ValueError:
                skipped += 1
                continue
            row = {
                "player_id": player,
                "session_id": session,
                "label": label,
                **features,
            }
            if "data_kind" in group:
                row["data_kind"] = group.data_kind.iloc[0]
            rows.append(row)
    if not rows:
        raise ValueError(
            "No valid windows. Check durations, label alignment, timestamps and gaps."
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(destination, index=False)
    print(
        f"Prepared {len(rows)} windows; skipped {skipped} mixed-label or invalid windows."
    )
    return len(rows)


def generate_demo(directory: Path) -> Path:
    """Artificial class patterns for testing plumbing, never field validation."""
    directory.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    rows = []
    example_samples = []
    for session in range(1, 13):
        timestamp = 0
        distance = 0.0
        for label in rng.permutation(LABELS):
            baseline = {"Normal": 4.5, "Moderate": 3.1, "High": 1.7}[label]
            amplitude = {"Normal": 1.5, "Moderate": 0.9, "High": 0.4}[label]
            previous_speed = baseline
            for step in range(181):
                speed = float(
                    np.clip(
                        baseline + amplitude * np.sin(step / 4) + rng.normal(0, 0.25),
                        0,
                        10,
                    )
                )
                acceleration = speed - previous_speed
                if timestamp > 0:
                    distance += speed
                point = {
                    "timestamp_s": timestamp,
                    "speed_mps": round(speed, 5),
                    "total_distance_m": round(distance, 5),
                    "linear_acceleration_mps2": round(acceleration, 5),
                }
                rows.append(
                    {
                        "player_id": "1",
                        "session_id": f"demo-{session}",
                        "height_cm": 180,
                        "weight_kg": 75,
                        "label": str(label),
                        "data_kind": "synthetic",
                        **point,
                    }
                )
                if session == 1 and len(example_samples) < 31:
                    example_samples.append(point)
                previous_speed = speed
                timestamp += 1
    destination = directory / "telemetry.csv"
    with destination.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    request = {
        "player_id": "1",
        "session_id": "demo-session",
        "samples": example_samples,
    }
    (directory / "request.json").write_text(json.dumps(request, indent=2) + "\n")
    return destination
