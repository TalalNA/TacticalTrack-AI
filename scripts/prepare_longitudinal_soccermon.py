"""Bounded real SoccerMon extraction for five longitudinal personal cohorts.

Select players by record count only. Never overwrite the frozen public model or
its original feature table. Resume from per-session provenance/quality records.
Each full downloaded ZIP member passes CRC; only original sensor columns needed
for workload extraction are retained locally, with a SHA256 for that subset.
"""

import collections
import hashlib
import io
import json
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path, PurePosixPath

import httpx
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from tacticaltrack.hardware import SPRINT_BAND_SPEED_MPS, motion_features
from tacticaltrack.public_data import RangeReader

ROOT = Path(__file__).resolve().parents[1]
DESTINATION = ROOT / "data/public/soccermon-longitudinal"
SENSOR_COLUMNS = ["time", "speed", "lat", "lon", "num_satellites"]


def recording_seconds(time_values):
    """Exact integer-second bins; use vectorized Arrow for source HH:MM:SS."""
    arrow = isinstance(time_values, (pa.Array, pa.ChunkedArray))
    string_input = (
        pa.types.is_string(time_values.type)
        if arrow
        else (
            pd.api.types.is_object_dtype(time_values.dtype)
            or pd.api.types.is_string_dtype(time_values.dtype)
        )
    )
    if string_input:
        values = time_values if arrow else pa.array(time_values, type=pa.string())
        regular = pc.match_substring_regex(
            values, r"^[0-9]{2}:[0-9]{2}:[0-9]{2}(\.[0-9]+)?$"
        )
        if pc.all(pc.fill_null(regular, False)).as_py():
            parts = [
                pc.cast(
                    pc.utf8_slice_codeunits(values, start=start, stop=start + 2),
                    pa.int64(),
                ).to_numpy()
                for start in [0, 3, 6]
            ]
            hours, minutes, seconds = parts
            if (minutes < 60).all() and (seconds < 60).all():
                return hours * 3600 + minutes * 60 + seconds
    if arrow:
        time_values = pd.Series(time_values.to_pandas())
    return np.floor(pd.to_timedelta(time_values).dt.total_seconds().to_numpy())


def extract_workload(frame, reported_minutes):
    """The existing public 1 Hz GPS processing, plus measured sprint seconds."""
    if isinstance(frame, pa.Table):
        # Keep the hundreds of thousands of source timestamps as native Arrow
        # strings. Materializing them as Python objects is needless overhead;
        # the exact same 1 Hz median aggregation needs only integer time bins.
        seconds = recording_seconds(frame["time"])
        frame = pd.DataFrame(
            {name: frame[name].to_numpy() for name in SENSOR_COLUMNS if name != "time"},
            copy=False,
        )
        frame["second"] = seconds
    else:
        frame = frame.copy()
        frame["second"] = recording_seconds(frame.time)
    frame = frame.groupby("second", sort=True)[
        ["speed", "lat", "lon", "num_satellites"]
    ].median()
    frame = frame.loc[frame.speed.between(0, 15) & np.isfinite(frame.index)]
    if len(frame) < 600:
        raise ValueError("Less than ten minutes of valid GPS speed observations.")
    t = frame.index.to_numpy(float)
    v = frame.speed.to_numpy(float)
    # Position/IMU outputs are optional and None when not measured here. Keep
    # only measured features; do not coerce missing modalities into fake zeros.
    features = {
        name: value
        for name, value in motion_features(t, v).items()
        if value is not None
    }
    duration_minutes = features["duration_s"] / 60
    if not 0.7 <= duration_minutes / reported_minutes <= 1.3:
        raise ValueError(
            "GPS duration differs from sole reported duration by more than 30%."
        )
    dt = np.diff(t)
    supported = (dt > 0) & (dt <= 2)
    observed = float(dt[supported].sum())
    coverage = observed / features["duration_s"]
    if coverage < 0.8:
        raise ValueError(
            "Valid speed intervals cover less than 80% of recording duration."
        )
    # No GPS positions, physiology or cumulative odometer are fabricated.
    # Explicit sprint time is summed across supported intervals, not inferred
    # by multiplying a ratio by elapsed time that could contain missing data.
    features.update(
        session_high_speed_time_s=float(
            dt[supported & (v[1:] >= SPRINT_BAND_SPEED_MPS)].sum()
        ),
        observed_duration_s=observed,
        observed_coverage_ratio=float(coverage),
    )
    if not np.isfinite(list(features.values())).all():
        raise ValueError("Nonfinite sensor-derived workload features.")
    return features


def main():
    pa.set_cpu_count(1)
    DESTINATION.mkdir(parents=True, exist_ok=True)
    (DESTINATION / "sessions").mkdir(exist_ok=True)
    candidates = pd.read_csv(
        ROOT / "reports/soccermon-unambiguous-gps-rating-pairs-2026-11-18.csv"
    )
    counts = candidates.groupby("player_id").size()
    players = sorted(counts[counts >= 200].index)
    selected = candidates.loc[candidates.player_id.isin(players)].sort_values(
        ["session_date", "player_id"]
    )
    if len(players) != 5 or selected.compressed_bytes.sum() > 12_000_000_000:
        raise ValueError("Prespecified five-player / 12 GB download scope has changed.")
    record = json.loads((ROOT / "data/public/soccermon/zenodo-record.json").read_text())
    with zipfile.ZipFile(ROOT / "data/public/soccermon/subjective.zip") as archive:
        reports = json.loads(archive.read("subjective/training-load/session.json"))
    labels = {}
    for player in players:
        by_day = collections.defaultdict(list)
        for row in reports[player]:
            day = pd.to_datetime(row["date"], format="%d.%m.%Y").date().isoformat()
            by_day[day].append(row)
        labels.update(
            {(player, day): rows[0] for day, rows in by_day.items() if len(rows) == 1}
        )
    print(
        f"Selected {len(selected)} candidate sessions / {len(players)} players / {selected.compressed_bytes.sum() / 1e9:.3f} GB compressed",
        flush=True,
    )
    files = {f["key"]: f for f in record["files"]}
    results = []
    with httpx.Client(
        follow_redirects=True, timeout=90, limits=httpx.Limits(max_connections=20)
    ) as client:
        readers, members = {}, {}
        for name in selected.archive.unique():
            f = files[name]
            reader = RangeReader(client, f["links"]["self"], f["size"])
            readers[name] = reader
            with zipfile.ZipFile(reader) as archive:
                for entry in archive.infolist():
                    if entry.filename.endswith(".parquet"):
                        stem = PurePosixPath(entry.filename).stem
                        members[name, stem[11:], stem[:10]] = entry

        def process(row):
            player, day, name = row.player_id, row.session_date, row.archive
            prefix = DESTINATION / "sessions" / f"{day}-{player}"
            status_path = prefix.with_suffix(".json")
            if status_path.exists():
                cached = json.loads(status_path.read_text())
                if cached["status"] in {"accepted", "excluded"}:
                    return cached
            entry = members[name, player, day]
            label = labels[player, day]
            result = {
                "player_id": player,
                "session_date": day,
                "archive": name,
                "member": entry.filename,
                "member_crc32": entry.CRC,
                "compressed_bytes": entry.compress_size,
                "reported_duration_min": label["duration"],
                "session_rpe_0_10": label["rpe"],
            }
            try:
                compact_path = prefix.with_suffix(".parquet")
                if compact_path.exists():
                    frame = pq.read_table(compact_path, use_threads=False)
                    result["download_source"] = "cached_selected_columns"
                else:
                    original = (
                        ROOT
                        / "data/public/soccermon/sessions"
                        / PurePosixPath(entry.filename).name
                    )
                    if original.exists():
                        content = original.read_bytes()
                        if (
                            len(content) != entry.file_size
                            or zlib.crc32(content) != entry.CRC
                        ):
                            raise ValueError(
                                "Original cached member failed size/CRC checks."
                            )
                        result["download_source"] = "original_cached_full_member"
                    else:
                        content = readers[name].member(entry)
                        result["download_source"] = "range_downloaded_full_member"
                    result["full_member_sha256"] = hashlib.sha256(content).hexdigest()
                    frame = pq.read_table(
                        io.BytesIO(content), columns=SENSOR_COLUMNS, use_threads=False
                    )
                    temporary_columns = compact_path.with_suffix(".parquet.tmp")
                    pq.write_table(frame, temporary_columns)
                    temporary_columns.replace(compact_path)
                result["selected_columns_sha256"] = hashlib.sha256(
                    compact_path.read_bytes()
                ).hexdigest()
                features = extract_workload(frame, label["duration"])
                result.update(status="accepted", features=features)
            except (httpx.HTTPError, OSError) as error:
                result.update(status="download_error", reason=str(error))
            except (ValueError, zlib.error) as error:
                result.update(status="excluded", reason=str(error))
            temporary = status_path.with_suffix(".json.tmp")
            temporary.write_text(json.dumps(result, indent=2, allow_nan=False))
            temporary.replace(status_path)
            return result

        with ThreadPoolExecutor(max_workers=12) as pool:
            futures = [
                pool.submit(process, row) for row in selected.itertuples(index=False)
            ]
            for index, future in enumerate(as_completed(futures), 1):
                results.append(future.result())
                if index % 10 == 0 or index == len(selected):
                    statuses = collections.Counter(r["status"] for r in results)
                    print(f"{index}/{len(selected)} {dict(statuses)}", flush=True)
    rows = [
        {
            "player_id": r["player_id"],
            "session_date": r["session_date"],
            "session_rpe_0_10": r["session_rpe_0_10"],
            **r["features"],
        }
        for r in results
        if r["status"] == "accepted"
    ]
    table = pd.DataFrame(rows).sort_values(["player_id", "session_date"])
    table.to_csv(DESTINATION / "session-features.csv", index=False)
    manifest = {
        "dataset": "SoccerMon",
        "source": "https://doi.org/10.5281/zenodo.10033832",
        "license": "CC-BY-4.0",
        "selection": "All unambiguous candidates for the five players with >=200 indexed pairs, selected before sensor processing or model scores.",
        "target": "Whole-session reported exertion 0–10, not instantaneous current fatigue.",
        "feature_contract": "Existing motion_features on 1 Hz speed medians plus explicit supported session sprint seconds and coverage.",
        "sprint_band_speed_mps": SPRINT_BAND_SPEED_MPS,
        "integrity": "Full downloaded member size/CRC verified; full-member SHA256 recorded before retaining selected raw columns only. Entire remote archives not downloaded/checksummed.",
        "players": players,
        "results": results,
    }
    (DESTINATION / "manifest.json").write_text(
        json.dumps(manifest, indent=2, allow_nan=False)
    )
    print(
        "ACCEPTED PER PLAYER", table.groupby("player_id").size().to_dict(), flush=True
    )
    print("SAVED", DESTINATION / "session-features.csv", flush=True)


if __name__ == "__main__":
    main()
