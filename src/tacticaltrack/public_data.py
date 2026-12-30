"""Reproducible, bounded SoccerMon subset download and session-report pairing."""

import collections
import hashlib
import io
import json
import random
import struct
import time
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path, PurePosixPath

import httpx
import numpy as np
import pandas as pd

from tacticaltrack.hardware import (
    HARDWARE_FEATURE_VERSION,
    POSITION_FEATURES,
    motion_features,
)
from tacticaltrack.regression import train_report_model

RECORD_URL = "https://zenodo.org/api/records/10033832"
DATASET_DOI = "https://doi.org/10.5281/zenodo.10033832"


class RangeReader(io.RawIOBase):
    def __init__(self, client, url, size):
        self.client, self.url, self.size, self.pos = client, url, size, 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = (
            offset
            if whence == 0
            else (self.pos + offset if whence == 1 else self.size + offset)
        )
        return self.pos

    def read(self, n=-1):
        n = self.size - self.pos if n < 0 else min(n, self.size - self.pos)
        if n <= 0:
            return b""
        data = self.read_range(self.pos, n)
        self.pos += len(data)
        return data

    def read_range(self, start, length):
        if length > 64_000_000 or start < 0 or start + length > self.size:
            raise ValueError("Archive range exceeds the bounded download limit.")
        end = start + length - 1
        for attempt in range(3):
            try:
                with self.client.stream(
                    "GET", self.url, headers={"Range": f"bytes={start}-{end}"}
                ) as response:
                    if (
                        response.status_code != 206
                        or response.headers.get("content-range")
                        != f"bytes {start}-{end}/{self.size}"
                    ):
                        raise ValueError(
                            "Server did not honor the exact requested range; refusing a full archive download."
                        )
                    data = response.read()
                    if len(data) != length:
                        raise ValueError("Incomplete range download.")
                    return data
            except (httpx.HTTPError, ValueError):
                if attempt == 2:
                    raise
                time.sleep(0.5 * (attempt + 1))

    def member(self, entry):
        header = self.read_range(entry.header_offset, 30)
        if header[:4] != b"PK\x03\x04":
            raise ValueError("Invalid local ZIP header.")
        filename_length, extra_length = struct.unpack_from("<HH", header, 26)
        offset = entry.header_offset + 30 + filename_length + extra_length
        compressed = self.read_range(offset, entry.compress_size)
        if entry.compress_type == zipfile.ZIP_DEFLATED:
            data = zlib.decompress(compressed, -15)
        elif entry.compress_type == zipfile.ZIP_STORED:
            data = compressed
        else:
            raise ValueError("Unsupported compression method.")
        if len(data) != entry.file_size or zlib.crc32(data) != entry.CRC:
            raise ValueError("ZIP member failed size or CRC verification.")
        return data


def read_soccermon_session(path):
    frame = pd.read_parquet(
        path, columns=["time", "speed", "lat", "lon", "num_satellites"]
    )
    frame["timestamp_s"] = pd.to_timedelta(frame.time).dt.total_seconds()
    # Repeated GPS fixes accompany higher-rate IMU rows. Collapse to synchronized
    # 1 Hz medians instead of treating all rows as independent GPS positions.
    frame["second"] = np.floor(frame.timestamp_s)
    frame = frame.groupby("second", sort=True)[
        ["speed", "lat", "lon", "num_satellites"]
    ].median()
    valid = frame.speed.between(0, 15) & frame.index.to_series().notna()
    frame = frame.loc[valid]
    if len(frame) < 600:
        raise ValueError("Less than ten minutes of GPS observations.")
    position_valid = (
        frame.lat.between(-90, 90)
        & frame.lon.between(-180, 180)
        & frame.num_satellites.ge(4)
        & frame.lat.ne(0)
        & frame.lon.ne(0)
    )
    valid_indices = np.flatnonzero(position_valid.to_numpy())
    if not valid_indices.size:
        raise ValueError("No usable nonzero GPS fixes.")
    origin = valid_indices[0]
    lat, lon = np.radians(frame.lat.to_numpy()), np.radians(frame.lon.to_numpy())
    # Local equirectangular coordinates for rotation-invariant geometry on a pitch.
    x = 6371000 * (lon - lon[origin]) * np.cos(lat[origin])
    y = 6371000 * (lat - lat[origin])
    return motion_features(
        frame.index.to_numpy(),
        frame.speed.to_numpy(),
        x=x,
        y=y,
        position_valid=position_valid.to_numpy(),
    )


def train_public_subset(
    directory: Path, output: Path, max_sessions=64, max_download_mb=600
):
    if output.exists():
        raise ValueError(f"Refusing to overwrite {output}.")
    directory.mkdir(parents=True, exist_ok=True)
    with httpx.Client(follow_redirects=True, timeout=60) as client:
        response = client.get(RECORD_URL)
        response.raise_for_status()
        record = response.json()
        (directory / "zenodo-record.json").write_text(json.dumps(record, indent=2))
        if record["metadata"].get("license", {}).get("id") != "cc-by-4.0":
            raise ValueError(
                "Unexpected dataset license; inspect the source before use."
            )
        files = {f["key"]: f for f in record["files"]}
        subjective = files["subjective.zip"]
        subjective_path = directory / "subjective.zip"
        if not subjective_path.exists():
            response = client.get(subjective["links"]["self"])
            response.raise_for_status()
            subjective_path.write_bytes(response.content)
        raw_subjective = subjective_path.read_bytes()
        expected_md5 = subjective["checksum"].split(":")[-1]
        if hashlib.md5(raw_subjective).hexdigest() != expected_md5:
            raise ValueError("Subjective archive checksum mismatch.")
        with zipfile.ZipFile(io.BytesIO(raw_subjective)) as archive:
            reports = json.loads(archive.read("subjective/training-load/session.json"))
        unique = {}
        for player, entries in reports.items():
            dates = collections.defaultdict(list)
            for report in entries:
                dates[
                    datetime.strptime(report["date"], "%d.%m.%Y").date().isoformat()
                ].append(report)
            for day, entries in dates.items():
                # Without a unique report, session pairing would be ambiguous.
                if (
                    len(entries) == 1
                    and 0 <= entries[0]["rpe"] <= 10
                    and entries[0]["duration"] >= 20
                ):
                    unique[player, day] = entries[0]
        objective = files["objective-TeamA-2020.zip"]
        reader = RangeReader(client, objective["links"]["self"], objective["size"])
        with zipfile.ZipFile(reader) as archive:
            candidates = []
            for entry in archive.infolist():
                if not entry.filename.endswith(".parquet"):
                    continue
                stem = PurePosixPath(entry.filename).stem
                day, player = stem[:10], stem[11:]
                if (player, day) in unique:
                    candidates.append((entry, player, day, unique[player, day]))
        # Fixed random order and per-player cap avoid choosing only tiny/easy files.
        random.Random(42).shuffle(candidates)
        selected, per_player = [], collections.Counter()
        budget = 0
        for candidate in candidates:
            entry, player, _, _ = candidate
            if per_player[player] >= 6 or entry.compress_size > 60_000_000:
                continue
            # Selection must remain identical whether files are cached or not.
            cost = entry.compress_size
            if budget + cost > max_download_mb * 1_000_000:
                continue
            selected.append(candidate)
            per_player[player] += 1
            budget += cost
            if len(selected) >= max_sessions:
                break
        print(
            f"Selected {len(selected)} sessions from {len(per_player)} players; download budget {budget / 1e6:.1f} MB.",
            flush=True,
        )
        (directory / "sessions").mkdir(exist_ok=True)

        def process(candidate):
            entry, player, day, report = candidate
            destination = directory / "sessions" / PurePosixPath(entry.filename).name
            try:
                if not destination.exists():
                    content = reader.member(entry)
                    destination.write_bytes(content)
                else:
                    content = destination.read_bytes()
                    if (
                        len(content) != entry.file_size
                        or zlib.crc32(content) != entry.CRC
                    ):
                        raise ValueError("Cached member failed CRC verification.")
                features = read_soccermon_session(destination)
                if any(features[name] is None for name in POSITION_FEATURES):
                    raise ValueError(
                        "Position geometry failed coverage or jump-quality checks."
                    )
                measured_minutes = features["duration_s"] / 60
                if not 0.7 <= measured_minutes / report["duration"] <= 1.3:
                    raise ValueError(
                        "GPS duration differs from the sole report by more than 30%; pairing rejected."
                    )
                row = {
                    "player_id": player,
                    "session_id": day,
                    "source": "sensor",
                    "feature_version": HARDWARE_FEATURE_VERSION,
                    "session_rpe_0_10": report["rpe"],
                    **features,
                }
                return {
                    "row": row,
                    "member": entry.filename,
                    "sha256": hashlib.sha256(content).hexdigest(),
                    "reported_duration_min": report["duration"],
                    "measured_duration_min": measured_minutes,
                }
            except (ValueError, OSError, httpx.HTTPError, zlib.error) as error:
                return {"member": entry.filename, "excluded": str(error)}

        results = []
        with ThreadPoolExecutor(max_workers=4) as pool:
            for index, result in enumerate(pool.map(process, selected), 1):
                results.append(result)
                print(
                    f"{index}/{len(selected)}: "
                    + (
                        "accepted"
                        if "row" in result
                        else "excluded: " + result["excluded"]
                    ),
                    flush=True,
                )
        rows = [r["row"] for r in results if "row" in r]
        table = directory / "session-features.csv"
        pd.DataFrame(rows).to_csv(table, index=False)
        manifest = {
            "dataset": "SoccerMon",
            "doi": DATASET_DOI,
            "license": "CC-BY-4.0",
            "citation": "Midoglu et al. (2024), Scientific Data 11:553, doi:10.1038/s41597-024-03386-x",
            "archive": objective["key"],
            "archive_checksum_not_fully_verified": True,
            "member_integrity": "ZIP CRC32 plus local SHA256; only selected members downloaded",
            "subjective_archive_verified": True,
            "seed": 42,
            "selected_sessions": len(selected),
            "accepted_sessions": len(rows),
            "selection": "fixed random order, maximum six per player",
            "pairing": "anonymized filename ID + date; only one report per player/date; duration ratio 0.7–1.3",
            "label_scope": "whole-session post-session RPE, never instantaneous fatigue",
            "results": [{k: v for k, v in r.items() if k != "row"} for r in results],
        }
        (directory / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    if not rows:
        raise ValueError("No usable sessions. See manifest exclusions.")
    return train_report_model(
        table,
        output,
        task="session_exertion",
        provenance={k: v for k, v in manifest.items() if k != "results"},
    )
