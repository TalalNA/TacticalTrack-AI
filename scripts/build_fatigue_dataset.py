"""Create one provenance-tracked fatigue research package from verified sources.

Each row is a genuine answer with preceding measured sensor features. Separate
instruments remain separate evaluation tracks. No model or athlete store is
modified. Rebuilds are deterministic given the same cached source files.
"""

import argparse
import hashlib
import importlib.metadata
import json
import re
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from fatigue_dataset import (
    assign_personal_splits,
    safe_day_before_report,
    scale_position,
)

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/public/fatigue-discovery"
VERSION = "2.0.0"
TRACKS = {
    "fatigueset_physical_vas": {
        "source_url": "https://www.esense.io/datasets/fatigueset/",
        "native_scale_name": "physical fatigue VAS 0–100",
        "native_min": 0,
        "native_max": 100,
        "higher_native_means_more_fatigue": True,
        "construct": "momentary self-reported physical fatigue",
        "timescale": "three answers per experimental visit",
        "license": "Public original download; explicit dataset license not found in inspected root files; cite the original publication and verify reuse terms.",
        "feature_profiles": {
            "motion": [
                "fs_acc_magnitude_mean_g",
                "fs_acc_magnitude_std_g",
                "fs_acc_peak_mean_g",
            ],
            "motion_physiology": [
                "fs_acc_magnitude_mean_g",
                "fs_acc_magnitude_std_g",
                "fs_acc_peak_mean_g",
                "fs_hr_mean_bpm",
            ],
        },
        "input_window": "Observed chest summaries in the 60 seconds strictly before the physical answer; source reliability flags apply to HR.",
    },
    "geofatigue_modified_borg": {
        "source_url": "https://doi.org/10.5683/SP3/I0KSNR",
        "native_scale_name": "modified Borg 0–10",
        "native_min": 0,
        "native_max": 10,
        "higher_native_means_more_fatigue": True,
        "construct": "modified-Borg report; documentation mixes fatigue and exertion terminology",
        "timescale": "sparse effort/rest reports within visits",
        "license": "Repository API: CC BY 4.0; included README: CC BY-NC-SA 4.0. Resolve discrepancy before redistribution/commercial reuse.",
        "feature_profiles": {
            "motion": [
                "geo_wrist_acc_std_g_mean",
                "geo_wrist_acc_std_g_max",
                "geo_motion_minutes",
            ],
            "motion_physiology": [
                "geo_wrist_acc_std_g_mean",
                "geo_wrist_acc_std_g_max",
                "geo_motion_minutes",
                "geo_pulse_rate_mean_bpm",
            ],
        },
        "input_window": "Completed one-minute wrist summaries inside this visit and within five minutes before the answer; never fill rest GPS/IMU with zero.",
    },
    "pmdata_daily_wellness": {
        "source_url": "https://osf.io/vx4bk/",
        "native_scale_name": "PMSys fatigue/freshness 1–5 (1 tired, 5 fresh)",
        "native_min": 1,
        "native_max": 5,
        "higher_native_means_more_fatigue": False,
        "scale_direction_evidence": "https://home.simula.no/~paalh/students/ThucTuanHoang.pdf (original PMSys developer thesis, wellness anchors)",
        "construct": "daily self-reported wellness fatigue/freshness",
        "timescale": "whole days",
        "license": "CC BY-NC 4.0; verified original repository license.txt",
        "feature_profiles": {
            "motion": [
                "pm_observed_distance_m",
                "pm_sedentary_minutes",
                "pm_very_active_minutes",
                "pm_distance_recorded_minutes",
            ],
            "motion_physiology": [
                "pm_observed_distance_m",
                "pm_sedentary_minutes",
                "pm_very_active_minutes",
                "pm_distance_recorded_minutes",
                "pm_resting_hr_bpm",
            ],
        },
        "input_window": "Latest complete naive-clock sensor day safe under UTC offsets -12..+14, typically one or two calendar days before the report. Require observed nonzero daily activity/sedentary summary evidence. Distance is the covered distance only and stays unavailable below 720 valid minutes; other observed daily summaries remain usable. Recorded coverage does not prove wear time.",
    },
    "luo_daily_fatigue_vas": {
        "source_url": "https://zenodo.org/records/4266157",
        "native_scale_name": "daily fatigue VAS 1–10",
        "native_min": 1,
        "native_max": 10,
        "higher_native_means_more_fatigue": True,
        "construct": "daily self-reported fatigue/tiredness VAS",
        "timescale": "whole days",
        "license": "CC BY 4.0",
        "feature_profiles": {
            "motion": [
                "luo_activity_counts_mean",
                "luo_activity_counts_std",
                "luo_steps_mean_per_record",
                "luo_activity_valid_minutes",
            ],
            "motion_physiology": [
                "luo_activity_counts_mean",
                "luo_activity_counts_std",
                "luo_steps_mean_per_record",
                "luo_activity_valid_minutes",
                "luo_hr_mean_bpm",
                "luo_resp_mean_brpm",
            ],
        },
        "input_window": "Explicit report timezone converted to UTC. Sensor clocks remain unspecified: use a conservatively lagged complete day safe under offsets -12..+14, with at least 288 valid activity-count minutes. No same-day moment-level alignment is claimed.",
    },
}


SOCCER_FEATURES = [
    "duration_s",
    "distance_from_speed_m",
    "mean_speed_mps",
    "max_speed_mps",
    "p95_speed_mps",
    "speed_std_mps",
    "stationary_ratio",
    "walking_ratio",
    "jogging_ratio",
    "running_ratio",
    "sprinting_ratio",
    "mean_positive_acceleration_mps2",
    "mean_deceleration_mps2",
    "peak_acceleration_mps2",
    "peak_deceleration_mps2",
    "high_acceleration_ratio",
    "high_deceleration_ratio",
    "acceleration_events",
    "deceleration_events",
    "starts",
    "stops",
    "speed_variation_mps",
    "mean_abs_speed_jerk_mps3",
    "session_high_speed_time_s",
    "observed_duration_s",
    "observed_coverage_ratio",
]
TRACKS["soccermon_session_rpe"] = {
    "source_url": "https://doi.org/10.5281/zenodo.10033832",
    "native_scale_name": "whole-session exertion RPE 0–10",
    "native_min": 0,
    "native_max": 10,
    "higher_native_means_more_fatigue": True,
    "construct": "whole-session perceived exertion; not current fatigue",
    "timescale": "one genuine RPE report per player/session date",
    "license": "CC BY 4.0; cached original inventory",
    "feature_profiles": {"motion": ["soc_" + c for c in SOCCER_FEATURES]},
    "input_window": "Original accepted whole-session GPS/motion summaries. Exact sensor endpoint, report timestamp and upload availability are not retained in the earlier feature CSV. Same-session RPE pairing is inherited from the audited earlier source; strict pre-answer timing is not independently verified.",
    "chronology_basis": "Source calendar dates only. session_order_start/end and report_order are date ordering keys, not verified UTC events; actual UTC fields remain missing.",
    "outer_split_policy": "Reproduce earlier benchmark exactly: first ceil(80% of a person's sessions) train, remaining floor(20%) test. Inner validation is the last ceil(20%) of that training prefix, as in the new suite; earlier benchmark used three inner folds, so tuned-model results may differ.",
}


def iso(value):
    return pd.Timestamp(value).isoformat(timespec="microseconds")


def file_digest(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def drop_conflicting_sensor_times(frame, value_columns):
    """Collapse identical repeated packets, discard ambiguous same-clock packets."""
    frame = frame.copy()
    duplicates = frame.timestamp.duplicated(keep=False)
    if duplicates.any():
        competing = (
            frame.loc[duplicates]
            .groupby("timestamp")[value_columns]
            .nunique(dropna=False)
            .gt(1)
            .any(axis=1)
        )
        frame = frame.loc[~frame.timestamp.isin(competing.index[competing])]
    return frame.drop_duplicates("timestamp").sort_values("timestamp")


class Builder:
    def __init__(self):
        self.rows, self.rejected, self.inputs = [], [], {}
        self.raw_reports = {}

    def input(self, path):
        path = Path(path).resolve()
        relative = str(path.relative_to(ROOT))
        if relative not in self.inputs:
            self.inputs[relative] = {
                "bytes": path.stat().st_size,
                "sha256": file_digest(path),
            }
        return path

    def reject(self, track, participant, source_record, reason, **details):
        self.rejected.append(
            {
                "track_id": track,
                "participant_id": f"{track}:{participant}",
                "source_record": source_record,
                "reason": reason,
                **details,
            }
        )

    def add(
        self,
        track,
        participant,
        record,
        target,
        report,
        start,
        end,
        feature_end,
        features,
        **metadata,
    ):
        spec = TRACKS[track]
        position = float(scale_position([target], spec)[0])
        if not pd.Timestamp(start) <= pd.Timestamp(report) <= pd.Timestamp(end):
            raise ValueError("Answer outside its recording/session")
        if not pd.Timestamp(feature_end) < pd.Timestamp(report):
            raise ValueError("Feature time bound reaches or follows its answer")
        if not any(
            np.isfinite(value)
            for value in features.values()
            if isinstance(value, (float, int))
        ):
            raise ValueError("No measured model input")
        identity = f"{track}|{participant}|{record}"
        self.rows.append(
            {
                "sample_id": hashlib.sha256(identity.encode()).hexdigest()[:24],
                "dataset_id": track.split("_")[0],
                "track_id": track,
                "participant_id": f"{track}:{participant}",
                "session_id": f"{track}:{participant}:{iso(start)}",
                "session_start_utc": iso(start),
                "session_end_utc": iso(end),
                "report_time_utc": iso(report),
                "feature_end_upper_utc": iso(feature_end),
                "target_native": float(target),
                "scale_position_0_10_for_metrics_only": position,
                "source_record": record,
                "label_availability": "Retrospective event/answer time; report upload/availability time not independently verified.",
                **features,
                **metadata,
            }
        )

    def soccermon(self, source=None):
        track = "soccermon_session_rpe"
        source = (
            Path(source)
            if source
            else ROOT / "data/public/soccermon-longitudinal/session-features.csv"
        )
        frame = pd.read_csv(
            self.input(source), float_precision="round_trip"
        ).sort_values(["player_id", "session_date"])
        if frame.duplicated(["player_id", "session_date"]).any():
            raise ValueError("Duplicate original player/session key")
        values = frame[SOCCER_FEATURES].to_numpy(float)
        if not np.isfinite(values).all():
            raise ValueError("Original accepted sensor features must remain finite")
        scale_position(frame.session_rpe_0_10, TRACKS[track])
        self.raw_reports[track] = len(frame)
        for record in frame.to_dict("records"):
            person, day = str(record["player_id"]), str(record["session_date"])
            pd.Timestamp(
                day
            )  # Validate date; never infer a timezone or an answer clock.
            identity = f"{track}|{person}|{day}"
            self.rows.append(
                {
                    "sample_id": hashlib.sha256(identity.encode()).hexdigest()[:24],
                    "dataset_id": "soccermon",
                    "track_id": track,
                    "participant_id": f"{track}:{person}",
                    "session_id": identity,
                    "session_order_start": day,
                    "session_order_end": day,
                    "report_order": day,
                    "session_start_utc": None,
                    "session_end_utc": None,
                    "report_time_utc": None,
                    "feature_end_upper_utc": None,
                    "target_native": float(record["session_rpe_0_10"]),
                    "scale_position_0_10_for_metrics_only": float(
                        record["session_rpe_0_10"]
                    ),
                    "source_record": f"{source.name}:{person}:{day}",
                    "source_player_id": person,
                    "source_session_date": day,
                    "label_availability": "Session date only; assume earlier-session answers available before later sessions. Exact report and upload clocks unverified.",
                    "sensor_time_basis": "calendar-date order only; no asserted UTC event time",
                    "observation_phase": "whole_session_exertion",
                    "timing_evidence": "source_session_pair_only",
                    **{"soc_" + c: float(record[c]) for c in SOCCER_FEATURES},
                }
            )

    def fatigue_set(self):
        track = "fatigueset_physical_vas"
        paired = pd.read_csv(
            self.input(RAW / "fatigueset/causal-summary-pairs.csv"),
            dtype={"participant_id": str, "session_id": str},
        )
        self.raw_reports[track] = len(paired)
        for row in paired.itertuples(index=False):
            source = RAW / "fatigueset/fatigueset" / row.participant_id / row.session_id
            labels_path = self.input(source / "exp_fatigue.csv")
            markers = pd.read_csv(self.input(source / "exp_markers.csv"))
            self.input(source / "chest_sensor_summary.csv")
            self.input(source / "chest_physiology_summary.csv")
            end = markers.loc[markers.eventMarker.eq("end_session"), "utcTime"].dropna()
            if len(end) != 1:
                self.reject(
                    track,
                    row.participant_id,
                    str(labels_path.relative_to(ROOT)),
                    "missing_session_end",
                )
                continue
            self.add(
                track,
                row.participant_id,
                f"{labels_path.relative_to(ROOT)}:measurement={row.measurement_number}",
                row.physical_fatigue_vas_0_100,
                pd.Timestamp(row.report_time_utc),
                pd.Timestamp(row.session_start_utc),
                pd.to_datetime(end.iloc[0], unit="ms", utc=True),
                pd.Timestamp(row.latest_sensor_time_utc),
                {
                    "fs_acc_magnitude_mean_g": row.acc_magnitude_mean_g,
                    "fs_acc_magnitude_std_g": row.acc_magnitude_std_g,
                    "fs_acc_peak_mean_g": row.acc_peak_mean_g,
                    "fs_hr_mean_bpm": row.hr_mean_bpm,
                },
                observation_phase={
                    0: "baseline",
                    1: "post_exercise",
                    2: "post_cognitive_task",
                }.get(row.measurement_number, "unknown"),
                sensor_time_basis="source UTC millisecond samples before answer",
                source_label_scale="physical VAS 0–100",
            )
        print("Built FatigueSet", flush=True)

    def geo(self):
        track = "geofatigue_modified_borg"
        visits = json.loads(self.input(RAW / "geofatigue-sessions.json").read_text())
        reports = pd.read_csv(self.input(RAW / "geofatigue-fatigue-labels.csv"))
        self.raw_reports[track] = len(reports)
        reports["utc"] = pd.to_datetime(reports.time, utc=True)
        streams = {}
        columns = {
            "accelerometers-std": "accelerometers_std_g",
            "pulse-rate": "pulse_rate_bpm",
        }
        with zipfile.ZipFile(
            self.input(RAW / "geofatigue-physiological.zip")
        ) as archive:
            for info in archive.infolist():
                if "__MACOSX" in info.filename or Path(info.filename).name.startswith(
                    "._"
                ):
                    continue
                match = re.search(r"/p(\d+)-[^/]+/digital_biomarkers/", info.filename)
                signal = next(
                    (key for key in columns if info.filename.endswith(f"_{key}.csv")),
                    None,
                )
                if not match or not signal:
                    continue
                with archive.open(info) as handle:
                    frame = pd.read_csv(handle)
                column = columns[signal]
                frame = frame.loc[
                    frame[column].notna(), ["timestamp_unix", column]
                ].rename(columns={"timestamp_unix": "timestamp"})
                streams.setdefault((f"p{match.group(1)}", signal), []).append(frame)
        streams = {
            key: drop_conflicting_sensor_times(
                pd.concat(parts, ignore_index=True), [columns[key[1]]]
            )
            for key, parts in streams.items()
        }
        for index, row in reports.iterrows():
            person, report = row.id, row.utc
            matches = [
                visit
                for visit in visits[person]
                if pd.Timestamp(visit["start_time"])
                <= report
                <= pd.Timestamp(visit["end_time"])
            ]
            record = f"data/public/fatigue-discovery/geofatigue-fatigue-labels.csv:row={index + 2}"
            if len(matches) != 1:
                self.reject(
                    track, person, record, "outside_or_ambiguous_session_bounds"
                )
                continue
            visit = matches[0]
            start, end = (
                pd.Timestamp(visit["start_time"]),
                pd.Timestamp(visit["end_time"]),
            )
            # Treat minute timestamps conservatively as starts of complete bins.
            lower_ms = max(
                start.value // 1_000_000, report.value // 1_000_000 - 300_000
            )
            upper_ms = report.value // 1_000_000 - 60_000 - 1
            windows = {}
            for signal in columns:
                frame = streams.get((person, signal))
                windows[signal] = (
                    frame.loc[frame.timestamp.between(lower_ms, upper_ms)]
                    if frame is not None
                    else pd.DataFrame(columns=["timestamp", columns[signal]])
                )
            motion, hr = windows["accelerometers-std"], windows["pulse-rate"]
            motion = motion.loc[motion.accelerometers_std_g.ge(0)]
            hr = hr.loc[hr.pulse_rate_bpm.between(25, 240)]
            if motion.empty:
                self.reject(
                    track,
                    person,
                    record,
                    "no_completed_motion_minute_inside_visit_before_answer",
                )
                continue
            feature_end = pd.to_datetime(
                max(motion.timestamp.max(), hr.timestamp.max() if len(hr) else 0)
                + 60_000,
                unit="ms",
                utc=True,
            )
            self.add(
                track,
                person,
                record,
                row.borg_scale,
                report,
                start,
                end,
                feature_end,
                {
                    "geo_wrist_acc_std_g_mean": float(
                        motion.accelerometers_std_g.mean()
                    ),
                    "geo_wrist_acc_std_g_max": float(motion.accelerometers_std_g.max()),
                    "geo_motion_minutes": len(motion),
                    "geo_pulse_rate_mean_bpm": float(hr.pulse_rate_bpm.mean())
                    if len(hr)
                    else np.nan,
                },
                observation_phase="effort" if row.task else "rest",
                sensor_time_basis="explicit UTC source minute bins; conservative complete-minute boundary",
                source_label_scale="modified Borg 0–10",
            )
        print("Built GeoFatigue", flush=True)

    def pmdata(self):
        track = "pmdata_daily_wellness"
        self.raw_reports[track] = 0
        downloads = json.loads(
            self.input(RAW / "pmdata/benchmark-input-downloads.json").read_text()
        )
        for record in downloads["files"]:
            if file_digest(ROOT / record["path"]) != record["sha256"]:
                raise ValueError("Downloaded PMData input has changed")
        for source in sorted((RAW / "pmdata").glob("*/pmsys/wellness.csv")):
            person = source.parts[-3]
            reports = pd.read_csv(self.input(source))
            self.raw_reports[track] += len(reports)
            fitbit = source.parent.parent / "fitbit"
            if not (fitbit / "distance.json").exists():
                for index in reports.index:
                    self.reject(
                        track,
                        person,
                        f"{source.relative_to(ROOT)}:row={index + 2}",
                        "missing_distance_sensor_file",
                    )
                continue
            raw = json.loads(self.input(fitbit / "distance.json").read_text())
            distance = pd.DataFrame(raw).rename(
                columns={"dateTime": "timestamp", "value": "distance_cm"}
            )
            distance["timestamp"] = pd.to_datetime(distance.timestamp)
            distance["distance_cm"] = pd.to_numeric(
                distance.distance_cm, errors="coerce"
            )
            distance = drop_conflicting_sensor_times(distance, ["distance_cm"])
            distance = distance.loc[
                np.isfinite(distance.distance_cm) & distance.distance_cm.ge(0)
            ]
            distance["day"] = distance.timestamp.dt.normalize()
            days = {day: group for day, group in distance.groupby("day")}
            daily = {}
            for filename, feature in [
                ("resting_heart_rate.json", "pm_resting_hr_bpm"),
                ("sedentary_minutes.json", "pm_sedentary_minutes"),
                ("very_active_minutes.json", "pm_very_active_minutes"),
            ]:
                path = fitbit / filename
                daily[feature] = {}
                if not path.exists():
                    continue
                for record in json.loads(self.input(path).read_text()):
                    value = record["value"]
                    value = value.get("value") if isinstance(value, dict) else value
                    value = pd.to_numeric(value, errors="coerce")
                    day = pd.Timestamp(record["dateTime"]).normalize()
                    if np.isfinite(value) and (
                        (25 <= value <= 240)
                        if feature == "pm_resting_hr_bpm"
                        else 0 <= value <= 1440
                    ):
                        daily[feature][day] = float(value)
            for index, row in reports.iterrows():
                record = f"{source.relative_to(ROOT)}:row={index + 2}"
                if not np.isfinite(row.fatigue) or not 1 <= row.fatigue <= 5:
                    self.reject(
                        track,
                        person,
                        record,
                        "fatigue_outside_documented_1_5_scale",
                        raw_target=float(row.fatigue),
                    )
                    continue
                report = pd.Timestamp(row.effective_time_frame)
                if report.tzinfo is None:
                    self.reject(track, person, record, "report_timezone_missing")
                    continue
                day, upper_end = safe_day_before_report(report)
                features = days.get(day)
                distance_minutes = len(features) if features is not None else 0
                extras = {
                    name: values.get(day, np.nan) for name, values in daily.items()
                }
                activity_evidence = [
                    extras[name]
                    for name in ["pm_sedentary_minutes", "pm_very_active_minutes"]
                    if np.isfinite(extras[name])
                ]
                if not activity_evidence or sum(activity_evidence) <= 0:
                    self.reject(
                        track,
                        person,
                        record,
                        "no_observed_activity_summary_evidence_on_lagged_day",
                    )
                    continue
                session_start = report.normalize()
                self.add(
                    track,
                    person,
                    record,
                    row.fatigue,
                    report,
                    session_start,
                    pd.Timestamp(
                        session_start.to_pydatetime()
                        + timedelta(days=1, microseconds=-1)
                    ),
                    upper_end,
                    {
                        "pm_observed_distance_m": float(
                            features.distance_cm.sum() / 100
                        )
                        if distance_minutes >= 720
                        else np.nan,
                        "pm_distance_recorded_minutes": distance_minutes,
                        **extras,
                    },
                    observation_phase="daily_report",
                    sensor_time_basis="naive source clock bounded conservatively by UTC offsets -12..+14; no timezone inferred",
                    source_sensor_day=str(day.date()),
                    source_label_scale="PMSys 1 tired–5 fresh",
                )
            print(f"Built PMData {person}", flush=True)

    def luo(self):
        track = "luo_daily_fatigue_vas"
        source = self.input(RAW / "luo/fatiguePROs.csv")
        all_reports = pd.read_csv(source)
        reports = all_reports.loc[
            all_reports.PROquestion.str.contains("scale of 1 to 10", na=False)
        ].copy()
        self.raw_reports[track] = len(reports)
        reports["original_row"] = reports.index + 2
        zones = {"UTC": 0, "CET": 1, "CEST": 2}
        reports["utc"] = [
            pd.Timestamp(
                datetime.strptime(row.DateTime, "%d.%m.%y %H:%M").replace(
                    tzinfo=timezone(timedelta(hours=zones[row.Timezone]))
                )
            ).tz_convert("UTC")
            for row in reports.itertuples()
        ]
        for person, local in reports.groupby("SubjectID"):
            path = self.input(RAW / f"luo/subjectID_{person}.csv")
            sensors = pd.read_csv(path)
            sensors["timestamp"] = pd.to_datetime(
                sensors.Timestamp, format="%d.%m.%y %H:%M"
            )
            fields = ["ActivityCounts", "Steps", "HR", "RESP"]
            for field in fields:
                sensors[field] = pd.to_numeric(sensors[field], errors="coerce")
            sensors = drop_conflicting_sensor_times(sensors, fields)
            sensors["day"] = sensors.timestamp.dt.normalize()
            days = {day: group for day, group in sensors.groupby("day")}
            for report, group in local.groupby("utc"):
                if group.PROanswer_value.nunique(dropna=False) != 1:
                    for row in group.itertuples():
                        self.reject(
                            track,
                            str(person),
                            f"{source.relative_to(ROOT)}:row={row.original_row}",
                            "conflicting_answers_at_same_UTC_time",
                            raw_target=float(row.PROanswer_value),
                        )
                    continue
                row = group.iloc[0]
                record = f"{source.relative_to(ROOT)}:row={row.original_row}"
                for duplicate in group.iloc[1:].itertuples():
                    self.reject(
                        track,
                        str(person),
                        f"{source.relative_to(ROOT)}:row={duplicate.original_row}",
                        "identical_duplicate_answer_collapsed",
                    )
                target = float(row.PROanswer_value)
                if not np.isfinite(target) or not 1 <= target <= 10:
                    self.reject(track, str(person), record, "invalid_native_VAS_answer")
                    continue
                day, upper_end = safe_day_before_report(report)
                frame = days.get(day)
                if frame is None:
                    self.reject(
                        track,
                        str(person),
                        record,
                        "missing_safely_lagged_sensor_day",
                        requested_sensor_day=str(day.date()),
                    )
                    continue
                motion = frame.loc[
                    np.isfinite(frame.ActivityCounts) & frame.ActivityCounts.ge(0)
                ]
                if len(motion) < 288:
                    self.reject(
                        track,
                        str(person),
                        record,
                        "fewer_than_288_valid_activity_minutes_on_lagged_day",
                    )
                    continue
                steps = frame.loc[np.isfinite(frame.Steps) & frame.Steps.ge(0), "Steps"]
                hr = frame.loc[frame.HR.between(25, 240), "HR"]
                resp = frame.loc[frame.RESP.between(4, 70), "RESP"]
                start = report.normalize()
                self.add(
                    track,
                    str(person),
                    record,
                    target,
                    report,
                    start,
                    pd.Timestamp(
                        start.to_pydatetime() + timedelta(days=1, microseconds=-1)
                    ),
                    upper_end,
                    {
                        "luo_activity_counts_mean": float(motion.ActivityCounts.mean()),
                        "luo_activity_counts_std": float(
                            motion.ActivityCounts.std(ddof=0)
                        ),
                        "luo_steps_mean_per_record": float(steps.mean())
                        if len(steps)
                        else np.nan,
                        "luo_activity_valid_minutes": len(motion),
                        "luo_hr_mean_bpm": float(hr.mean()) if len(hr) else np.nan,
                        "luo_resp_mean_brpm": float(resp.mean())
                        if len(resp)
                        else np.nan,
                    },
                    observation_phase="daily_report",
                    sensor_time_basis="report timezone explicit; sensor clock conservatively bounded by UTC offsets -12..+14",
                    source_sensor_day=str(day.date()),
                    source_label_scale="daily VAS 1–10",
                )
            print(f"Built Luo subject {person}", flush=True)


def validate(frame, folds):
    if frame.empty or frame.sample_id.duplicated().any():
        raise ValueError("Empty dataset or duplicate genuine-answer IDs")
    clocked = frame.loc[~frame.track_id.eq("soccermon_session_rpe")]
    if not (
        pd.to_datetime(clocked.feature_end_upper_utc, utc=True)
        < pd.to_datetime(clocked.report_time_utc, utc=True)
    ).all():
        raise ValueError("Noncausal features")
    for track, group in frame.groupby("track_id"):
        scale_position(group.target_native, TRACKS[track])
        allowed = TRACKS[track]["feature_profiles"]["motion"]
        if group[allowed].isna().all(axis=1).any():
            raise ValueError("No observed motion feature")
    for fold in folds:
        local = frame.loc[
            frame.track_id.eq(fold["track_id"])
            & frame.participant_id.eq(fold["participant_id"])
        ]
        training, test = (
            local.loc[local.split.eq("train")],
            local.loc[local.split.eq("test")],
        )
        if (
            not pd.to_datetime(training.session_order_end, utc=True).max()
            < pd.to_datetime(test.session_order_start, utc=True).min()
        ):
            raise ValueError("Personal outer chronology violated")
        if set(training.session_id) & set(test.session_id):
            raise ValueError("Session leakage")
    if not np.allclose(
        frame.groupby(
            ["track_id", "participant_id", "session_id"]
        ).session_weight.sum(),
        1,
    ):
        raise ValueError("Unequal independent-session fitting weight")


def write_package(builder, output):
    rows = pd.DataFrame(builder.rows)
    for key, original in [
        ("session_order_start", "session_start_utc"),
        ("session_order_end", "session_end_utc"),
        ("report_order", "report_time_utc"),
    ]:
        rows[key] = rows[key].fillna(rows[original]) if key in rows else rows[original]
    frame = rows.sort_values(
        [
            "track_id",
            "participant_id",
            "session_order_start",
            "report_order",
            "sample_id",
        ]
    ).reset_index(drop=True)
    frame, folds = assign_personal_splits(frame, {"soccermon_session_rpe": "floor"})
    validate(frame, folds)
    for track, raw_count in builder.raw_reports.items():
        counted = int(frame.track_id.eq(track).sum()) + sum(
            row["track_id"] == track for row in builder.rejected
        )
        if counted != raw_count:
            raise ValueError(
                f"Unaccounted source answers in {track}: {counted} vs {raw_count}"
            )
    output.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output / "observations.csv", index=False)
    benchmark = frame.loc[frame.benchmark_eligible].copy()
    benchmark.to_csv(output / "benchmark.csv", index=False)
    pd.DataFrame(builder.rejected).to_csv(output / "quarantine.csv", index=False)
    frame[
        [
            "sample_id",
            "track_id",
            "participant_id",
            "session_id",
            "split",
            "inner_split",
            "benchmark_eligible",
            "session_weight",
        ]
    ].to_csv(output / "splits.csv", index=False)
    (output / "folds.json").write_text(json.dumps(folds, indent=2) + "\n")
    schema = {
        "version": VERSION,
        "tracks": TRACKS,
        "metric_units": "Native errors plus instrument-specific endpoint scale position on 0–10. Unit conversion does not make instruments interchangeable; pooled cross-track scores are forbidden.",
        "missing_values": "Empty/NaN means unavailable, never assumed zero. Fit imputation/scaling on earlier training rows only.",
        "metadata_never_as_features": [
            "target_native",
            "scale_position_0_10_for_metrics_only",
            "participant_id",
            "session_id",
            "session_order_start",
            "session_order_end",
            "report_order",
            "source_player_id",
            "source_session_date",
            "sample_id",
            "track_id",
            "dataset_id",
            "source_record",
            "split",
            "inner_split",
            "observation_phase",
            "report_time_utc",
        ],
        "default_protocol": "Choose one track and one person. Tune on inner_train versus inner_validation complete earlier sessions. Refit on outer train; predict all later outer test sessions without answers or within-session updates. Do not pool tracks or train on other participants.",
        "day_clock_uncertainty": "No missing timezone is assigned to UTC. Conservative sensor-day endpoint bounds use -12..+14 hour offsets. Device upload/summary availability latency remains unverified.",
    }
    (output / "schema.json").write_text(json.dumps(schema, indent=2) + "\n")
    versions = {name: importlib.metadata.version(name) for name in ["numpy", "pandas"]}
    (output / "requirements.txt").write_text(
        "\n".join(f"{name}=={version}" for name, version in versions.items()) + "\n"
    )
    (output / "fatigue_dataset.py").write_bytes(
        Path(__file__).with_name("fatigue_dataset.py").read_bytes()
    )
    summaries = []
    for track, group in frame.groupby("track_id"):
        eligible = group.loc[group.benchmark_eligible]
        summaries.append(
            {
                "track_id": track,
                "accepted_reports": len(group),
                "participants": group.participant_id.nunique(),
                "independent_sessions_or_days": group.session_id.nunique(),
                "same_person_benchmark_reports": len(eligible),
                "same_person_benchmark_participants": eligible.participant_id.nunique(),
                "training_reports": int(eligible.split.eq("train").sum()),
                "test_reports": int(eligible.split.eq("test").sum()),
            }
        )
        template = eligible.loc[eligible.split.eq("test"), ["sample_id"]].copy()
        template["prediction_native"] = np.nan
        template.to_csv(output / f"prediction-template-{track}.csv", index=False)
    summary = {
        "accepted_reports": len(frame),
        "independent_sessions_or_days": frame.session_id.nunique(),
        "same_person_benchmark_participants": benchmark.participant_id.nunique(),
        "participants_namespaced_by_source": frame.participant_id.nunique(),
        "same_person_benchmark_reports": len(benchmark),
        "outer_test_reports": int(benchmark.split.eq("test").sum()),
        "quarantined_records": len(builder.rejected),
        "tracks": summaries,
    }
    manifest = {
        "version": VERSION,
        "summary": summary,
        "sources": builder.inputs,
        "builder_sha256": file_digest(Path(__file__)),
        "loader_metrics_sha256": file_digest(
            Path(__file__).with_name("fatigue_dataset.py")
        ),
        "model_fits": 0,
        "runtime_versions": versions,
        "raw_source_report_counts": builder.raw_reports,
        "validation": {
            "all_source_reports_accepted_or_quarantined": True,
            "unique_sample_ids": True,
            "clocked_tracks_features_strictly_precede_answers": True,
            "all_tracks_exact_pre_answer_timing_verified": False,
            "soccermon_date_order_only_with_unverified_answer_time": True,
            "native_target_bounds_checked": True,
            "whole_session_personal_outer_and_inner_splits": True,
            "equal_total_weight_per_session": True,
        },
        "serving_models_changed": False,
        "source_availability_limit": "All data are retrospective; earlier report arrival before each later session is assumed, not independently timestamp-verified.",
        "quarantine_reasons": pd.Series([r["reason"] for r in builder.rejected])
        .value_counts()
        .to_dict(),
        "not_in_primary_benchmark": "Accepted single-visit people remain in observations.csv marked insufficient_sessions; they do not supply donor data or held-out-player tests.",
        "quality_minimums": "Coverage thresholds are fixed engineering filters, not evidence of reliability or sufficient sample size.",
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, indent=2, allow_nan=False) + "\n"
    )
    lines = [
        "# Fatigue research dataset package v2",
        "",
        "One package, five separate native-target tracks. Every row is a genuine answer paired with observed sensor features. SoccerMon retains original whole-session pairings and calendar dates; exact pre-answer timing is unverified and UTC fields remain missing. Use benchmark.csv for eligible same-person earlier/later-session experiments. observations.csv also retains valid single-visit people as context only; it must not be used to predict unknown people or as donor training data.",
        "",
        "| Track | Accepted answers | Benchmark people | Train answers | Later test answers |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    lines += [
        f"| {r['track_id']} | {r['accepted_reports']} | {r['same_person_benchmark_participants']} | {r['training_reports']} | {r['test_reports']} |"
        for r in summaries
    ]
    lines += [
        "",
        "## Files",
        "",
        "- benchmark.csv: all eligible same-person train/test rows, preserving source target and feature namespaces.",
        "- observations.csv: all accepted paired reports, including single-visit people ineligible for the requested benchmark.",
        "- splits.csv and folds.json: whole-session/day outer and inner splits, fixed from chronology only. Latest ceil(20%) of sessions/days are outer tests, except SoccerMon uses floor(20%) to preserve its earlier holdout; latest ceil(20%) of the earlier train sessions are inner validation. Date-order keys never assert unknown UTC event clocks.",
        "- schema.json: native scales, directions, allowlisted feature profiles, timing rules, metric interpretation and source licenses.",
        "- quarantine.csv: invalid, ambiguous, duplicated or uncovered source answers with exact exclusion reasons.",
        "- prediction-template-<track>.csv: complete outer-test IDs; add bounded native-scale predictions. No partial-coverage rankings.",
        "- manifest.json: source hashes, counts, exclusions and build provenance.",
        "- fatigue_dataset.py and requirements.txt: portable loader/scorer and its runtime versions. From inside this folder, run `python fatigue_dataset.py --dataset .`.",
        "",
        "## Use",
        "",
        "```python",
        "# From the repository, with scripts/ on the Python import path:",
        "from fatigue_dataset import load_personal_problem, score_predictions",
        "problem = load_personal_problem(package_path, track_id, namespaced_participant_id)",
        "# Fit preprocessing and a regressor on X_train / y_train_native only.",
        "# Use train_metadata.inner_split for tuning before refitting on outer train.",
        "# Never use y_test_native for fitting, selection, imputation or calibration.",
        "# Keep target, identity, split, phase and timestamp columns out of X.",
        "```",
        "",
        "```bash",
        "python scripts/fatigue_dataset.py --dataset data/benchmarks/fatigue-suite-v2",
        "python scripts/fatigue_dataset.py --dataset data/benchmarks/fatigue-suite-v2 --track fatigueset_physical_vas --predictions predictions.csv --output scores.json",
        "```",
        "",
        "## Metrics",
        "",
        "The scorer reports native MAE/RMSE/bias and the project's metric forms after an explicit endpoint conversion to scale position 0–10: MAE, RMSE, bias, fraction within one scale point, and severe underestimation (>1 scale point when the true scale position is >6). These are engineering bins, not clinical cutoffs. Native PMData runs backwards (1 tired, 5 fresh), so severe-underestimation direction is reversed correctly. A scale point corresponds to 10 VAS units for FatigueSet, 0.4 native units for PMData, 0.9 for Luo VAS, and 1 for GeoFatigue. This conversion is for metrics only and does not establish questionnaire equivalence. Score each track separately. Sessions have equal total fitting/evaluation weight, then people have equal influence in reported aggregate scores.",
        "",
        "## Scientific limits",
        "",
        "- FatigueSet has only nine physical answers per person over three visits: six outer-training answers and three outer-test answers. It cannot establish a definitive complex-model winner.",
        "- GeoFatigue has only one person with independent repeated visits; other people remain outside the personal benchmark. Sparse rest answers are not a continuously labeled recovery curve. Modified Borg is not assumed equivalent to validated ROF.",
        "- PMData and Luo concern day-level fatigue. Daily sensor windows are deliberately lagged to avoid claiming unverified moment-level timezone alignment. They do not validate live football fatigue, and missing device processing/upload latency limits prospective deployment claims.",
        "- SoccerMon adds the same 694 sessions from five earlier players, preserving all 26 original motion features and native session RPE. It is a separate exertion track; these answers are never relabeled as current fatigue. Its exact earlier outer holdout is preserved, but suite inner tuning differs from the earlier three-fold tuning. It provides no physiology profile because physiology is absent.\n",
        "- Missing features remain NaN. Observed zero is retained only when actually recorded. No future interpolation or target-derived sensor features are created.",
        "- Native labels and source participants are never merged. This is research data, not additional genuine measured-player calibration data in the application database.",
        "- Repeated inspection of public observations is not fresh prospective validation. No algorithm is selected or promoted by building this package.",
        "",
        "Source and license details are in schema.json. The package includes a CC BY-NC source and a source with conflicting license descriptions; it is a local research artifact, not a universally licensed public release.",
        "",
    ]
    (output / "README.md").write_text("\n".join(lines))
    participant_counts = []
    for (track, person), group in frame.groupby(["track_id", "participant_id"]):
        participant_counts.append(
            {
                "track_id": track,
                "participant_id": person,
                "sessions_or_days": group.session_id.nunique(),
                "reports": len(group),
                "training_sessions": group.loc[
                    group.split.eq("train"), "session_id"
                ].nunique(),
                "testing_sessions": group.loc[
                    group.split.eq("test"), "session_id"
                ].nunique(),
                "eligible": bool(group.benchmark_eligible.any()),
            }
        )
    pd.DataFrame(participant_counts).to_csv(
        output / "participant-summary.csv", index=False
    )
    # Hash payload files after writing them; the checksum list excludes itself.
    hashes = {
        path.name: file_digest(path)
        for path in sorted(output.iterdir())
        if path.is_file() and path.name != "sha256sums.json"
    }
    (output / "sha256sums.json").write_text(json.dumps(hashes, indent=2) + "\n")
    archive_path = output.with_suffix(".zip")
    with zipfile.ZipFile(
        archive_path, "w", compression=zipfile.ZIP_DEFLATED
    ) as archive:
        for path in sorted(output.iterdir()):
            if path.is_file():
                info = zipfile.ZipInfo(
                    f"{output.name}/{path.name}", date_time=(2026, 11, 23, 0, 0, 0)
                )
                info.compress_type = zipfile.ZIP_DEFLATED
                archive.writestr(info, path.read_bytes())
    print(json.dumps(summary, indent=2), flush=True)
    print("Dataset:", output, "Archive:", archive_path, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=ROOT / "data/benchmarks/fatigue-suite-v2"
    )
    parser.add_argument(
        "--base-package",
        type=Path,
        help="Reuse and verify the original four-track package without reaggregating sensors",
    )
    args = parser.parse_args()
    builder = Builder()
    if args.base_package:
        base = args.base_package
        checksums = json.loads((base / "sha256sums.json").read_text())
        for name, expected in checksums.items():
            if file_digest(base / name) != expected:
                raise ValueError(f"Base package checksum mismatch: {name}")
        manifest = json.loads((base / "manifest.json").read_text())
        original = pd.read_csv(
            builder.input(base / "observations.csv"), float_precision="round_trip"
        )
        if "soccermon_session_rpe" in set(original.track_id):
            raise ValueError("Base already contains SoccerMon")
        builder.rows = original.drop(
            columns=["split", "inner_split", "benchmark_eligible", "session_weight"]
        ).to_dict("records")
        builder.rejected = pd.read_csv(builder.input(base / "quarantine.csv")).to_dict(
            "records"
        )
        builder.raw_reports.update(manifest["raw_source_report_counts"])
        builder.inputs.update(manifest["sources"])
        builder.input(base / "manifest.json")
    else:
        builder.fatigue_set()
        builder.geo()
        builder.pmdata()
        builder.luo()
    builder.soccermon()
    write_package(builder, args.output)


if __name__ == "__main__":
    main()
