"""Inspect downloaded source evidence; never fit models or write athlete stores.

FatigueSet pairs remain on their native 0–100 visual analogue scale. Daily
fatigue coverage counts do not resolve the unpublished sensor timezone basis.
No missing signal, fatigue label, or timestamp is fabricated.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/public/fatigue-discovery"
REPORT = ROOT / "reports/fatigue-dataset-file-audit-2026-11-23.json"


def preceding_sensor_rows(frame, cutoff_ms, seconds=60):
    """Exclude the answer time and every future sample; do not fill gaps."""
    timestamp = pd.to_numeric(frame.timestamp, errors="coerce")
    return frame.loc[
        (timestamp >= cutoff_ms - seconds * 1000) & (timestamp < cutoff_ms)
    ].copy()


def fatigue_set():
    base = DATA / "fatigueset/fatigueset"
    rows, sessions, problems = [], [], []
    for source in sorted(base.glob("*/*/exp_fatigue.csv")):
        participant, session = source.parent.parent.name, source.parent.name
        labels = pd.read_csv(source)
        markers = pd.read_csv(source.with_name("exp_markers.csv"))
        starts = markers.loc[markers.eventMarker.eq("start_experiment"), "utcTime"]
        if len(starts) != 1 or not np.isfinite(starts.iloc[0]):
            problems.append(f"{participant}/{session}: missing or ambiguous start")
            continue
        start = float(starts.iloc[0])
        session_start = pd.to_datetime(start, unit="ms", utc=True).isoformat()
        sensors = pd.read_csv(source.with_name("chest_sensor_summary.csv"))
        physiology = pd.read_csv(source.with_name("chest_physiology_summary.csv"))
        sessions.append(
            {
                "participant": participant,
                "session": session,
                "start_utc": session_start,
                "observed_physical_ratings": int(
                    labels.physicalFatigueScore.notna().sum()
                ),
                "sensor_summary_rows": len(sensors),
                "duplicate_sensor_timestamps": int(
                    sensors.timestamp.duplicated().sum()
                ),
            }
        )
        for label in labels.itertuples(index=False):
            score = float(label.physicalFatigueScore)
            answer = float(label.physicalFatigueAnswerTime)
            if not np.isfinite([score, answer]).all() or not 0 <= score <= 100:
                problems.append(f"{participant}/{session}: invalid physical report")
                continue
            cutoff = start + answer * 1000
            window = preceding_sensor_rows(sensors, cutoff)
            physiological_window = preceding_sensor_rows(physiology, cutoff)
            magnitude = pd.to_numeric(window.acc_magnitude, errors="coerce")
            magnitude = magnitude.loc[magnitude.between(0, 16)]
            peak = pd.to_numeric(window.acc_peak, errors="coerce")
            peak = peak.loc[peak.between(0, 16)]
            hr = physiological_window.loc[
                physiological_window.hr.between(25, 240)
                & physiological_window.is_hr_unreliable.eq(0)
                & (physiological_window.hr_confidence > 20),
                "hr",
            ]
            rows.append(
                {
                    "participant_id": participant,
                    "session_id": session,
                    "session_start_utc": session_start,
                    "measurement_number": int(label.measurementNumber),
                    "report_time_utc": pd.to_datetime(
                        cutoff, unit="ms", utc=True
                    ).isoformat(),
                    "physical_fatigue_vas_0_100": score,
                    "mental_fatigue_vas_0_100": float(label.mentalFatigueScore),
                    "preceding_window_seconds": 60,
                    "motion_valid_samples": len(magnitude),
                    "latest_sensor_time_utc": pd.to_datetime(
                        window.timestamp.max(), unit="ms", utc=True
                    ).isoformat()
                    if len(window)
                    else None,
                    "acc_magnitude_mean_g": float(magnitude.mean())
                    if len(magnitude)
                    else None,
                    "acc_magnitude_std_g": float(magnitude.std(ddof=0))
                    if len(magnitude)
                    else None,
                    "acc_peak_mean_g": float(peak.mean()) if len(peak) else None,
                    "reliable_hr_samples": len(hr),
                    "hr_mean_bpm": float(hr.mean()) if len(hr) else None,
                }
            )
    paired = pd.DataFrame(rows).sort_values(
        ["participant_id", "session_start_utc", "measurement_number"]
    )
    split_rows = []
    for participant, group in paired.groupby("participant_id"):
        visits = (
            group[["session_id", "session_start_utc"]]
            .drop_duplicates()
            .sort_values("session_start_utc")
        )
        if len(visits) != 3:
            problems.append(f"{participant}: expected three observed visits")
            continue
        training, test = visits.iloc[:2], visits.iloc[2:]
        if not max(training.session_start_utc) < min(test.session_start_utc):
            raise ValueError("Personal visit ordering is invalid")
        split_rows.append(
            {
                "participant_id": str(participant),
                "train_session_ids": training.session_id.tolist(),
                "test_session_ids": test.session_id.tolist(),
                "training_reports": int(
                    group.session_id.isin(training.session_id).sum()
                ),
                "test_reports": int(group.session_id.isin(test.session_id).sum()),
            }
        )
    destination = DATA / "fatigueset/causal-summary-pairs.csv"
    paired.to_csv(destination, index=False)
    pd.DataFrame(sessions).to_csv(DATA / "fatigueset/visit-inventory.csv", index=False)
    assert all(
        r.latest_sensor_time_utc < r.report_time_utc
        for r in paired.itertuples()
        if r.latest_sensor_time_utc is not None
    )
    return {
        "source": "https://www.esense.io/datasets/fatigueset/",
        "download": "Partial ZIP download: 184 metadata, report and chest-summary files; each member verified against ZIP CRC32 and SHA256 recorded.",
        "participants": paired.participant_id.nunique(),
        "visits": len(sessions),
        "physical_ratings": len(paired),
        "native_target": "Separate physical and mental fatigue VAS, 0–100; not ROF and not RPE.",
        "ratings_with_prior_60s_motion_samples": int(
            paired.motion_valid_samples.gt(0).sum()
        ),
        "ratings_with_prior_60s_reliable_hr": int(
            paired.reliable_hr_samples.gt(0).sum()
        ),
        "proposed_same_person_split": split_rows,
        "problems": problems,
        "paired_file": str(destination.relative_to(ROOT)),
        "limitations": [
            "Only six training answers and three test answers per person; unsuitable for a definitive ranking of complex personal models.",
            "Last visit may have a different counterbalanced exercise intensity; chronological generalization includes this condition shift.",
            "One observed answer remains one label; do not copy it across windows to inflate sample size.",
            "A 60-second preceding summary is an audit representation, not the project's exact production feature contract.",
            "No measured GPS speed or distance is supplied by the chest summaries; physiology is an optional separate input set.",
            "Sensor summaries' internal smoothing must be reviewed before claiming real-time latency equivalence.",
        ],
    }


def daily_fatigue():
    frame = pd.read_csv(DATA / "luo/fatiguePROs.csv")
    labels = frame.loc[
        frame.PROquestion.str.contains("scale of 1 to 10", na=False)
    ].copy()
    labels["local_time_as_written"] = pd.to_datetime(
        labels.DateTime, format="%d.%m.%y %H:%M"
    )
    conflicts = []
    for (subject, timestamp, zone), group in labels.groupby(
        ["SubjectID", "DateTime", "Timezone"]
    ):
        if group.PROanswer_value.nunique() > 1:
            conflicts.append(
                {
                    "subject": int(subject),
                    "time": timestamp,
                    "timezone": zone,
                    "values": sorted(group.PROanswer_value.unique().tolist()),
                }
            )
    sensor_inventory = []
    for source in sorted((DATA / "luo").glob("subjectID_*.csv")):
        sensors = pd.read_csv(source)
        timestamp = pd.to_datetime(sensors.Timestamp, format="%d.%m.%y %H:%M")
        sensor_inventory.append(
            {
                "subject": int(source.stem.split("_")[1]),
                "rows": len(sensors),
                "calendar_dates_as_written": timestamp.dt.normalize().nunique(),
                "fields": list(sensors.columns),
                "duplicate_timestamps": int(timestamp.duplicated().sum()),
            }
        )
    return {
        "source": "https://zenodo.org/records/4266157",
        "download": "All 29 published CSVs downloaded and source MD5 checksums verified; 84,947,684 bytes.",
        "published_analysis": "27 participants and 405 matched, filtered recording days; this is the publication count, not a reproduced final eligible count.",
        "raw_vas_ratings": len(labels),
        "raw_subjects": labels.SubjectID.nunique(),
        "raw_rating_range": [
            float(labels.PROanswer_value.min()),
            float(labels.PROanswer_value.max()),
        ],
        "timezone_values": sorted(labels.Timezone.unique().tolist()),
        "duplicate_subject_timestamp_rows": int(
            labels.duplicated(["SubjectID", "DateTime", "Timezone"]).sum()
        ),
        "conflicting_reports": conflicts,
        "ratings_per_subject": {
            str(k): int(v) for k, v in labels.groupby("SubjectID").size().items()
        },
        "sensor_inventory": sensor_inventory,
        "eligibility": "Useful for an explicitly day-level personal fatigue experiment after timezone, coverage and duplicate handling. Not live sports-fatigue/recovery validation.",
        "limitations": [
            "Report records contain UTC/CET/CEST, while sensor CSV timestamps carry no timezone field. Do not claim a verified causal moment-level alignment from naive dates alone.",
            "Exclude conflicting repeated reports unless the source provides a defensible resolution; identical duplicates must not multiply training evidence.",
            "The published 405-day filter excludes low-coverage days; raw label counts are not usable sample counts.",
            "Exclude same-time fatigue-related questionnaire answers such as better/worse than yesterday from sensor-only predictors.",
            "Fit any imputation using earlier training data only; a bidirectional fill over future observations is unsuitable for live forecasts.",
        ],
    }


def geo_fatigue():
    sessions = json.loads((DATA / "geofatigue-sessions.json").read_text())
    labels = pd.read_csv(DATA / "geofatigue-fatigue-labels.csv")
    labels["timestamp"] = pd.to_datetime(labels.time, utc=True)
    session_rows = []
    covered = set()
    for participant, visits in sessions.items():
        for number, visit in enumerate(
            sorted(visits, key=lambda r: r["start_time"]), 1
        ):
            start, end = (
                pd.to_datetime(visit["start_time"], utc=True),
                pd.to_datetime(visit["end_time"], utc=True),
            )
            selected = labels.loc[
                labels.id.eq(participant) & labels.timestamp.between(start, end)
            ]
            covered.update(selected.index)
            session_rows.append(
                {
                    "participant": participant,
                    "session": number,
                    "start_utc": start.isoformat(),
                    "end_utc": end.isoformat(),
                    "matched_reports": len(selected),
                    "effort_reports": int(selected.task.eq(1).sum()),
                    "rest_reports": int(selected.task.eq(0).sum()),
                }
            )
    biomarker_coverage = {}
    for signal, column in [
        ("accelerometers-std", "accelerometers_std_g"),
        ("pulse-rate", "pulse_rate_bpm"),
    ]:
        sources = [
            path
            for path in (DATA / "geofatigue-p4-biomarkers").rglob(f"*_{signal}.csv")
            if not path.name.startswith("._") and "__MACOSX" not in path.parts
        ]
        if not sources:
            biomarker_coverage[signal] = {"available": False}
            continue
        measurements = pd.concat([pd.read_csv(path) for path in sources])
        measurements = measurements.loc[measurements[column].notna()].copy()
        measurements["time_utc"] = pd.to_datetime(
            measurements.timestamp_unix, unit="ms", utc=True
        )
        cutoffs = labels.loc[labels.id.eq("p4"), "timestamp"]
        minute_start_ms = pd.to_numeric(measurements.timestamp_unix, errors="coerce")
        available = sum(
            bool(
                (
                    (minute_start_ms + 60_000 <= cutoff.value // 1_000_000)
                    & (minute_start_ms >= cutoff.value // 1_000_000 - 300_000)
                ).any()
            )
            for cutoff in cutoffs
        )
        biomarker_coverage[signal] = {
            "available": True,
            "csv_files": len(sources),
            "nonmissing_minute_values": len(measurements),
            "p4_reports_with_completed_prior_minute_within_five_minutes": available,
            "p4_reports": len(cutoffs),
            "minute_window_convention": "Conservatively require timestamp + 60 seconds <= answer time; no interpolation.",
        }
    return {
        "source": "https://doi.org/10.5683/SP3/I0KSNR",
        "participants": len(sessions),
        "recording_sessions": sum(map(len, sessions.values())),
        "participants_with_multiple_visits": {
            k: len(v) for k, v in sessions.items() if len(v) > 1
        },
        "raw_reports": len(labels),
        "effort_reports": int(labels.task.eq(1).sum()),
        "rest_reports": int(labels.task.eq(0).sum()),
        "reports_outside_declared_session_bounds": len(labels) - len(covered),
        "native_target": "Modified Borg 0–10; dataset documentation alternates fatigue and perceived exertion. Do not equate this with validated ROF.",
        "session_inventory": session_rows,
        "physiology_archive": "189,965,447 bytes downloaded; published MD5 verified. Selected p4 biomarker members read with ZIP CRC checks.",
        "p4_biomarker_coverage": biomarker_coverage,
        "eligibility": "p4 alone supports cross-day same-person pilot evaluation. Other participants support within-visit effort/rest analysis, not later independent-session testing.",
        "limitations": [
            "One repeatedly measured person cannot establish performance across players.",
            "Phone motion/GPS recorded only during active tasks, so missing rest motion must not be filled with zero; use available wrist measurements or exclude unavailable input sets.",
            "Raw GPS is noisy near ramp; contextual files have documented missing segments and one misspelled p4-staris-5 name.",
            "Raw ratings outside session metadata boundaries require reconciliation rather than forced assignment.",
            "Repository API license says CC BY 4.0; included README says CC BY-NC-SA 4.0. Resolve terms before commercial reuse.",
        ],
    }


def pm_data():
    rows, invalid = [], []
    for source in sorted((DATA / "pmdata").glob("*/pmsys/wellness.csv")):
        participant = source.parts[-3]
        frame = pd.read_csv(source)
        timestamp = pd.to_datetime(frame.effective_time_frame, utc=True)
        valid = frame.fatigue.between(1, 5)
        for index in frame.index[~valid]:
            invalid.append(
                {
                    "participant": participant,
                    "report_time": str(frame.loc[index, "effective_time_frame"]),
                    "raw_fatigue": float(frame.loc[index, "fatigue"]),
                }
            )
        rows.append(
            {
                "participant": participant,
                "raw_reports": len(frame),
                "valid_1_5_fatigue_reports": int(valid.sum()),
                "first_report_utc": timestamp.min().isoformat(),
                "last_report_utc": timestamp.max().isoformat(),
                "duplicate_report_timestamps": int(timestamp.duplicated().sum()),
                "distinct_valid_fatigue_values": int(
                    frame.loc[valid, "fatigue"].nunique()
                ),
            }
        )
    return {
        "source": "https://datasets.simula.no/pmdata/",
        "repository": "https://osf.io/vx4bk/",
        "download": "All 16 participants' original wellness CSVs, plus selected p01 Fitbit files; metadata and SHA256 recorded.",
        "participants": len(rows),
        "raw_wellness_reports": sum(row["raw_reports"] for row in rows),
        "valid_1_5_fatigue_reports": sum(
            row["valid_1_5_fatigue_reports"] for row in rows
        ),
        "invalid_fatigue_reports": invalid,
        "per_person": rows,
        "native_target": "Daily wellness fatigue, ordinal 1–5. Do not convert to live fatigue 0–10.",
        "eligibility": "Strongest newly checked cohort for earlier-days/later-days personal fatigue research; day-level target only.",
        "limitations": [
            "Many daily labels support personal chronology, but they are not repeated in-game fatigue measurements.",
            "The zero fatigue entry lies outside the documented 1–5 scale; exclude or resolve from source, never treat as measured zero fatigue.",
            "Check scale direction, device timezone and signal availability before joining future predictors; use earlier observations only.",
            "Concurrent readiness, mood or other fatigue-related questionnaire answers must not enter a sensor-only model.",
            "Sixteen recreational participants do not establish performance for football players.",
        ],
    }


def main():
    report = {
        "checked_on": "2026-11-23",
        "purpose": "Find genuine fatigue datasets for same-person chronological evaluation",
        "model_fits": 0,
        "fatigueset": fatigue_set(),
        "luo_daily_fatigue": daily_fatigue(),
        "geofatigue": geo_fatigue(),
        "pmdata": pm_data(),
    }
    report["local_evidence_sha256"] = {
        str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(DATA.glob("*.json"))
    }
    REPORT.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(REPORT)
    print(
        "FatigueSet:",
        {
            k: report["fatigueset"][k]
            for k in [
                "participants",
                "visits",
                "physical_ratings",
                "ratings_with_prior_60s_motion_samples",
                "ratings_with_prior_60s_reliable_hr",
            ]
        },
    )
    print(
        "GeoFatigue outside session bounds:",
        report["geofatigue"]["reports_outside_declared_session_bounds"],
    )


if __name__ == "__main__":
    main()
