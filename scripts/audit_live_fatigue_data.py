"""Audit real reference labels before ranking live fatigue/recovery models.

This is a data-eligibility check, not model training or an accuracy benchmark.
It intentionally does not replicate end-session RPE across movement windows,
infer fatigue from speed bins, interpolate answers, or inspect demo stores.
Online-source access findings are manually verified research notes dated below;
running this script again does not automatically revalidate remote access.
"""

import argparse
import hashlib
import json
import sqlite3
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESEARCH_CHECKED_ON = "2026-11-18"
SOURCES = [
    {
        "name": "Six-person treadmill exercise and recovery",
        "url": "https://zenodo.org/records/23208045",
        "access": "embargoed_until_2027-04-07",
        "target": "Borg CR10 perceived exertion, not verified current fatigue",
        "eligible": False,
        "reason": "No public files; recovery-label coverage cannot be inspected.",
    },
    {
        "name": "French Rating-of-Fatigue validation",
        "url": "https://link.springer.com/article/10.1186/s40798-021-00316-8",
        "access": "raw_data_on_reasonable_request",
        "target": "Fatigue during cycling and resting recovery",
        "eligible": False,
        "reason": "Appropriate type of target, but no accessible raw labels verified.",
    },
    {
        "name": "Portuguese Rating-of-Fatigue validation",
        "url": "https://link.springer.com/article/10.1186/s40798-025-00822-z",
        "access": "raw_data_on_reasonable_request",
        "target": "Rating-of-Fatigue validation",
        "eligible": False,
        "reason": "Raw data available by request; supplement supplies the scale, not a verified training dataset.",
    },
    {
        "name": "Soccer players: fatigue and active recovery biomechanics",
        "url": "https://zenodo.org/records/3758980",
        "access": "public_2_57_GB_rar_archive_not_downloaded",
        "target": "Energetic cost, gait variability/stability and physiology",
        "eligible": False,
        "reason": "Published inventory does not establish timestamped current-fatigue answers during recovery. Raw label coverage unverified; not assumed absent.",
    },
    {
        "name": "Repetitive physical-task fatigue study",
        "url": "https://link.springer.com/article/10.1007/s00779-023-01718-z",
        "access": "restricted_raw_data_requires_owner_permission",
        "target": "Borg-derived pre/post round change and binary fatigue",
        "eligible": False,
        "reason": "Not openly accessible and not validated running-recovery fatigue regression.",
    },
]


def file_record(path):
    return {
        "path": str(path.relative_to(ROOT)),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def audit():
    cached = []
    specifications = [
        (
            "data/public/soccermon-longitudinal/session-features.csv",
            "player_id",
            "session_rpe_0_10",
            "Whole-session exertion; no within-recording fatigue/recovery answers.",
        ),
        (
            "data/public/running-real/bath-stage-rpe.csv",
            "participant",
            "rpe_6_20",
            "Incremental-running exertion; no labeled recovery trajectory.",
        ),
    ]
    for relative, player, target, reason in specifications:
        path = ROOT / relative
        if not path.exists():
            cached.append({"path": relative, "status": "not_cached"})
            continue
        frame = pd.read_csv(path)
        cached.append(
            {
                **file_record(path),
                "rows": len(frame),
                "people": int(frame[player].nunique()),
                "target": target,
                "reported_values": int(frame[target].notna().sum()),
                "current_fatigue_target_column_present": "fatigue_0_10" in frame,
                "eligible": False,
                "reason": reason,
            }
        )
    # Inspect the measured DB read-only. Never instantiate the service, create
    # tables, load a demo store or save/retrain a serving model for this audit.
    path = ROOT / "data/ai-training.sqlite3"
    measured = {"status": "not_present"}
    if path.exists():
        connection = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        try:
            origin = connection.execute("SELECT data_origin FROM ai_context").fetchone()
            if not origin or origin[0] != "measured":
                raise ValueError(
                    "Expected the measured database, not fictional examples."
                )
            measured = {
                "path": str(path.relative_to(ROOT)),
                "data_origin": origin[0],
                "windows": connection.execute(
                    "SELECT COUNT(*) FROM ai_windows"
                ).fetchone()[0],
                "labeled_windows": connection.execute(
                    "SELECT COUNT(*) FROM ai_windows WHERE reported_fatigue IS NOT NULL"
                ).fetchone()[0],
            }
        finally:
            connection.close()
    # An unexpected nonempty store requires an explicit temporal/phase audit,
    # not an automatic assertion that it contains suitable recovery labels.
    status = (
        "needs_measured_recording_phase_audit"
        if measured.get("labeled_windows", 0)
        else "not_run_no_verified_eligible_reference_labels"
    )
    return {
        "status": status,
        "winner": None,
        "model_fits": 0,
        "target": "player-reported current fatigue at a given moment, including recovery",
        "cached_data": cached,
        "measured_store": measured,
        "remote_research_checked_on": RESEARCH_CHECKED_ON,
        "remote_sources": SOURCES,
        "candidate_models_not_evaluated": [
            "personal Random Forest with existing window/history features",
            "personal Random Forest with explicit multi-timescale effort/recovery features",
            "Ridge with the same temporal features",
            "CatBoost with the same temporal features",
            "XGBoost with the same temporal features",
            "personal load/recovery state-space candidate",
        ],
        "required_test": {
            "labels": "Actual timestamped current-fatigue reports during both effort and recovery; never derived from speed or session exertion.",
            "inputs": "Causal sensor history, including observed rest and breaks; gaps are unknown, not assumed rest.",
            "personal_split": "Calibrate each person on earlier whole recordings; evaluate later whole recordings from that same person.",
            "game_protocol": "No actual fatigue answers supplied to the predictor or parameter updates anywhere within a held-out game. Estimated state/history may evolve from sensors.",
            "training_adaptation": "Score saved pre-answer predictions; genuine feedback can update parameters for subsequent labeled-training predictions. Report separately from no-feedback game performance.",
            "metrics": "MAE/RMSE, bias, within-one-point fraction and severe underestimation; equal weight per person/recording, plus effort/recovery/transition breakdowns.",
            "selection": "Tune only on earlier calibration recordings; reserve later recording(s) for the final comparison. Do not choose hyperparameters from final errors.",
        },
        "limits": [
            "No model accuracy or recovery time constant has been measured for the updated goal.",
            "Previous SoccerMon MAE 0.7433 concerns session exertion, not current fatigue/recovery.",
            "This is a checked-source inventory, not proof that no suitable public dataset exists.",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    lines = [
        "# Live fatigue and recovery: benchmark eligibility audit",
        "",
        f"Research access checked on {RESEARCH_CHECKED_ON}.",
        "",
        f"Status: **{result['status']}**. Model fits: **0**. Winner: **unavailable**.",
        "",
        "This run checks whether real labels support the updated goal. It does not train models or produce accuracy estimates.",
        "",
        "## Cached real data",
        "",
    ]
    for row in result["cached_data"]:
        lines.append(
            f"- `{row['path']}`: {row.get('rows', 'unavailable')} rows, {row.get('people', 'unavailable')} people. {row.get('reason', row.get('status'))}"
        )
    lines += [
        "",
        "Measured store: `" + json.dumps(result["measured_store"]) + "`.",
        "",
        "## Additional sources checked",
        "",
    ]
    for row in SOURCES:
        lines.append(
            f"- [{row['name']}]({row['url']}): {row['access']}. {row['reason']}"
        )
    lines += ["", "## Required evaluation", ""]
    for name, value in result["required_test"].items():
        lines.append(f"- **{name}:** {value}")
    lines += ["", "## Candidates awaiting real eligible data", ""]
    lines += [
        f"- {name}: not evaluated." for name in result["candidate_models_not_evaluated"]
    ]
    lines += ["", "## Limits", ""] + [f"- {value}" for value in result["limits"]]
    args.output.with_suffix(".md").write_text("\n".join(lines) + "\n")
    print(
        json.dumps(
            {
                "status": result["status"],
                "model_fits": 0,
                "winner": None,
                "measured_labeled_windows": result["measured_store"].get(
                    "labeled_windows"
                ),
                "report": str(args.output.with_suffix(".md")),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
