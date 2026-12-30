"""Upgrade an existing demo model using saved answers, never measured data.

No examples/answers are generated. Historical model accuracy is not presented
as a new evaluation. Missing continuous movement/recovery history stays missing.
"""

import argparse
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from tacticaltrack.ai_store import AIStore
from tacticaltrack.personal_learning import PersonalLearner

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--player-id", required=True)
    parser.add_argument(
        "--database", type=Path, default=ROOT / "data/demonstration/ai-demo.sqlite3"
    )
    parser.add_argument(
        "--models-root", type=Path, default=ROOT / "models/demonstration"
    )
    args = parser.parse_args()
    database = args.database.resolve()
    # Validate origin before creating any file or fitting any model.
    connection = sqlite3.connect(f"file:{database}?mode=ro", uri=True)
    try:
        origin = connection.execute("SELECT data_origin FROM ai_context").fetchone()
        if not origin or origin[0] != "demonstration":
            raise ValueError(
                "Only an existing isolated demonstration database can be upgraded."
            )
        backup = (
            database.parent / "backups" / f"before-model-upgrade-{uuid4().hex}.sqlite3"
        )
        backup.parent.mkdir(parents=True, exist_ok=True)
        destination = sqlite3.connect(backup)
        try:
            connection.backup(destination)
        finally:
            destination.close()
    finally:
        connection.close()
    store = AIStore(f"sqlite:///{database}", data_origin="demonstration")
    learner = PersonalLearner(store, args.models_root)
    try:
        result = learner.upgrade_demo_player(args.player_id)
        metadata = store.active_model(args.player_id)["metadata"]
        report = {
            "upgraded_at_utc": datetime.now(timezone.utc).isoformat(),
            "data_origin": "demonstration",
            "player_id": args.player_id,
            "database_backup": str(backup),
            "result": result,
            "summary": {
                "status": result["status"],
                "model_version": metadata["model_version"],
                "learning_version": metadata["learning_version"],
                "learning_policy": metadata["learning_policy"],
                "training_rows": metadata["training_rows"],
                "training_sessions": len(metadata["training_session_ids"]),
                "inputs": metadata["feature_names"],
                "recovery_feature_version": metadata.get("recovery_feature_version"),
                "training_workload_coverage": metadata.get(
                    "training_workload_coverage"
                ),
                "new_labels_created": 0,
                "fresh_accuracy_evidence": False,
            },
        }
        output = (
            ROOT
            / "reports"
            / f"demo-model-upgrade-{datetime.now(timezone.utc):%Y-%m-%d}.json"
        )
        output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print(json.dumps({**report["summary"], "report": str(output)}, indent=2))
    finally:
        learner.close()
        store.close()


if __name__ == "__main__":
    main()
