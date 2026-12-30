"""Replay the original public evaluation using the same helper as the test page.

This checks reproducibility of the saved model, not new athlete accuracy.
"""

from pathlib import Path

import joblib

from tacticaltrack.regression import replay_public_evaluation


def main():
    root = Path(__file__).resolve().parents[1]
    model_path = root / "models/public-session-rpe-v2.joblib"
    data_path = root / "data/public/soccermon/session-features.csv"
    if not model_path.exists():
        raise SystemExit("Public model missing. See docs/ai-training.md for setup.")
    artifact = joblib.load(model_path)
    report = replay_public_evaluation(artifact, data_path)
    if report["status"] == "unavailable":
        raise SystemExit(report["reason"])
    print("REAL PUBLIC-DATA MODEL TEST")
    print("Target: completed-session exertion, 0–10. This is not live fatigue.\n")
    print(f"{'Session date':<15}{'Player report':>15}{'AI estimate':>15}{'Error':>12}")
    for row in report["predictions"]:
        error = abs(row["reported"] - row["predicted"])
        print(
            f"{row['session_id']:<15}{row['reported']:>15.1f}{row['predicted']:>15.2f}{error:>12.2f}"
        )
    print(f"\nMean absolute error: {report['mae_0_10']:.2f} / 10")
    print(f"Training-mean baseline error: {report['baseline_mae_0_10']:.2f} / 10")
    print(f"Model inputs: {len(artifact['metadata']['feature_names'])}")
    print(report["description"])
    if report["status"] != "passed":
        raise SystemExit(
            "Replay differs from the saved evaluation; check dataset/model versions."
        )
    print("\nPASS: saved model reproduces its recorded evaluation.")


if __name__ == "__main__":
    main()
