import argparse
import json
from pathlib import Path

from tacticaltrack.data import generate_demo, prepare
from tacticaltrack.training import train


def main():
    parser = argparse.ArgumentParser(description="TacticalTrack AI tools")
    commands = parser.add_subparsers(dest="command", required=True)
    serve = commands.add_parser(
        "serve", help="Run the backend API or the independent test console"
    )
    serve.add_argument("--mode", choices=["integration", "console"], required=True)
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int)
    demo = commands.add_parser(
        "demo", help="Generate synthetic data and train a demo-only model"
    )
    demo.add_argument("--directory", type=Path, default=Path("data/demo"))
    demo.add_argument("--model", type=Path, default=Path("models/demo.joblib"))
    build = commands.add_parser(
        "prepare", help="Extract rolling features from labeled telemetry CSV"
    )
    build.add_argument("source", type=Path)
    build.add_argument("destination", type=Path)
    build.add_argument("--stride-seconds", type=float, default=30)
    fit = commands.add_parser(
        "train", help="Train and evaluate a player-held-out classifier"
    )
    fit.add_argument("dataset", type=Path)
    fit.add_argument("--output", type=Path, default=Path("models/fatigue.joblib"))
    fit.add_argument("--data-kind", choices=["real", "synthetic"], required=True)
    fit.add_argument(
        "--algorithm", choices=["random-forest", "svm"], default="random-forest"
    )
    public = commands.add_parser(
        "public-train",
        help="Download a bounded SoccerMon subset and train whole-session exertion",
    )
    public.add_argument("--directory", type=Path, default=Path("data/public/soccermon"))
    public.add_argument(
        "--output", type=Path, default=Path("models/public-session-rpe-v2.joblib")
    )
    public.add_argument("--max-sessions", type=int, default=64)
    public.add_argument("--max-download-mb", type=float, default=600)
    personal = commands.add_parser(
        "train-reports",
        help="Train on recorded player reports and sensor feature vectors",
    )
    personal.add_argument("dataset", type=Path)
    personal.add_argument(
        "--output", type=Path, default=Path("models/personal-fatigue.joblib")
    )
    personal.add_argument(
        "--task",
        choices=["window_fatigue", "session_exertion"],
        default="window_fatigue",
    )
    args = parser.parse_args()
    try:
        if args.command == "serve":
            import uvicorn

            module = "integration" if args.mode == "integration" else "api"
            uvicorn.run(
                f"tacticaltrack.{module}:app",
                host=args.host,
                port=args.port or (8002 if args.mode == "integration" else 8001),
                workers=1,
            )
            return
        if args.command in {"public-train", "train-reports"}:
            if args.command == "public-train":
                from tacticaltrack.public_data import train_public_subset

                report = train_public_subset(
                    args.directory, args.output, args.max_sessions, args.max_download_mb
                )
            else:
                from tacticaltrack.regression import train_report_model

                report = train_report_model(args.dataset, args.output, task=args.task)
            print(
                json.dumps(
                    {
                        key: report[key]
                        for key in [
                            "task",
                            "train_rows",
                            "test_rows",
                            "mae_0_10",
                            "mean_baseline_mae_0_10",
                            "beats_mean_baseline",
                        ]
                    },
                    indent=2,
                )
            )
            return
        if args.command == "prepare":
            prepare(args.source, args.destination, args.stride_seconds)
            return
        if args.command == "demo":
            if args.model.exists():
                raise ValueError(
                    f"Refusing to overwrite {args.model}. Choose a new --model path."
                )
            source = generate_demo(args.directory)
            dataset = args.directory / "features.csv"
            prepare(source, dataset)
            report = train(dataset, args.model, data_kind="synthetic")
            print("SYNTHETIC DEMO ONLY: scores do not measure real fatigue accuracy.")
        else:
            if args.output.exists():
                raise ValueError(
                    f"Refusing to overwrite {args.output}. Choose a new --output path."
                )
            report = train(
                args.dataset,
                args.output,
                data_kind=args.data_kind,
                algorithm=args.algorithm,
            )
        print(
            json.dumps(
                {
                    key: report[key]
                    for key in [
                        "data_kind",
                        "algorithm",
                        "train_rows",
                        "test_rows",
                        "accuracy",
                        "macro_f1",
                    ]
                },
                indent=2,
            )
        )
    except (ValueError, OSError) as error:
        parser.exit(2, f"Error: {error}\n")


if __name__ == "__main__":
    main()
