"""
Survivalence – Application Entry Point

Starts the FastAPI server with uvicorn.
Can also be used for CLI management tasks.
"""

import argparse
import sys


def main():
    parser = argparse.ArgumentParser(
        description="Survivalence – AI Video Intelligence System"
    )
    sub = parser.add_subparsers(dest="command", help="Available commands")

    # ── serve ──
    serve_p = sub.add_parser("serve", help="Start the API server")
    serve_p.add_argument("--host", default="0.0.0.0", help="Bind address")
    serve_p.add_argument("--port", type=int, default=8000, help="Port")
    serve_p.add_argument("--workers", type=int, default=1, help="Worker count")
    serve_p.add_argument("--reload", action="store_true", help="Auto-reload on changes")
    serve_p.add_argument("--log-level", default="info", help="Log level")

    # ── evaluate ──
    eval_p = sub.add_parser("evaluate", help="Run evaluation against ground truth")
    eval_p.add_argument("--gt", required=True, help="Path to ground truth JSON")
    eval_p.add_argument("--pred", required=True, help="Path to predictions JSON")
    eval_p.add_argument("--output", default="evaluation_report.json", help="Output path")

    # ── export ──
    export_p = sub.add_parser("export", help="Export retraining data")
    export_p.add_argument("--clip-dir", default="data/retraining_clips", help="Clips directory")
    export_p.add_argument("--output", default="data/training_export", help="Export directory")

    args = parser.parse_args()

    if args.command == "serve" or args.command is None:
        import uvicorn
        uvicorn.run(
            "survivalence.api.app:create_app",
            factory=True,
            host=getattr(args, "host", "0.0.0.0"),
            port=getattr(args, "port", 8000),
            workers=getattr(args, "workers", 1),
            reload=getattr(args, "reload", False),
            log_level=getattr(args, "log_level", "info"),
        )

    elif args.command == "evaluate":
        import json
        from survivalence.evaluation.metrics import (
            BehaviorEvaluator, GroundTruthEvent, PredictedEvent,
        )
        gt_data = json.loads(open(args.gt).read())
        pred_data = json.loads(open(args.pred).read())

        gt_events = [GroundTruthEvent(**e) for e in gt_data]
        pred_events = [PredictedEvent(**e) for e in pred_data]

        evaluator = BehaviorEvaluator()
        report = evaluator.evaluate(gt_events, pred_events)
        evaluator.print_report(report)
        evaluator.save_report(report, args.output)

    elif args.command == "export":
        from survivalence.mlops.pipeline import ClipSaver, RetrainingExporter
        saver = ClipSaver(output_dir=args.clip_dir)
        exporter = RetrainingExporter(saver, output_dir=args.output)
        summary = exporter.export()
        print(f"Exported {summary['total']} clips: {summary['train']} train, {summary['val']} val")

    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
