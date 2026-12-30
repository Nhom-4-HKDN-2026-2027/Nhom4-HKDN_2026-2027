"""CLI entrypoint to run one end-to-end automated retraining cycle."""

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv

from retraining.adapters import FeatureTableDataProvider, HttpServingReloader
from retraining.config import RetrainingConfig
from retraining.cooldown import FileCooldownStore
from retraining.dispatcher import DriftEventDispatcher
from retraining.evaluator import VerifyChampionEvaluator
from retraining.orchestrator import RetrainingOrchestrator
from retraining.registry import MlflowRegisterModelRegistry
from retraining.run_logger import JsonlRunLogger
from retraining.trainer import TrainPyTrainer
from retraining.types import RetrainingRequest, RunStatus, TriggerType


def _parse_utc(raw: str | None) -> datetime:
    if not raw:
        return datetime.now(timezone.utc)
    normalized = raw.strip().replace("Z", "+00:00")
    dt = datetime.fromisoformat(normalized)
    if dt.tzinfo is None or dt.utcoffset() is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run one automated retraining cycle (load -> train -> register -> verify -> reload)."
    )
    parser.add_argument(
        "--input",
        default="s3://features/pm25_hourly_features/",
        help="Input feature table URI (default: s3://features/pm25_hourly_features/)",
    )
    parser.add_argument(
        "--trigger",
        choices=[TriggerType.SCHEDULED.value, TriggerType.DRIFT.value],
        default=TriggerType.SCHEDULED.value,
        help="Trigger type for this retraining run",
    )
    parser.add_argument(
        "--as-of",
        default=None,
        help="UTC timestamp for validation_end (ISO-8601, e.g. 2016-06-01T00:00:00Z)",
    )
    parser.add_argument(
        "--label-delay-hours",
        type=int,
        default=0,
        help="Label delay in hours (default: 0 for demo/replay)",
    )
    validation_group = parser.add_mutually_exclusive_group()
    validation_group.add_argument(
        "--validation-window-weeks",
        type=int,
        choices=[1, 2, 4],
        default=None,
        help="Validation window length in weeks (1, 2, or 4; default: 1 week / 7 days)",
    )
    validation_group.add_argument(
        "--validation-window-days",
        type=int,
        default=None,
        help="Validation window length in days (default: 7; mutually exclusive with --validation-window-weeks)",
    )
    parser.add_argument(
        "--training-window-days",
        type=int,
        default=365,
        help="Training window length in days (default: 365)",
    )
    parser.add_argument(
        "--event-id",
        default=None,
        help="Optional drift event ID when --trigger drift",
    )
    parser.add_argument(
        "--trigger-retraining",
        action="store_true",
        help="Set trigger_retraining=True for drift triggers",
    )
    parser.add_argument(
        "--serving-url",
        default=None,
        help="Serving API base URL (default: SERVING_URL env or http://localhost:8000)",
    )
    parser.add_argument(
        "--cooldown-file",
        default="logs/retraining_cooldown.json",
        help="JSON file path to persist 24h drift cooldown",
    )
    parser.add_argument(
        "--log-file",
        default="logs/retraining_runs.jsonl",
        help="JSON Lines file path to append run records",
    )
    parser.add_argument(
        "--drift-events-file",
        default=None,
        help="Optional Watchdog drift_events.jsonl file to dispatch instead of a single request",
    )
    parser.add_argument(
        "--drift-state-file",
        default="logs/processed_drift_events.json",
        help="JSON file tracking processed drift event IDs",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    repo_root = Path(__file__).resolve().parent.parent
    load_dotenv(repo_root / ".env")

    args = build_parser().parse_args(argv)
    requested_at = _parse_utc(args.as_of)

    config = RetrainingConfig(
        model_name=os.getenv("MODEL_NAME", "pm25_forecasting"),
        experiment_name=os.getenv("EXPERIMENT_NAME", "pm25_forecasting"),
        model_alias=os.getenv("MODEL_ALIAS", "champion"),
        training_window_days=args.training_window_days,
        validation_window_days=args.validation_window_days,
        validation_window_weeks=args.validation_window_weeks,
        label_delay_hours=args.label_delay_hours,
    )

    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
    serving_url = args.serving_url or os.getenv("SERVING_URL", "http://localhost:8000")
    runtime_env = {
        key: value
        for key in (
            "MLFLOW_TRACKING_URI",
            "MLFLOW_S3_ENDPOINT_URL",
            "AWS_ACCESS_KEY_ID",
            "AWS_SECRET_ACCESS_KEY",
            "AWS_DEFAULT_REGION",
            "MODEL_NAME",
            "MODEL_ALIAS",
        )
        if (value := os.getenv(key)) is not None
    }
    runtime_env.setdefault("MLFLOW_TRACKING_URI", tracking_uri)

    orchestrator = RetrainingOrchestrator(
        config=config,
        data_provider=FeatureTableDataProvider(args.input),
        trainer=TrainPyTrainer(tracking_uri=tracking_uri, publish=True, env=runtime_env),
        registry=MlflowRegisterModelRegistry(tracking_uri=tracking_uri, env=runtime_env),
        evaluator=VerifyChampionEvaluator(env=runtime_env),
        serving=HttpServingReloader(serving_url=serving_url),
        cooldown_store=FileCooldownStore(args.cooldown_file),
        run_logger=JsonlRunLogger(args.log_file),
    )

    if args.drift_events_file:
        dispatcher = DriftEventDispatcher(orchestrator, state_file=args.drift_state_file)
        outcomes = dispatcher.dispatch_file(args.drift_events_file)
        print(
            json.dumps(
                [
                    {
                        "run_id": o.run_id,
                        "status": o.status.value,
                        "promoted": o.promoted,
                        "candidate_version": o.candidate_version,
                        "champion_before": o.champion_before,
                        "message": o.message,
                    }
                    for o in outcomes
                ],
                indent=2,
                ensure_ascii=False,
            )
        )
        return 1 if any(o.status is RunStatus.FAILED for o in outcomes) else 0

    trigger_type = TriggerType(args.trigger)
    request = RetrainingRequest(
        trigger_type=trigger_type,
        requested_at=requested_at,
        event_id=args.event_id,
        trigger_retraining=args.trigger_retraining if trigger_type is TriggerType.DRIFT else None,
    )
    outcome = orchestrator.run(request)
    print(
        json.dumps(
            {
                "run_id": outcome.run_id,
                "status": outcome.status.value,
                "promoted": outcome.promoted,
                "candidate_version": outcome.candidate_version,
                "champion_before": outcome.champion_before,
                "message": outcome.message,
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 1 if outcome.status is RunStatus.FAILED else 0


if __name__ == "__main__":
    sys.exit(main())
