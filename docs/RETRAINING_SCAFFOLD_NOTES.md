# Automated Retraining Workflow – Integration & Architecture Notes

The `retraining/` package implements the automated retraining loop (`CONTRACTS.md` §6.4),
supporting both scheduled (7-day) and drift-triggered (24-hour file-persisted cooldown)
retraining runs.

## Implemented Modules

- `retraining/config.py`: Contract-aligned configuration (`training_window_days=90`,
  `validation_window_days=7`, `label_delay_hours` allowing `>= 0`, `scheduled_interval_days=7`,
  `drift_cooldown_hours=24`, and evaluation thresholds).
- `retraining/types.py`: Typed `RetrainingRequest` (including `from_drift_event()` compatible with
  `watchdog/evaluators.py::build_drift_event` and `logs/drift_events.jsonl`), `TrainingArtifact`,
  `RegisteredCandidate`, `EvaluationResult`, `RetrainingOutcome`, and `RetrainingRunRecord`.
- `retraining/ports.py`: Protocol interfaces for `DataProvider`, `Trainer`, `ModelRegistry`,
  `CandidateEvaluator`, `ServingReloader`, `CooldownStore`, `RunLogger`, and `FailureAlerter`.
- `retraining/adapters.py`: Concrete `FeatureTableDataProvider` (reads `s3://...` via
  `models/train.py::load_feature_table` or local `.csv`/`.parquet`) and `HttpServingReloader`
  (calls FastAPI `POST /reload` and verifies `model_version`).
- `retraining/trainer.py`: `TrainPyTrainer` invoking `models/train.py::train_model` with
  `publish=True` and MLflow/MinIO environment variables.
- `retraining/registry.py`: `MlflowRegisterModelRegistry` calling `models/register_model.py`
  (`--no-alias`, supporting `models:/m-...` and `--run-id`) for `register_candidate()`, and
  `MlflowClient` for `get_champion_version()`, `promote()`, and `restore_alias()`.
- `retraining/evaluator.py`: `VerifyChampionEvaluator` delegating two-tier evaluation
  (Tier 1 Persistence Gate + Tier 2 Champion Gate) to `scripts/verify_champion.py`.
- `retraining/cooldown.py`: `InMemoryCooldownStore` (for unit tests) and `FileCooldownStore`
  (atomic JSON file persistence across process restarts).
- `retraining/run_logger.py`: `JsonlRunLogger` appending `RetrainingRunRecord` entries (time,
  `cpu_seconds`, `status`, `promoted`, versions, errors) as JSON Lines.
- `retraining/orchestrator.py`: `RetrainingOrchestrator` coordinating the full loop with
  Promotion Compensation on Serving reload failures or version mismatches.
- `retraining/cli.py`: One-command CLI (`python -m retraining.cli`) loading `.env` and running
  the full loop end-to-end (supports both single scheduled/drift triggers and `--drift-events-file`).
- `retraining/dispatcher.py`: `DriftEventDispatcher` reading `logs/drift_events.jsonl`,
  deduplicating by `event_id` via `logs/processed_drift_events.json`, and invoking
  `RetrainingOrchestrator.run()`.

## Drift Event Compatibility (`drift_events.jsonl`)

`watchdog/evaluators.py::build_drift_event()` emits JSONL events to `logs/drift_events.jsonl`
containing `event_id`, `event_type`, `timestamp`, `requested_at`, `trigger_type`, and
`trigger_retraining`. Use `RetrainingRequest.from_drift_event(payload)` to convert any record
from `logs/drift_events.jsonl` directly into a `RetrainingRequest`.

## Local Tests & End-to-End Run

Unit tests (using fakes/mocks, no Docker required):

```bash
python -m pytest -q tests/test_retraining_orchestrator.py
ruff check retraining tests/test_retraining_orchestrator.py
ruff format --check retraining tests/test_retraining_orchestrator.py
```

End-to-end run against Docker Compose (MinIO, PostgreSQL, MLflow, Serving):

```bash
python -m retraining.cli \
  --input s3://features/pm25_hourly_features/ \
  --trigger scheduled \
  --as-of 2016-06-01T00:00:00Z \
  --label-delay-hours 0
```

Dispatch Watchdog drift events from `logs/drift_events.jsonl`:

```bash
python -m retraining.cli \
  --input s3://features/pm25_hourly_features/ \
  --drift-events-file logs/drift_events.jsonl \
  --label-delay-hours 0
```
