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

## Verified Results & Evidence

### Unit & Integration Tests (No Docker Required)

- `pytest -v tests/test_retraining_orchestrator.py`: **20/20 passed** (covers scheduled promotion/reload, candidate rejection, drift `trigger_retraining=false` skip, 24h `FileCooldownStore` persistence across restarts, failure alerting, Promotion Compensation rollback on Serving version mismatch, `TrainPyTrainer`, `MlflowRegisterModelRegistry`, `VerifyChampionEvaluator`, `FeatureTableDataProvider`, `HttpServingReloader`, strict timestamp requirement in `RetrainingRequest.from_drift_event()`, and `DriftEventDispatcher` end-to-end with `watchdog.evaluators.build_drift_event`).
- `ruff check` and `ruff format --check`: **Passed**.

### Real Docker Compose E2E Runs (MinIO + PostgreSQL + MLflow + FastAPI Serving)

Five historical 2016 checkpoints were verified end-to-end on real Beijing feature data (`s3://features/pm25_hourly_features/`, `training_window_days=90`, `validation_window_days=7`, `label_delay_hours=0`) without relaxing any gate threshold:

| Checkpoint (`--as-of` UTC) | MLflow `run_id` | Candidate Version | Candidate MAE (µg/m³) | Persistence MAE (µg/m³) | CPU (s) | Outcome |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `2016-04-01T00:00:00Z` *(Q2 start)* | `1d1a39bc63ed42d5b6ff690290741dda` | v`3` | `10.761` | `8.225` | `5.52` | `rejected` *(Tier 1 Persistence Gate)* |
| `2016-06-01T00:00:00Z` *(mid-year)* | `bc117964893e44e1aac4c2f77e85dd80` | v`6` | `7.750` | `7.534` | `5.67` | `rejected` *(kept `@champion` v`1`, Serving not reloaded)* |
| `2016-07-01T00:00:00Z` *(Q3 start)* | `4dfb856ef93c439d935e79faa9dd85a0` | v`4` | `7.904` | `7.628` | `5.02` | `rejected` *(Tier 1 Persistence Gate)* |
| `2016-09-01T00:00:00Z` *(promoted)* | `188f428f6de44397826cf248178850bf` | v`7` | `4.286` | `4.454` | `5.44` | **`succeeded`** *(promoted `@champion` v`1` $\rightarrow$ v`7`, Serving reloaded)* |
| `2016-10-01T00:00:00Z` *(Q4 start)* | `adc53befe39a4e78a6880efb8fe3ae08` | v`5` | `12.331` | `7.947` | `5.09` | `rejected` *(Tier 1 Persistence Gate)* |

#### Same-Week Comparison: Champion v1 vs Candidate v7 (`2016-08-25` $\rightarrow$ `2016-09-01`)

To avoid comparing metrics across different months (June vs September), both Champion v1 (trained prior to `2016-06-01`) and Candidate v7 (trained prior to `2016-09-01`) were evaluated on the exact same September validation window (**1,988** valid samples):

| Model | MAE (µg/m³) | RMSE (µg/m³) | Notes |
| :--- | :---: | :---: | :--- |
| **Persistence Baseline** | `4.4542` | `5.9315` | Baseline on `2016-08-25` $\rightarrow$ `2016-09-01` |
| **Champion v1 (old)** | `5.5756` | `7.0806` | Evaluated on the same September window |
| **Candidate v7 (new)** | **`4.2862`** | **`5.5971`** | **23.13% lower MAE** and **20.95% lower RMSE** than v1; beats Persistence |

Post-promotion Serving verification (`http://localhost:8000`):

- `GET /health`: `{"status":"healthy","model_loaded":true,"model_name":"pm25_forecasting","model_version":"7","model_alias":"champion"}`
- `POST /predict`: returned `"status":"success"`, `"model_version":"7"`, `"model_alias":"champion"`, `"predictions":[46.43616143146436]`.

### Remaining Follow-Up Items

- Multi-month automated Beijing replay loop runner (`2016-01`–`2016-04` / 3 months continuous replay with 7-day scheduler + drift events).
- Short real-data E2E replay step in `.github/workflows/ci.yml`.
- Post-demo live Docker verification of Promotion Compensation (`POST /reload` failure/version mismatch recovery).
