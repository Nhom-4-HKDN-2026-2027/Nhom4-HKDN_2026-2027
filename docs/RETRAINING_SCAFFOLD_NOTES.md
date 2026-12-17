# Automated Retraining Workflow – Integration & Architecture Notes

The `retraining/` package implements the automated retraining loop (`CONTRACTS.md` §6.4),
supporting both scheduled (7-day) and drift-triggered (24-hour file-persisted cooldown)
retraining runs.

## Implemented Modules

- `retraining/config.py`: Contract-aligned configuration (`training_window_days=365` per Sprint 2 review,
  `validation_window_days=7`, `label_delay_hours` allowing `>= 0`, `scheduled_interval_days=7`,
  `drift_cooldown_hours=24`, and evaluation thresholds).
- `retraining/types.py`: Typed `RetrainingRequest` (including `from_drift_event()` compatible with
  both AI `drift_event/1.0` (`detected_at.time` / `window.end_time` and `retrain.trigger`) and
  Watchdog `logs/drift_events.jsonl`), `TrainingArtifact`,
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
- `retraining/dispatcher.py`: `DriftEventDispatcher` reading JSONL (`logs/drift_events.jsonl`) or
  JSON array (`drift_events_beijing.json`) drift events, deduplicating by `event_id` via
  `logs/processed_drift_events.json`, and invoking `RetrainingOrchestrator.run()`.

## Drift Event Compatibility (`drift_event/1.0` & `drift_events.jsonl`)

`RetrainingRequest.from_drift_event(payload)` accepts both:

1. **Standardized AI `drift_event/1.0` (`PR #74`):** reads `detected_at.time` (fallback `window.end_time`), normalizes naive timestamps to UTC, and maps `retrain.trigger` to `trigger_retraining`.
2. **Legacy / Watchdog flat JSONL (`watchdog/evaluators.py::build_drift_event()`):** reads top-level `requested_at` / `timestamp` and `trigger_retraining`.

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

- `pytest -v tests/test_retraining_orchestrator.py`: **23/23 passed** (covers scheduled promotion/reload, candidate rejection, drift `trigger_retraining=false` skip, 24h `FileCooldownStore` persistence across restarts, failure alerting, Promotion Compensation rollback on Serving version mismatch, `TrainPyTrainer`, `MlflowRegisterModelRegistry`, `VerifyChampionEvaluator`, `FeatureTableDataProvider`, `HttpServingReloader`, strict timestamp requirement and `drift_event/1.0` parsing in `RetrainingRequest.from_drift_event()`, `365`-day default window in `RetrainingConfig`/`cli`, and `DriftEventDispatcher` end-to-end with both Watchdog JSONL and `drift_event/1.0` JSON arrays).
- `ruff check` and `ruff format --check`: **Passed**.

### Real Docker Compose E2E Runs (MinIO + PostgreSQL + MLflow + FastAPI Serving)

#### Window Comparison: 90 Days vs 365 Days Across 5 Historical 2016 Checkpoints

All five 2016 checkpoints were run end-to-end on real Beijing feature data (`s3://features/pm25_hourly_features/`, `validation_window_days=7`, `label_delay_hours=0`) without relaxing any gate threshold. To ensure fair comparison, **Champion MAE** and **Persistence MAE** are evaluated on the **exact same 7-day validation week** as each checkpoint's Candidate:

| Checkpoint (`--as-of` UTC) | Window | Candidate (Ver) | Candidate MAE (µg/m³) | Champion Before (Ver) | Champion MAE (Same Week) | Persistence MAE (Same Week) | Decision | CPU (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :---: |
| `2016-04-01T00:00:00Z` *(Q2 start, n=1,976)* | `90d` | v`3` | `10.7607` | v`1` | `6.1784` | `8.2252` | `rejected` *(Tier 1 Persistence)* | `5.52` |
| `2016-04-01T00:00:00Z` *(Q2 start, n=1,976)* | **`365d`** | v`53` | **`7.9438`** | v`7` | `10.8113` *(Tier 2 ref: `4.2862`)* | `8.2252` | `rejected` *(Tier 2 Champion)* | `7.28` |
| `2016-06-01T00:00:00Z` *(mid-year, n=1,963)* | `90d` | v`6` | `7.7504` | v`1` | `7.7504` | `7.5344` | `rejected` *(Tier 1 Persistence)* | `5.67` |
| `2016-06-01T00:00:00Z` *(mid-year, n=1,963)* | **`365d`** | v`54` | **`7.3464`** | v`7` | `6.0858` | `7.5344` | `rejected` *(Tier 2 Champion)* | `7.05` |
| `2016-07-01T00:00:00Z` *(Q3 start, n=1,945)* | `90d` | v`4` | `7.9040` | v`1` | `8.3728` | `7.6278` | `rejected` *(Tier 1 Persistence)* | `5.02` |
| `2016-07-01T00:00:00Z` *(Q3 start, n=1,945)* | **`365d`** | v`55` | **`7.4487`** | v`7` | `6.1221` | `7.6278` | `rejected` *(Tier 2 Champion)* | `6.76` |
| `2016-09-01T00:00:00Z` *(Q3 end, n=1,988)* | `90d` | v`7` | `4.2862` | v`1` | `5.5756` | `4.4542` | **`accepted`** *(v`1` $\rightarrow$ v`7`)* | `5.44` |
| `2016-09-01T00:00:00Z` *(Q3 end, n=1,988)* | **`365d`** | v`56` | **`4.1559`** | v`7` | `4.2862` | `4.4542` | **`accepted`** *(v`7` $\rightarrow$ v`56`, Serving reloaded)* | `7.57` |
| `2016-10-01T00:00:00Z` *(Q4 start, n=1,947)* | `90d` | v`5` | `12.3306` | v`1` | `8.8283` | `7.9466` | `rejected` *(Tier 1 Persistence)* | `5.09` |
| `2016-10-01T00:00:00Z` *(Q4 start, n=1,947)* | **`365d`** | v`57` | **`8.4314`** | v`56` | `9.0831` | `7.9466` | `rejected` *(Tier 1 Persistence)* | `6.81` |

Key takeaways:
- Switching from `90d` to `365d` **lowered Candidate MAE on all 5 checkpoints** (notably `10.7607` $\rightarrow$ `7.9438` on Apr 1 and `12.3306` $\rightarrow$ `8.4314` on Oct 1), allowing Apr 1 (`v53`), Jun 1 (`v54`), and Jul 1 (`v55`) to pass the Tier 1 Persistence Gate where all three `90d` runs failed.
- At `2016-09-01`, `365d` Candidate `v56` (`MAE = 4.1559`, `RMSE = 5.5234`) outperformed `90d` Champion `v7` (`MAE = 4.2862`, `RMSE = 5.5971`) by **3.04% MAE** on the exact same week and was promoted to `@champion`.
- Note on Tier 2 evaluation: `scripts/verify_champion.py` compares the Candidate's current-week MAE against the Champion's stored MLflow run MAE (`4.2862` for `v7`), which is why `v53` (`7.9438`) was rejected at Tier 2 despite outperforming `v7` (`10.8113`) when both are evaluated on the April validation week.

MLflow Run IDs (`365d` checkpoints):
- `2016-04-01` (`v53`): `dd4aa775cdd54d6c96bf966ae1333b10`
- `2016-06-01` (`v54`): `b36569aef24145d1813e4846f793bd48`
- `2016-07-01` (`v55`): `4e567be2ad8c454a96b5f892beee19e0`
- `2016-09-01` (`v56`): `e86b5f541bda43b8990c3344f2024df9`
- `2016-10-01` (`v57`): `29cdc7fdef9a4c31958ad2da9090cf07`

#### End-to-End Drift-Triggered Run (`drift_event/1.0`, PR #74)

Dispatched Khiêm's standardized `drift_event/1.0` Beijing event (`beijing:ks_harmonic_neff:w0149`, `detected_at.time = "2016-02-06T23:00:00"`, `retrain.trigger = true`) from `notebooks/label_free_detection_prototype/label_free_drift_detection.ipynb` through `DriftEventDispatcher`:

```bash
python -m retraining.cli \
  --input s3://features/pm25_hourly_features/ \
  --drift-events-file logs/drift_events_khiem_v1.json \
  --drift-state-file logs/drift_v1_processed.json \
  --cooldown-file logs/drift_v1_cooldown.json \
  --log-file logs/drift_v1_runs.jsonl \
  --label-delay-hours 0
```

Run record written to `logs/drift_v1_runs.jsonl` (MLflow run `55c752a97e7747d690dcd3e8c9bfbcbd`, validation window `2016-01-30T23:00:00Z` $\rightarrow$ `2016-02-06T23:00:00Z`, `102,258` train samples / `1,984` validation samples; Candidate `v58` MAE `5.7863` < Persistence MAE `6.0343`, RMSE `10.6960` < `11.3119`, rejected at Tier 2 vs `@champion` `v56` MAE `4.1559`):

```json
{"candidate_version": "58", "champion_before": "56", "cpu_seconds": 6.906191, "error": null, "event_id": "beijing:ks_harmonic_neff:w0149", "finished_at": "2026-12-15T11:29:38.577545+00:00", "promoted": false, "requested_at": "2016-02-06T23:00:00+00:00", "run_id": "ed2b40f5a6344f54a26b45fa0e37a61e", "started_at": "2026-12-15T11:29:22.038261+00:00", "status": "rejected", "trigger_type": "drift"}
```

#### Same-Week Comparison: Champion v1 vs Candidate v7 (`2016-08-25` $\rightarrow$ `2016-09-01`, 90d Baseline)

To avoid comparing metrics across different months (June vs September), both Champion v1 (trained prior to `2016-06-01`) and Candidate v7 (trained prior to `2016-09-01`) were evaluated on the exact same September validation window (**1,988** valid samples):

| Model | MAE (µg/m³) | RMSE (µg/m³) | Notes |
| :--- | :---: | :---: | :--- |
| **Persistence Baseline** | `4.4542` | `5.9315` | Baseline on `2016-08-25` $\rightarrow$ `2016-09-01` |
| **Champion v1 (old)** | `5.5756` | `7.0806` | Evaluated on the same September window |
| **Candidate v7 (new)** | **`4.2862`** | **`5.5971`** | **23.13% lower MAE** and **20.95% lower RMSE** than v1; beats Persistence |

Post-promotion Serving verification (`http://localhost:8000`, after `v56` promotion):

- `GET /health`: `{"status":"healthy","model_loaded":true,"model_name":"pm25_forecasting","model_version":"56","model_alias":"champion"}`

### Remaining Follow-Up Items

- Multi-month automated Beijing replay loop runner (`2016-01`–`2016-04` / 3 months continuous replay with 7-day scheduler + drift events).
- Short real-data E2E replay step in `.github/workflows/ci.yml`.
- Post-demo live Docker verification of Promotion Compensation (`POST /reload` failure/version mismatch recovery).
