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

#### Chronological 5-Checkpoint 2016 Replay (`365d` Window, Zero Future Data Leakage)

To avoid future-data leakage (such as evaluating a later-trained `@champion` on earlier months), a fresh starting `@champion` (`v60`, `365d` window) was first trained strictly on data prior to `2016-03-25T00:00:00Z` (`--as-of 2016-03-25T00:00:00Z`, `validation_window=7d`, `label_delay_hours=0`, `n=1,968`, `MAE=9.5670`, `RMSE=16.5324` vs Persistence `10.3145` / `18.1325`). All five 2016 checkpoints were then executed in strict chronological order with `scripts/verify_champion.py` re-scoring the active `@champion` on each Candidate's exact validation week (`same_week_handoff`):

| Checkpoint (`--as-of` UTC) | Window | Candidate (Ver) | Candidate MAE / RMSE | Champion Before (Ver) | Champion Same-Week MAE / RMSE | Persistence MAE / RMSE | Decision | CPU (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :---: |
| `2016-03-25T00:00:00Z` *(init < Mar 25, n=1,968)* | `365d` | v`60` | `9.5670` / `16.5324` | `None` *(bootstrap)* | `N/A` | `10.3145` / `18.1325` | **`accepted`** *(initial `@champion`)* | `7.01` |
| `2016-04-01T00:00:00Z` *(Q2 start, n=1,976)* | `365d` | v`61` | `7.9438` / `13.5467` | v`60` | `7.9892` / `13.7813` | `8.2252` / `14.3954` | `rejected` *(Tier 2: ΔMAE `+0.57%` < `2.0%`)* | `6.51` |
| `2016-06-01T00:00:00Z` *(mid-year, n=1,963)* | `365d` | v`62` | `7.3464` / `11.2296` | v`60` | `7.2584` / `11.0127` | `7.5344` / `11.5022` | `rejected` *(Tier 2: ΔMAE `-1.21%`, ΔRMSE `+1.97%`)* | `6.51` |
| `2016-07-01T00:00:00Z` *(Q3 start, n=1,945)* | `365d` | v`63` | `7.4487` / `11.9417` | v`60` | `7.4457` / `11.9978` | `7.6278` / `12.5327` | `rejected` *(Tier 2: ΔMAE `-0.04%` < `2.0%`)* | `6.33` |
| `2016-09-01T00:00:00Z` *(Q3 end, n=1,988)* | `365d` | v`64` | `4.1559` / `5.5234` | v`60` | `4.1433` / `5.5052` | `4.4542` / `5.9315` | `rejected` *(Tier 2: ΔMAE `-0.30%` < `2.0%`)* | `6.32` |
| `2016-10-01T00:00:00Z` *(Q4 start, n=1,947)* | `365d` | v`65` | `8.4314` / `12.9828` | v`60` | `7.6873` / `11.6187` *(post-hoc check only)* | `7.9466` / `11.9381` | `rejected` *(Tier 1 Persistence)* | `6.40` |

Key takeaways:
- Starting strictly before `2016-03-25` (`v60`) eliminates any future-data leakage across all five checkpoints, and `scripts/verify_champion.py` (`same_week_handoff`) scores `@champion` `v60` directly on each Candidate's `handoff/validation_inputs.parquet` and `handoff/validation_predictions.csv`.
- All four spring/summer `365d` Candidates (`v61`–`v64`) passed the Tier 1 Persistence Gate (`MAE` and `RMSE` below Persistence), while `v60` already achieved nearly identical accuracy on those weeks (within ~`1%` MAE), so Tier 2 kept `v60` as `@champion` without unnecessary churn; `v65` (`2016-10-01`) failed Tier 1 Persistence and short-circuited before Tier 2, while post-hoc same-week scoring of `v60` on that week confirmed `v60` (`MAE=7.6873`, `RMSE=11.6187`) still outperformed both Persistence (`7.9466` / `11.9381`) and `v65` (`8.4314` / `12.9828`).

MLflow Run IDs (chronological `365d` run):
- `2016-03-25` (`v60`, starting `@champion`): `832b075723384911b744ad412caca419`
- `2016-04-01` (`v61`): `5aada7506eac4c45833dd4e01bcd386a`
- `2016-06-01` (`v62`): `34976cf7581c48c2acea878839bda84e`
- `2016-07-01` (`v63`): `da7d0e644e6d4a5aac3c9cc432068f92`
- `2016-09-01` (`v64`): `bc698e17f39f4d169bde68cd933199ec`
- `2016-10-01` (`v65`): `6c50557950164c769e8eb2392b392a0e`

Serving verification (`GET http://localhost:8000/health` after the 5-checkpoint sequence):
- `{"status":"healthy","model_loaded":true,"model_name":"pm25_forecasting","model_version":"60","model_alias":"champion"}`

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

### Remaining Follow-Up Items

- Multi-month automated Beijing replay loop runner (`2016-01`–`2016-04` / 3 months continuous replay with 7-day scheduler + drift events).
- Short real-data E2E replay step in `.github/workflows/ci.yml`.
- Post-demo live Docker verification of Promotion Compensation (`POST /reload` failure/version mismatch recovery).
