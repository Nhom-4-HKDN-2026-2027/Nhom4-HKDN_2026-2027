# Beijing Replay & Delayed-Label Simulator

This guide explains how to run `ingest/replay_simulator.py` to load admitted 8-column
observations through `ingest.sources.load_observations()` (`beijing` from MinIO
`s3://raw/beijing_pm25/`, `vietnam_sample`, or `vietnam` configured in
`ingest/sources.toml`), release them hour by hour, emit delayed actual PM2.5 labels
(`0h`, `24h`, `72h`), and feed the replay output directly into the `dbt/` feature step.

---

## 1. Delay, Pending-Label, & Fair-Scoring Rules

### 1.1. Working Convention on Delayed Labels

`docs/CONTRACTS.md` (§1.3, §2.1, §6.2) defines 1-hour-ahead forecasting
(`target_time = event_time + 1h`) and states that model errors must be computed only when
the actual label becomes available:

1. **Label availability anchor:**
   For a forecast issued at `event_time` targeting `target_time = event_time + horizon_hours`
   (default `1h`), the ground-truth label arrives at:
   `label_available_at = target_time + delay_hours` (`delay_hours` in `{0, 24, 72, ...}`).
2. **Where delay applies:**
   - `delay_hours` governs the **ground-truth label stream (`delayed_labels`)** used for
     forecast evaluation (MAE/RMSE), label-based drift detection, and supervised retraining.
   - Observed `pm25_ug_m3` is **retained** in the 8-column `hourly_batches` schema so the
     feature step (`dbt/`) can compute historical lag and rolling-mean features up to
     the simulated replay clock (`event_time <= as_of_utc`).
3. **Strict Anti-Leakage Rules:**
   - **Feature step:** Must only read observations emitted at or before the forecast clock
     (`read_available_batches(path, as_of_utc)` in Python, or `--vars '{"as_of_utc": "..."}'`
     in `dbt/`).
   - **Scoring & retraining:** Must **never** construct targets via `shift(-1)` on
     `hourly_batches`. Instead, join predictions against matured, non-null labels from
     `delayed_labels` on `(station_id, target_time)` using
     `read_available_labels(path, as_of_utc, drop_missing=True)` or
     `join_predictions_with_available_labels(...)`.

### 1.2. Boundary Rule for Pending Labels (`>= --end`) & Fair Cross-Delay Scoring (`< --end - 72h`)

- **Pending labels after `--end` are never released:**
  The replay clock ticks over the half-open UTC interval **`[start, end)`** (`inclusive="left"`).
  Any label with `label_available_at = target_time + delay_hours >= end` has **not matured**
  before the replay ends at `end - 1h`:
  - Those labels are **not** written to `delayed_labels.parquet`; only their count is
    recorded under `total_pending_labels` in `replay_manifest.json` (`12` at `0h`, `300` at
    `24h`, `876` at `72h` for 12 Beijing stations).
- **Fair Cross-Delay Scoring Cutoff (`target_time < end - 72h`):**
  When comparing model update policies across all three delay tiers (`0h`, `24h`, `72h`) at
  the end of a replay window `[start, end)`, **all three runs must evaluate only forecasts
  before `"end - 72 hours"`** (`target_time < end - 72h`, recorded in `replay_manifest.json`
  as `common_eval_target_cutoff_utc`, e.g. `2016-03-29T00:00:00Z` for Q1 2016):
  - Use `cutoff = compute_common_target_cutoff(end_utc, max_delay_hours=72)` and pass
    `target_end_utc=cutoff` to `join_predictions_with_available_labels(...)`.
  - This guarantees `0h`, `24h`, and `72h` policies are scored on the **exact same set of
    matured, non-null ground-truth labels** (`24,996` valid station-hour labels in Q1 2016).
- **Released vs. Valid Scorable Labels in `replay_manifest.json`:**
  - `total_released_labels`: all scheduled label rows with `label_available_at < end`
    (retaining raw `NaN` when the station had a missing observation at `target_time`).
  - `total_valid_released_labels`: released rows with finite, non-null `actual_pm25_ug_m3`.
  - `total_missing_released_labels`: released rows where `actual_pm25_ug_m3` is `NaN`.

---

## 2. Prerequisites

1. Python 3.11 virtual environment with development dependencies (includes `dbt-duckdb`):

   **Linux / macOS (`fish` / `Bash` / `Zsh`):**
   ```bash
   python3.11 -m venv .venv
   .venv/bin/python -m pip install -r requirements-dev.txt
   ```

   **Windows (`PowerShell`):**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
   ```
   *(If using **Git Bash on Windows**, replace `.venv/bin/python` and `.venv/bin/dbt` in Bash
   examples below with `.venv/Scripts/python` and `.venv/Scripts/dbt`).*

2. Start MinIO and ensure `s3://raw/beijing_pm25/` is populated:

   **Linux / macOS (`fish`):**
   ```fish
   docker compose up -d minio minio-init
   set -gx MINIO_ENDPOINT http://localhost:9000
   set -gx MINIO_ROOT_USER minioadmin
   set -gx MINIO_ROOT_PASSWORD '<private-minio-password>'
   .venv/bin/python -m ingest.historical_datasets --upload-minio
   ```

   **Linux / macOS (`Bash` / `Zsh`):**
   ```bash
   docker compose up -d minio minio-init
   export MINIO_ENDPOINT=http://localhost:9000
   export MINIO_ROOT_USER=minioadmin
   export MINIO_ROOT_PASSWORD='<private-minio-password>'
   .venv/bin/python -m ingest.historical_datasets --upload-minio
   ```

   **Windows (`PowerShell`):**
   ```powershell
   docker compose up -d minio minio-init
   $env:MINIO_ENDPOINT = "http://localhost:9000"
   $env:MINIO_ROOT_USER = "minioadmin"
   $env:MINIO_ROOT_PASSWORD = "<private-minio-password>"
   .\.venv\Scripts\python.exe -m ingest.historical_datasets --upload-minio
   ```

---

## 3. Running the Replay Simulator

Source loading delegates to `ingest.sources.load_observations()` using `ingest/sources.toml`
(which verifies MinIO `manifest.json` SHA-256 checksums and runs batch quality admission
checks before replay begins).

### 3.1. Preconfigured 2016 Beijing Evaluation Windows (`Q1`–`Q4` × `0h`, `24h`, `72h`)

`ingest/replay_windows_2016.toml` defines the four quarterly 2016 Beijing evaluation windows
(covering all 366 days / `8,784` hours of leap-year 2016) with mandatory 72-hour tail cutoffs
(`target_time < end_utc - 72h`, per `docs/CONTRACTS.md` §2.5.1):

| Window | Half-open UTC interval `[start_utc, end_utc)` | Simulated hours | Batch rows (12 stations) | Fair 72h cutoff (`target_time < ...`) | Delays |
| :--- | :--- | :---: | :---: | :--- | :---: |
| `q1` | `2016-01-01T00:00:00Z` → `2016-04-01T00:00:00Z` | `2,184` | `26,208` | `2016-03-29T00:00:00Z` | `0h, 24h, 72h` |
| `q2` | `2016-04-01T00:00:00Z` → `2016-07-01T00:00:00Z` | `2,184` | `26,208` | `2016-06-28T00:00:00Z` | `0h, 24h, 72h` |
| `q3` | `2016-07-01T00:00:00Z` → `2016-10-01T00:00:00Z` | `2,208` | `26,496` | `2016-09-28T00:00:00Z` | `0h, 24h, 72h` |
| `q4` | `2016-10-01T00:00:00Z` → `2017-01-01T00:00:00Z` | `2,208` | `26,496` | `2016-12-29T00:00:00Z` | `0h, 24h, 72h` |

Inspect all preconfigured windows:

```bash
# Linux / macOS
.venv/bin/python -m ingest.replay_simulator --list-windows

# Windows (PowerShell)
.\.venv\Scripts\python.exe -m ingest.replay_simulator --list-windows
```

Run one quarter across all three delays (`0h`, `24h`, `72h`) or all `4 × 3 = 12` configs from
MinIO (observations are loaded once per window and reused across its three delay tiers):

**fish:**

```fish
set -gx MINIO_ENDPOINT http://localhost:9000
set -gx MINIO_ROOT_USER minioadmin
set -gx MINIO_ROOT_PASSWORD '<private-minio-password>'

# Run Q1 for 0h, 24h, and 72h -> data/raw/replay/beijing_2016_q1_delay{0,24,72}h
.venv/bin/python -m ingest.replay_simulator --window q1 --all-delays

# Or run all 4 quarters x 3 delays (12 output directories)
.venv/bin/python -m ingest.replay_simulator --window all --all-delays
```

**Bash / Zsh:**

```bash
export MINIO_ENDPOINT=http://localhost:9000
export MINIO_ROOT_USER=minioadmin
export MINIO_ROOT_PASSWORD='<private-minio-password>'

# Run Q1 for 0h, 24h, and 72h -> data/raw/replay/beijing_2016_q1_delay{0,24,72}h
.venv/bin/python -m ingest.replay_simulator --window q1 --all-delays

# Or run all 4 quarters x 3 delays (12 output directories)
.venv/bin/python -m ingest.replay_simulator --window all --all-delays
```

**Windows (PowerShell):**

```powershell
$env:MINIO_ENDPOINT = "http://localhost:9000"
$env:MINIO_ROOT_USER = "minioadmin"
$env:MINIO_ROOT_PASSWORD = "<private-minio-password>"

# Run Q1 for 0h, 24h, and 72h -> data/raw/replay/beijing_2016_q1_delay{0,24,72}h
.\.venv\Scripts\python.exe -m ingest.replay_simulator --window q1 --all-delays

# Or run all 4 quarters x 3 delays (12 output directories)
.\.venv\Scripts\python.exe -m ingest.replay_simulator --window all --all-delays
```

*(Pass `--delay-hours 24` with `--window q2` to run a single delay tier, or keep using explicit
`--start` / `--end` flags for custom date ranges).*

### 3.2. Custom Date-Range Replay from MinIO (`0h`, `24h`, `72h`)

**fish:**

```fish
set -gx MINIO_ENDPOINT http://localhost:9000
set -gx MINIO_ROOT_USER minioadmin
set -gx MINIO_ROOT_PASSWORD '<private-minio-password>'

for delay in 0 24 72
    .venv/bin/python -m ingest.replay_simulator \
        --source beijing \
        --start 2016-01-01T00:00:00Z \
        --end 2016-04-01T00:00:00Z \
        --delay-hours $delay \
        --speed 0 \
        --output-dir data/raw/replay/beijing_2016_q1_delay{$delay}h
end
```

**Bash / Zsh:**

```bash
export MINIO_ENDPOINT=http://localhost:9000
export MINIO_ROOT_USER=minioadmin
export MINIO_ROOT_PASSWORD='<private-minio-password>'

for delay in 0 24 72; do
  .venv/bin/python -m ingest.replay_simulator \
    --source beijing \
    --start 2016-01-01T00:00:00Z \
    --end 2016-04-01T00:00:00Z \
    --delay-hours "$delay" \
    --speed 0 \
    --output-dir "data/raw/replay/beijing_2016_q1_delay${delay}h"
done
```

**Windows (PowerShell):**

```powershell
$env:MINIO_ENDPOINT = "http://localhost:9000"
$env:MINIO_ROOT_USER = "minioadmin"
$env:MINIO_ROOT_PASSWORD = "<private-minio-password>"

foreach ($delay in 0, 24, 72) {
    .\.venv\Scripts\python.exe -m ingest.replay_simulator `
        --source beijing `
        --start 2016-01-01T00:00:00Z `
        --end 2016-04-01T00:00:00Z `
        --delay-hours $delay `
        --speed 0 `
        --output-dir "data/raw/replay/beijing_2016_q1_delay${delay}h"
}
```

### 3.3. Live Hour-by-Hour Pacing (`--speed > 0` with `--write-per-hour`)

When simulating live arrival (`--speed > 0`), pass `--write-per-hour` so each simulated hour
is atomically written to `hourly_batches/hour=YYYYMMDDTHH00Z.parquet` and
`delayed_labels/hour=YYYYMMDDTHH00Z.parquet` as the clock advances:

**Linux / macOS (`fish` / `Bash` / `Zsh`):**

```bash
.venv/bin/python -m ingest.replay_simulator \
    --source beijing \
    --start 2016-01-01T00:00:00Z \
    --end 2016-01-02T00:00:00Z \
    --delay-hours 24 \
    --speed 4 \
    --write-per-hour \
    --output-dir data/raw/replay/beijing_live_demo
```

**Windows (`PowerShell`):**

```powershell
.\.venv\Scripts\python.exe -m ingest.replay_simulator `
    --source beijing `
    --start 2016-01-01T00:00:00Z `
    --end 2016-01-02T00:00:00Z `
    --delay-hours 24 `
    --speed 4 `
    --write-per-hour `
    --output-dir data/raw/replay/beijing_live_demo
```

### 3.4. Replay Vietnam Data (Same 8-Column Contract via `load_observations`)

**fish:**

```fish
for delay in 0 24 72
    .venv/bin/python -m ingest.replay_simulator \
        --source vietnam_sample \
        --start 2025-11-15T00:00:00Z \
        --end 2025-11-22T00:00:00Z \
        --delay-hours $delay \
        --output-dir data/raw/replay/vietnam_sample_delay{$delay}h
end
```

**Bash / Zsh:**

```bash
for delay in 0 24 72; do
  .venv/bin/python -m ingest.replay_simulator \
    --source vietnam_sample \
    --start 2025-11-15T00:00:00Z \
    --end 2025-11-22T00:00:00Z \
    --delay-hours "$delay" \
    --output-dir "data/raw/replay/vietnam_sample_delay${delay}h"
done
```

**Windows (PowerShell):**

```powershell
foreach ($delay in 0, 24, 72) {
    .\.venv\Scripts\python.exe -m ingest.replay_simulator `
        --source vietnam_sample `
        --start 2025-11-15T00:00:00Z `
        --end 2025-11-22T00:00:00Z `
        --delay-hours $delay `
        --output-dir "data/raw/replay/vietnam_sample_delay${delay}h"
}
```

Verified `replay_manifest.json` counts on `vietnam_sample` (`168` simulated hours, `815` batch
rows across 5 stations `2161292`, `3276359`, `4946812`, `4946813`, `6123215`; common 72h cutoff
`< 2025-11-19T00:00:00Z`):
- `0h`: `810` released labels (`810` valid, `0` missing), `0` pending
- `24h`: `701` released labels (`701` valid, `0` missing), `109` pending
- `72h`: `461` released labels (`461` valid, `0` missing), `349` pending

*(Use `--source vietnam` to replay the configured 2-year Vietnam backfill from `ingest/vietnam_pipeline.toml`).*

---

## 4. Running the `dbt/` Feature Step on Replay Outputs

`dbt/` defaults to `source_mode: 'beijing_minio'` (reading all 420,768 rows from
`s3://raw/beijing_pm25/` and exporting partitioned Parquet to
`s3://features/pm25_hourly_features`), while supporting `source_mode: 'replay_parquet'`
(via `stg_replay_hourly_batches.sql`), `'beijing_sample'`, and `'vietnam_sample'`.

**Linux / macOS (`fish` / `Bash` / `Zsh`):**

```bash
cd dbt
../.venv/bin/dbt seed --profiles-dir .

# Build & test pm25_hourly_features on 3-month 2016 Beijing replay output
../.venv/bin/dbt run --profiles-dir . --vars '{"source_mode": "replay_parquet", "replay_batches_path": "../data/raw/replay/beijing_2016_q1_delay24h/hourly_batches.parquet", "as_of_utc": "2016-03-31T23:00:00Z", "features_output_path": "../data/raw/replay/beijing_2016_q1_delay24h/features_parquet"}'
../.venv/bin/dbt test --profiles-dir . --vars '{"source_mode": "replay_parquet", "replay_batches_path": "../data/raw/replay/beijing_2016_q1_delay24h/hourly_batches.parquet", "as_of_utc": "2016-03-31T23:00:00Z", "features_output_path": "../data/raw/replay/beijing_2016_q1_delay24h/features_parquet"}'

# Build & test pm25_hourly_features on Vietnam replay output
../.venv/bin/dbt run --profiles-dir . --vars '{"source_mode": "replay_parquet", "replay_batches_path": "../data/raw/replay/vietnam_sample_delay24h/hourly_batches.parquet", "features_output_path": "../data/raw/replay/vietnam_sample_delay24h/features_parquet"}'
../.venv/bin/dbt test --profiles-dir . --vars '{"source_mode": "replay_parquet", "replay_batches_path": "../data/raw/replay/vietnam_sample_delay24h/hourly_batches.parquet", "features_output_path": "../data/raw/replay/vietnam_sample_delay24h/features_parquet"}'
cd ..
```

**Windows (`PowerShell`):**

```powershell
Push-Location dbt
..\.venv\Scripts\dbt.exe seed --profiles-dir .

# Build & test pm25_hourly_features on 3-month 2016 Beijing replay output
..\.venv\Scripts\dbt.exe run --profiles-dir . --vars "{source_mode: replay_parquet, replay_batches_path: ../data/raw/replay/beijing_2016_q1_delay24h/hourly_batches.parquet, as_of_utc: '2016-03-31T23:00:00Z', features_output_path: ../data/raw/replay/beijing_2016_q1_delay24h/features_parquet}"
..\.venv\Scripts\dbt.exe test --profiles-dir . --vars "{source_mode: replay_parquet, replay_batches_path: ../data/raw/replay/beijing_2016_q1_delay24h/hourly_batches.parquet, as_of_utc: '2016-03-31T23:00:00Z', features_output_path: ../data/raw/replay/beijing_2016_q1_delay24h/features_parquet}"

# Build & test pm25_hourly_features on Vietnam replay output
..\.venv\Scripts\dbt.exe run --profiles-dir . --vars "{source_mode: replay_parquet, replay_batches_path: ../data/raw/replay/vietnam_sample_delay24h/hourly_batches.parquet, features_output_path: ../data/raw/replay/vietnam_sample_delay24h/features_parquet}"
..\.venv\Scripts\dbt.exe test --profiles-dir . --vars "{source_mode: replay_parquet, replay_batches_path: ../data/raw/replay/vietnam_sample_delay24h/hourly_batches.parquet, features_output_path: ../data/raw/replay/vietnam_sample_delay24h/features_parquet}"
Pop-Location
```

---

## 5. Scoring Across `0h / 24h / 72h` Using the Common `end - 72h` Cutoff

```python
from pathlib import Path
import pandas as pd
from ingest.replay_simulator import (
    compute_common_target_cutoff,
    join_predictions_with_available_labels,
    read_available_batches,
)

end_utc = "2016-04-01T00:00:00Z"
last_sim_hour = "2016-03-31T23:00:00Z"
common_cutoff = compute_common_target_cutoff(end_utc, max_delay_hours=72)  # 2016-03-29T00:00:00Z

# Example persistence predictions issued across Q1 2016
obs = read_available_batches(
    Path("data/raw/replay/beijing_2016_q1_delay24h/hourly_batches.parquet"),
    as_of_utc=last_sim_hour,
)
predictions = pd.DataFrame(
    {
        "station_id": obs["station_id"],
        "target_time": obs["event_time"] + pd.Timedelta(hours=1),
        "predicted_pm25_ug_m3": obs["pm25_ug_m3"],
    }
).dropna(subset=["predicted_pm25_ug_m3"])

for delay in (0, 24, 72):
    labels_path = Path(f"data/raw/replay/beijing_2016_q1_delay{delay}h/delayed_labels.parquet")
    scored = join_predictions_with_available_labels(
        predictions,
        labels_path,
        as_of_utc=last_sim_hour,
        target_end_utc=common_cutoff,
    )
    mae = (scored["predicted_pm25_ug_m3"] - scored["actual_pm25_ug_m3"]).abs().mean()
    print(f"delay={delay:2d}h | scored={len(scored)} labels (< {common_cutoff}) | MAE={mae:.3f}")
```

---

## 6. Running the Rollback Watchdog Demo on Replay Outputs

Once Q1 2016 replay outputs (`data/raw/replay/beijing_2016_q1_delay{0,24,72}h`) or a February
2016 slice (`data/raw/replay/beijing_2016_feb_delay{0,24,72}h`) are generated and the MLflow
stack (`docker compose up -d minio minio-init postgres mlflow`) is running, execute the
slow-path rollback watchdog demo directly against the replay directories:

**Linux / macOS (`fish` / `Bash` / `Zsh`):**

```bash
.venv/bin/python scripts/demo_watchdog_replay.py --prefix beijing_2016_q1_delay
```

**Windows (`PowerShell`):**

```powershell
.\.venv\Scripts\python.exe scripts\demo_watchdog_replay.py --prefix beijing_2016_q1_delay
```

The `<private-minio-password>` examples are placeholders. Load the real value privately from local `.env`; never commit the credential.
