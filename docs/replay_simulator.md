# Beijing Replay & Delayed-Label Simulator

This guide explains how to run `ingest/replay_simulator.py` to replay historical hourly
observations (Beijing Multi-Site from MinIO or local Parquet, and Vietnam OpenAQ +
Open-Meteo CSVs), emit delayed actual PM2.5 labels, and feed the replay output directly
into the `dbt_pm25` feature step.

---

## 1. Delay Convention & Working Assumptions

### 1.1. Reversible Working Assumption (Pending Team Confirmation in `docs/CONTRACTS.md`)

`docs/CONTRACTS.md` (§1.3, §2.1, §6.2) defines 1-hour-ahead forecasting (`target_time = event_time + 1h`)
and states that model errors must be computed only when the actual label becomes available,
but does not yet specify how the `0h / 24h / 72h` experimental delay interacts with the
8-column observation stream. Until ratified by all teams, this simulator uses the following
**reversible working assumption**:

1. **Label availability anchor:**
   For a forecast issued at `event_time` targeting `target_time = event_time + horizon_hours`
   (default `1h`), the ground-truth label arrives at:
   `label_available_at = target_time + delay_hours` (`delay_hours` in `{0, 24, 72, ...}`).
2. **Where delay applies:**
   - `delay_hours` governs the **ground-truth label stream (`delayed_labels`)** used for
     forecast evaluation (MAE/RMSE), label-based drift detection, and supervised retraining.
   - Observed `pm25_ug_m3` is **retained** in the 8-column `hourly_batches` schema so the
     feature step (`dbt_pm25`) can compute historical lag and rolling-mean features up to
     the simulated replay clock (`event_time <= as_of_utc`).
3. **Strict Anti-Leakage Rules:**
   - **Feature step:** Must only read observations emitted at or before the forecast clock
     (`read_available_batches(path, as_of_utc)` in Python, or `--vars '{"as_of_utc": "..."}'`
     in `dbt_pm25`).
   - **Scoring & retraining:** Must **never** construct targets via `shift(-1)` on
     `hourly_batches`. Instead, join predictions against matured, non-null labels from
     `delayed_labels` on `(station_id, target_time)` using
     `read_available_labels(path, as_of_utc, drop_missing=True)` or
     `join_predictions_with_available_labels(...)`.
   - *(Reversibility)*: If the team later decides raw sensor `pm25_ug_m3` itself arrives
     `delay_hours` late, only `read_available_batches` / `stg_replay_hourly_batches.sql`
     needs to mask `pm25_ug_m3 = NULL` where `event_time + delay_hours > as_of_utc`.

### 1.2. Boundary Rule for `--start`, `--end`, and Pending Labels (`>= --end`)

- The replay clock ticks over the half-open UTC interval **`[start, end)`** (`inclusive="left"`).
- Any forecast issued near the end of the window whose `label_available_at = target_time + delay_hours >= end`
  has **not matured** before the replay stops at `end - 1h`:
  - Those labels are **not** written to `delayed_labels.parquet` and are counted under
    `total_pending_labels` in `replay_manifest.json`.
  - Even at `--delay-hours 0`, forecasts issued at the final simulated hour `end - 1h` target
    `target_time = end` (`label_available_at = end`), so `1 hour × N_stations` (`12` rows for
    Beijing) remain pending at `end - 1h`.
  - Increasing `--delay-hours` by `D` hours increases `total_pending_labels` by `D × N_stations`
    (`(1 + delay_hours) × 12` for Beijing: `12` at `0h`, `300` at `24h`, `876` at `72h`).
- **Released vs. Valid Scorable Labels:**
  `replay_manifest.json` separates:
  - `total_released_labels`: all scheduled label rows with `label_available_at < end` (retaining
    raw `NaN` when the physical station had a missing observation at `target_time`).
  - `total_valid_released_labels`: released rows with finite, non-null `actual_pm25_ug_m3`
    eligible for error calculation (`CONTRACTS.md` §1.3 & §5).
  - `total_missing_released_labels`: released rows where `actual_pm25_ug_m3` is `NaN`.

---

## 2. Prerequisites

1. Python 3.11 virtual environment with development dependencies (includes `dbt-duckdb`):
   ```bash
   python3.11 -m venv .venv
   .venv/bin/python -m pip install -r requirements-dev.txt
   ```
2. Start MinIO and populate `s3://raw/beijing_pm25/` (if not already populated):
   ```bash
   docker compose up -d minio minio-init
   MINIO_ENDPOINT=http://localhost:9000 \
   MINIO_ROOT_USER=minioadmin \
   MINIO_ROOT_PASSWORD=minioadmin123 \
   .venv/bin/python -m ingest.historical_datasets --all
   ```

---

## 3. Running the Replay Simulator

### 3.1. Replay 3 Months of 2016 Beijing Data from MinIO (`0h`, `24h`, `72h`)

**Bash / Zsh:**

```bash
export MINIO_ENDPOINT=http://localhost:9000
export MINIO_ROOT_USER=minioadmin
export MINIO_ROOT_PASSWORD=minioadmin123

for delay in 0 24 72; do
  .venv/bin/python -m ingest.replay_simulator \
    --source minio \
    --start 2016-01-01T00:00:00Z \
    --end 2016-04-01T00:00:00Z \
    --delay-hours "$delay" \
    --speed 0 \
    --output-dir "data/raw/replay/beijing_2016_q1_delay${delay}h"
done
```

**fish:**

```fish
set -lx MINIO_ENDPOINT http://localhost:9000
set -lx MINIO_ROOT_USER minioadmin
set -lx MINIO_ROOT_PASSWORD minioadmin123
.venv/bin/python -m ingest.replay_simulator \
  --source minio \
  --start 2016-01-01T00:00:00Z \
  --end 2016-04-01T00:00:00Z \
  --delay-hours 24 \
  --speed 0 \
  --output-dir data/raw/replay/beijing_2016_q1_delay24h
```

### 3.2. Live Hour-by-Hour Pacing (`--speed > 0` with `--write-per-hour`)

When simulating live arrival (`--speed > 0`), pass `--write-per-hour` so each simulated hour
is atomically written to `hourly_batches/hour=YYYYMMDDTHH00Z.parquet` and
`delayed_labels/hour=YYYYMMDDTHH00Z.parquet` as the clock advances (allowing downstream
consumers to read batches while the replay process is still running):

```bash
MINIO_ENDPOINT=http://localhost:9000 \
MINIO_ROOT_USER=minioadmin \
MINIO_ROOT_PASSWORD=minioadmin123 \
.venv/bin/python -m ingest.replay_simulator \
  --source minio \
  --start 2016-01-01T00:00:00Z \
  --end 2016-01-02T00:00:00Z \
  --delay-hours 24 \
  --speed 4 \
  --write-per-hour \
  --output-dir data/raw/replay/beijing_live_demo
```

### 3.3. Replay Vietnam Data (Same 8-Column Contract)

```bash
.venv/bin/python -m ingest.replay_simulator \
  --source vietnam-csv \
  --pm25-csv data/sample/openaq_pm25_hanoi_hcmc.csv \
  --weather-csv data/sample/openmeteo_weather_hanoi_hcmc.csv \
  --start 2025-11-15T00:00:00Z \
  --end 2025-11-22T00:00:00Z \
  --delay-hours 24 \
  --output-dir data/raw/replay/vietnam_sample_delay24h
```

---

## 4. Running the `dbt_pm25` Feature Step on Replay Outputs

`dbt_pm25` supports `source_mode: 'replay_parquet'` (via `stg_replay_hourly_batches.sql`)
while preserving `'beijing_sample'` and `'vietnam_sample'`.

### 4.1. Build `pm25_hourly_features` from 3-Month 2016 Beijing Replay Output

```bash
cd dbt_pm25
../.venv/bin/dbt seed --profiles-dir .
../.venv/bin/dbt run --profiles-dir . --vars '{
  "source_mode": "replay_parquet",
  "replay_batches_path": "../data/raw/replay/beijing_2016_q1_delay24h/hourly_batches.parquet",
  "as_of_utc": "2016-03-31T23:00:00Z"
}'
../.venv/bin/dbt test --profiles-dir . --vars '{
  "source_mode": "replay_parquet",
  "replay_batches_path": "../data/raw/replay/beijing_2016_q1_delay24h/hourly_batches.parquet",
  "as_of_utc": "2016-03-31T23:00:00Z"
}'
cd ..
```

*(For live per-hour replay directories, pass `"replay_batches_path": "../data/raw/replay/beijing_live_demo/hourly_batches/hour=*.parquet"`).*

### 4.2. Build `pm25_hourly_features` from Vietnam Replay Output

```bash
cd dbt_pm25
../.venv/bin/dbt run --profiles-dir . --vars '{
  "source_mode": "replay_parquet",
  "replay_batches_path": "../data/raw/replay/vietnam_sample_delay24h/hourly_batches.parquet"
}'
../.venv/bin/dbt test --profiles-dir . --vars '{
  "source_mode": "replay_parquet",
  "replay_batches_path": "../data/raw/replay/vietnam_sample_delay24h/hourly_batches.parquet"
}'
cd ..
```

---

## 5. Reading Batches & Scoring Against Matured Non-Null Labels

```python
from pathlib import Path
import pandas as pd
from ingest.replay_simulator import (
    join_predictions_with_available_labels,
    read_available_batches,
    read_available_labels,
)

replay_dir = Path("data/raw/replay/beijing_2016_q1_delay24h")
as_of = "2016-01-03T00:00:00Z"

# 1. Read observations strictly up to as_of (works on file OR live hourly_batches/ directory)
obs = read_available_batches(replay_dir / "hourly_batches.parquet", as_of_utc=as_of)

# 2. Example persistence forecast made at 2016-01-01T23:00:00Z for target_time = 2016-01-02T00:00:00Z
issued = obs[obs["event_time"] == pd.Timestamp("2016-01-01T23:00:00Z")].copy()
predictions = pd.DataFrame(
    {
        "station_id": issued["station_id"],
        "target_time": issued["event_time"] + pd.Timedelta(hours=1),
        "predicted_pm25_ug_m3": issued["pm25_ug_m3"],
    }
).dropna(subset=["predicted_pm25_ug_m3"])

# 3. Join ONLY matured, non-null actual labels (skips NaN actual_pm25_ug_m3 automatically)
scored = join_predictions_with_available_labels(
    predictions,
    replay_dir / "delayed_labels.parquet",
    as_of_utc=as_of,
)
mae = (scored["predicted_pm25_ug_m3"] - scored["actual_pm25_ug_m3"]).abs().mean()
print(f"Matched {len(scored)} valid station labels as of {as_of}; MAE = {mae:.3f} µg/m³")

# Inspect raw vs valid matured label counts if needed:
all_released = read_available_labels(
    replay_dir / "delayed_labels.parquet", as_of, drop_missing=False
)
valid_released = read_available_labels(
    replay_dir / "delayed_labels.parquet", as_of, drop_missing=True
)
print(f"Released rows: {len(all_released)} | Valid scorable labels: {len(valid_released)}")
```
