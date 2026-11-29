# Beijing Replay & Delayed-Label Simulator

This guide explains how to run `ingest/replay_simulator.py` to replay historical hourly
observations (Beijing Multi-Site from MinIO or local Parquet, and Vietnam OpenAQ +
Open-Meteo CSVs) and emit delayed actual PM2.5 labels for downstream feature engineering,
drift detection, and model evaluation.

## 1. Design & Schema Compatibility

- **Input Contract (8 base columns from `docs/CONTRACTS.md` §1.2):**
  `station_id`, `event_time` (ISO 8601 UTC), `pm25_ug_m3`, `temperature_c`,
  `relative_humidity_pct`, `wind_speed_m_s`, `wind_direction_deg`, `precipitation_mm`.
  Both Beijing (`s3://raw/beijing_pm25/`) and Vietnam (`openaq_pm25_hanoi_hcmc.csv` +
  `openmeteo_weather_hanoi_hcmc.csv`) pass through `ingest/feature_contract.py` so the
  exact same replay and downstream feature pipeline works for both datasets.
- **Delayed Label Semantics (1-hour-ahead forecast by default):**
  - At simulated clock tick `sim_time`, the simulator emits:
    1. `hourly_batch`: observations with `event_time == sim_time` (8 columns).
    2. `released_labels`: actual PM2.5 labels whose `label_available_at == sim_time`,
       where `target_time = forecast_issue_time + horizon_hours` and
       `label_available_at = target_time + delay_hours`.
  - Labels with `label_available_at > sim_time` are **never** emitted early, preventing
    future-label leakage when testing `0h`, `24h`, or `72h` label delays.
  - Missing numeric measurements remain `NaN` (no imputation).

### Output Schema

1. **`hourly_batches.parquet`** (and optional `hourly_batches/hour=YYYYMMDDTHH00Z.parquet`):
   Exact 8 base columns from `docs/CONTRACTS.md`.
2. **`delayed_labels.parquet`** (and optional `delayed_labels/hour=YYYYMMDDTHH00Z.parquet`):

| Column | Type | Description |
|---|---|---|
| `station_id` | STRING | Monitoring station identifier |
| `target_time` | TIMESTAMP (UTC) | Forecast target observation timestamp |
| `actual_pm25_ug_m3` | FLOAT | True observed PM2.5 at `target_time` (`NaN` if missing) |
| `label_available_at` | TIMESTAMP (UTC) | Timestamp when label becomes available (`target_time + delay_hours`) |
| `delay_hours` | INTEGER | Configured label delay (`0`, `24`, `72`, ...) |

3. **`replay_manifest.json`**: Records source, window, delay, speed, row counts, pending
   label count, station list, and output file paths.

---

## 2. Prerequisites (MinIO)

Start only MinIO (lightweight, ~150 MB RAM) and ensure `s3://raw/beijing_pm25/` is populated:

```bash
docker compose up -d minio minio-init
```

If `raw/beijing_pm25/` is empty, populate it once using `docs/STORAGE_LAYOUT.md`:

```bash
python -m ingest.historical_datasets --all
```

---

## 3. Running the Simulator

### A. Replay 3 Months of 2016 Beijing Data from MinIO (Deliverable)

**With 24-hour label delay (default, fast batch mode `--speed 0`):**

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

**Test other delay scenarios (`0h` or `72h`) or simulated live pacing (`--speed 24` = 24 simulated hours per real second):**

```fish
# 0h delay (immediate labels)
.venv/bin/python -m ingest.replay_simulator \
  --source minio \
  --start 2016-01-01T00:00:00Z \
  --end 2016-04-01T00:00:00Z \
  --delay-hours 0 \
  --output-dir data/raw/replay/beijing_2016_q1_delay0h

# 72h delay + upload outputs to MinIO staging bucket (s3://staging/replay/beijing_2016_q1_delay72h/)
.venv/bin/python -m ingest.replay_simulator \
  --source minio \
  --start 2016-01-01T00:00:00Z \
  --end 2016-04-01T00:00:00Z \
  --delay-hours 72 \
  --upload-minio \
  --minio-prefix replay/beijing_2016_q1_delay72h \
  --output-dir data/raw/replay/beijing_2016_q1_delay72h
```

Pass `--write-per-hour` if you also want one Parquet file per simulated hour under
`hourly_batches/` and `delayed_labels/`.

### B. Replay Vietnam Sample Data (Same 8-Column Pipeline)

```fish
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

## 4. Reading Outputs from the Feature Step (Python / DuckDB / dbt)

```python
from pathlib import Path
import pandas as pd
from ingest.replay_simulator import read_available_labels

# Read 8-column hourly observation batches
batches = pd.read_parquet("data/raw/replay/beijing_2016_q1_delay24h/hourly_batches.parquet")

# Read only labels that have arrived by a specific simulated timestamp
labels = read_available_labels(
    Path("data/raw/replay/beijing_2016_q1_delay24h/delayed_labels.parquet"),
    as_of_utc="2016-01-10T00:00:00Z",
)
```

DuckDB / dbt can query the generated Parquet files directly:

```sql
SELECT *
FROM read_parquet('../data/raw/replay/beijing_2016_q1_delay24h/hourly_batches.parquet')
LIMIT 10;
```

