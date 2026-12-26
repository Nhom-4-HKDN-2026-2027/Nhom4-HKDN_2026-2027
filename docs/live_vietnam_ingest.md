# Live Vietnam Hourly Ingestion (`OpenAQ v3` + `Open-Meteo Forecast`)

Live Vietnam ingestion pulls hourly PM2.5 and weather observations for active Hanoi and
Ho Chi Minh City stations into the 8-column `docs/CONTRACTS.md` schema:

`station_id`, `event_time`, `pm25_ug_m3`, `temperature_c`, `relative_humidity_pct`,
`wind_speed_m_s`, `wind_direction_deg`, `precipitation_mm`.

## Module Structure

- `ingest/live_vietnam_client.py` — `SlidingWindowRateLimiter` (default 50 req/min, hard cap
  59), HTTP retry/backoff on `429` (`Retry-After` / `x-ratelimit-reset`) and `5xx`,
  station discovery (`discover_vietnam_stations` with 24h cache), and live OpenAQ v3 +
  Open-Meteo Forecast (`https://api.open-meteo.com/v1/forecast`, `wind_speed_unit=ms`,
  `timezone=UTC`) fetchers.
- `ingest/live_vietnam_storage.py` — Physical bounds sanitization, 8-column normalization,
  cross-run deduplication (`deduplicate_observations` keyed on `(station_id, event_time)`),
  local date-partitioned Parquet writes, MinIO upload, and immutable per-run Cloudflare R2
  snapshot uploads (`raw/vietnam_live/<YYYY-MM>/runs/run=<UTC>[-<n>]/`).
- `ingest/live_vietnam_report.py` — 48-hour operational reporting (`generate_ingest_report`,
  defaulting to **Cloudflare R2** so reports work across ephemeral GitHub Actions runners
  after deduplicating overlapping `(station_id, event_time)` rows across runs).
- `ingest/live_vietnam_ingest.py` — Thin CLI entrypoint (`python -m ingest.live_vietnam_ingest`)
  and single-cycle orchestrator (`run_live_ingest_cycle`).

---

## 1. Automated Hourly Run via GitHub Actions + Cloudflare R2

`.github/workflows/live-vietnam-ingest.yml` runs every hour at minute `:10` UTC
(`cron: "10 * * * *"`) once merged into `main`, and can also be triggered manually via
`workflow_dispatch`.

### Required GitHub Repository Secrets (configured by Admin)

Add these 6 secrets under **Settings → Secrets and variables → Actions**:

- `OPENAQ_API_KEY` — OpenAQ API v3 key
- `SHARED_S3_ENDPOINT` — Cloudflare R2 endpoint URL (see `.env.example`)
- `SHARED_S3_BUCKET` — `nhom4-data`
- `SHARED_S3_REGION` — `auto`
- `SHARED_S3_ACCESS_KEY` — R2 **Write** access key
- `SHARED_S3_SECRET_KEY` — R2 **Write** secret key

---

## 2. Operational Commands & 48-Hour Report

`--report` reads directly from **Cloudflare R2 by default** (and deduplicates overlapping
`(station_id, event_time)` rows across all hourly runs). Pass `--from-local` only when
inspecting local disk partitions offline. The reader also includes older snapshots under
`raw/vietnam_live/runs/`. New snapshots use the UTC run month. Conditional writes prevent
replacing an existing R2 object. The reader warns and skips incomplete pairs if either
the summary or the Parquet file is missing. MinIO skips existing daily Parquet files,
so the first upload of a day does not include later hours. Use R2 for hourly reports.

Each cycle stops starting HTTP requests or scheduling retries beyond a 600-second
budget to leave time for persistence. This does not interrupt an in-flight request.
The daemon shares one rate limiter across cycles. The catalog cache is local, so a
fresh GitHub runner still requires a successful station discovery request.

The reporting window ends one hour after the latest observation. Its start is the later of
the first available observation and the requested start. Missing percentages use this full
span for every station, including stations discovered partway through the window. Failed
calls count once per run ID whose pull window overlaps the report window.

### Linux / macOS (`fish`)

```fish
# Print 48-hour operational report from Cloudflare R2 (default)
.venv/bin/dotenv run -- .venv/bin/python -m ingest.live_vietnam_ingest --report --hours 48

# Emit JSON instead of Markdown
.venv/bin/dotenv run -- .venv/bin/python -m ingest.live_vietnam_ingest --report --hours 48 --json

# Manual local pull + local report
read --silent --prompt-str 'OpenAQ API key: ' --local openaq_key
set -gx OPENAQ_API_KEY $openaq_key
set -e openaq_key
.venv/bin/python -m ingest.live_vietnam_ingest --once
.venv/bin/python -m ingest.live_vietnam_ingest --report --hours 48 --from-local
```

### Linux / macOS (`Bash` / `Zsh`)

```bash
set -a; source .env; set +a
.venv/bin/python -m ingest.live_vietnam_ingest --report --hours 48
```

### Windows (`PowerShell`)

```powershell
Get-Content .env | ForEach-Object {
    if ($_ -match '^\s*([^#][^=]+)=(.*)$') {
        [System.Environment]::SetEnvironmentVariable($matches[1].Trim(), $matches[2].Trim(), 'Process')
    }
}
.\.venv\Scripts\python.exe -m ingest.live_vietnam_ingest --report --hours 48
```

---

## 3. Sprint 4 Carry-Over: 12 `replay_manifest.json` Files on Cloudflare R2

All 12 `replay_manifest.json` files (`4 quarters × 3 delays`) and `SHA256SUMS` are stored
under `raw/beijing_replay/2016_v1/` on `nhom4-data`:

```fish
.venv/bin/dotenv run -- .venv/bin/python scripts/shared_data.py list raw/beijing_replay/2016_v1/
```
