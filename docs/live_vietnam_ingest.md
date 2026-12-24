# Live Vietnam Hourly Ingestion (`OpenAQ v3` + `Open-Meteo Forecast`)

`ingest/live_vietnam_ingest.py` pulls live hourly PM2.5 and weather observations for
active Hanoi and Ho Chi Minh City stations into the 8-column `docs/CONTRACTS.md` schema:

`station_id`, `event_time`, `pm25_ug_m3`, `temperature_c`, `relative_humidity_pct`,
`wind_speed_m_s`, `wind_direction_deg`, `precipitation_mm`.

Key design choices:
- **Live weather endpoint:** Uses `https://api.open-meteo.com/v1/forecast`
  (`wind_speed_unit=ms`, `timezone=UTC`, `past_hours >= 24`) instead of the ERA5 archive
  endpoint (which has a 5-day delay).
- **Rate limiting & resilience:** Caps requests with `SlidingWindowRateLimiter`
  (default `50 requests / minute`, hard cap `<= 60`), retries HTTP `429`
  (`Retry-After` / `x-ratelimit-reset`) and `5xx`/timeouts with exponential backoff,
  isolates per-station failures, and logs missing hours instead of failing the job.
- **Idempotent storage:** Upserts local Parquet partitions (`date=YYYY-MM-DD/data.parquet`)
  keyed on `(station_id, event_time)` preferring non-null newer observations. Uploads
  immutable per-run snapshots to Cloudflare R2 (`raw/vietnam_live/runs/run=<UTC>/`) so
  existing R2 objects are never overwritten.

---

## 1. Automated Hourly Run via GitHub Actions + Cloudflare R2 (Recommended)

`.github/workflows/live-vietnam-ingest.yml` runs every hour at minute `:10` UTC
(`cron: "10 * * * *"`) once merged into `main`, and can also be triggered manually via
`workflow_dispatch`.

### Required GitHub Repository Secrets (configured by Admin)

Ask the repository admin to add these 6 secrets under
**Settings → Secrets and variables → Actions**:

- `OPENAQ_API_KEY` — OpenAQ API v3 key
- `SHARED_S3_ENDPOINT` — Cloudflare R2 endpoint URL (see `.env.example`)
- `SHARED_S3_BUCKET` — `nhom4-data`
- `SHARED_S3_REGION` — `auto`
- `SHARED_S3_ACCESS_KEY` — R2 **Write** access key
- `SHARED_S3_SECRET_KEY` — R2 **Write** secret key

---

## 2. Manual Local Commands

### Linux / macOS (`fish`)

```fish
read --silent --prompt-str 'OpenAQ API key: ' --local openaq_key
set -gx OPENAQ_API_KEY $openaq_key
set -e openaq_key

# Run one pull locally (default lookback: 6h)
.venv/bin/python -m ingest.live_vietnam_ingest --once

# Run continuously every hour (optionally syncing to local MinIO s3://raw/vietnam_live/)
.venv/bin/python -m ingest.live_vietnam_ingest --daemon --interval-seconds 3600 --upload-minio

# Print 48-hour operational report (local)
.venv/bin/python -m ingest.live_vietnam_ingest --report --hours 48

# Print 48-hour operational report from Cloudflare R2 (uses SHARED_S3_* in .env)
.venv/bin/dotenv run -- .venv/bin/python -m ingest.live_vietnam_ingest --report --hours 48 --from-r2
```

### Linux / macOS (`Bash` / `Zsh`)

```bash
read -r -s -p "OpenAQ API key: " OPENAQ_API_KEY && echo
export OPENAQ_API_KEY

.venv/bin/python -m ingest.live_vietnam_ingest --once
.venv/bin/python -m ingest.live_vietnam_ingest --report --hours 48

set -a; source .env; set +a
.venv/bin/python -m ingest.live_vietnam_ingest --report --hours 48 --from-r2
```

### Windows (`PowerShell`)

```powershell
$sec = Read-Host "OpenAQ API key" -AsSecureString
$env:OPENAQ_API_KEY = [System.Net.NetworkCredential]::new("", $sec).Password
Remove-Variable sec

.\.venv\Scripts\python.exe -m ingest.live_vietnam_ingest --once
.\.venv\Scripts\python.exe -m ingest.live_vietnam_ingest --report --hours 48
```

---

## 3. Sprint 4 Carry-Over: Upload 12 `replay_manifest.json` Files to Cloudflare R2

Once `SHARED_S3_ACCESS_KEY` and `SHARED_S3_SECRET_KEY` (Write key) are set in `.env`:

```fish
# fish: inspect existing keys first so PR #82 overwrite guard is respected
.venv/bin/dotenv run -- .venv/bin/python scripts/shared_data.py list raw/beijing_replay/

# Upload all 12 replay_manifest.json files (4 quarters x 3 delays)
for q in q1 q2 q3 q4
    for d in 0 24 72
        .venv/bin/dotenv run -- .venv/bin/python scripts/shared_data.py push \
            data/raw/replay/beijing_2016_{$q}_delay{$d}h/replay_manifest.json \
            raw/beijing_replay/2016_v1/beijing_2016_{$q}_delay{$d}h/replay_manifest.json
    end
end
```

