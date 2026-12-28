# dbt Feature Engineering (`dbt/`)

This dbt + DuckDB project produces the hourly PM2.5 feature mart (`pm25_hourly_features`)
from MinIO Parquet or local Parquet/CSV/replay inputs and optionally exports partitioned Snappy
Parquet back to MinIO (`s3://features/pm25_hourly_features/`).

## Shared Multi-City Staging (Config Only — No New SQL File)

All contract-shaped city observation sources use **one shared staging model**:
`models/staging/stg_city_pm25_weather.sql`.

To onboard a new city (proven with `ChiangMai`), add an entry under `vars.city_sources` and its
IANA timezone under `vars.city_timezones` (and optional `vars.city_holiday_calendars`) in
`dbt/dbt_project.yml` — **no new SQL file is required**:

```yaml
vars:
  city_sources:
    ChiangMai:
      format: 'parquet'
      path: 's3://raw/chiangmai/chiangmai_30d.parquet'
  city_timezones:
    ChiangMai: 'Asia/Bangkok'
  city_holiday_calendars:
    ChiangMai: 'th'
```

## Timezone & Holiday Configuration Rules

Timezones and holiday calendars are **configuration-driven** via `vars` in `dbt/dbt_project.yml`
(never hardcoded by city name in SQL):

| Config Variable | Default | Purpose |
|---|---|---|
| `cities` / `city` | `[]` / `''` | One or more keys from `vars.city_sources` to build via `stg_city_pm25_weather.sql` (e.g., `cities: ['ChiangMai']` or `cities: ['Beijing', 'ChiangMai']`). Overrides `source_mode`. |
| `city_sources` | `Beijing`, `ChiangMai`, `BeijingSample` | Registry mapping each city key to its `format` (`parquet`/`csv`), `path`, optional `city` label / `city_column`, and optional inline `timezone` / `holiday_calendar`. |
| `local_timezone` | `''` | Explicit IANA timezone override for single-city runs (e.g., `'Asia/Bangkok'`). Takes precedence over `city_timezones`. |
| `city_timezones` | `Beijing: Asia/Shanghai`, `Hanoi/HCMC: Asia/Ho_Chi_Minh`, `ChiangMai: Asia/Bangkok` | Required per-city IANA timezone map when `local_timezone` is empty. **If any city has no timezone configured, `dbt build` stops immediately with a clear error message** (no silent fallback to UTC). |
| `holiday_calendar` | `''` | Explicit holiday calendar override (`'cn'`, `'vn'`, `'th'`, or `'none'`). Takes precedence over `city_holiday_calendars`. |
| `city_holiday_calendars` | `Beijing: cn`, `Hanoi/HCMC: vn`, `ChiangMai: th` | Maps configured cities to their holiday seed (`cn_holidays`, `vn_holidays`, `th_holidays`). |
| `export_features` | `true` | Controls the Parquet `COPY` `post_hook`. Set `false` in tests/dry-runs to skip exporting to MinIO. |
| `include_calendar_events` | `false` | **Off by default.** Set `true` to left-join the unified 7-column calendar table (`calendar_events`) on `(local_date, city)` and append `calendar_is_holiday`, `calendar_is_event`, `calendar_event_type`, and `calendar_event_name`. |
| `calendar_events_path` | `'seeds/calendar_events.csv'` | Path (CSV or Parquet, local or S3) to the unified 7-column calendar table used when `include_calendar_events: true`. Leave `''` to read the seeded `calendar_events` table from DuckDB. |

### Holiday Rule (`is_holiday`)
1. `is_holiday = TRUE` **only** when the local calendar date (`CAST(local_event_time AS DATE)`)
   matches a record in the configured holiday seed with **`is_day_off = TRUE`**.
2. Adjusted makeup workdays (`cn_holidays`, `is_day_off = FALSE`) and non-day-off traditional or
   commemorative festivals (`vn_holidays`, `th_holidays`, `is_day_off = FALSE`) evaluate to `is_holiday = FALSE`.
3. **Fallback rule:** Any city without a configured holiday table (or when `holiday_calendar: 'none'`)
   cleanly defaults to **`is_holiday = FALSE`**.

### Holiday Seed Provenance
- `seeds/cn_holidays.csv` (2013–2017): General Office of the State Council of China annual holiday notices.
- `seeds/vn_holidays.csv` (2024–2026): Vietnam Labor Code & annual MOLISA holiday schedules.
- `seeds/th_holidays.csv` (2024–2026): Bank of Thailand (BOT) official annual financial institution holiday notices (`bot.or.th`) & Cabinet of Thailand special holidays, plus Loy Krathong / Yi Peng (`is_day_off = FALSE`).

## Quick Run Examples

```powershell
cd dbt

# 1. Default: Full Beijing Multi-Site from MinIO -> s3://features/pm25_hourly_features
dbt build --full-refresh --profiles-dir .

# 2. Chiang Mai via shared staging (config-only, from MinIO)
dbt build --full-refresh --profiles-dir . --vars '{cities: [ChiangMai], features_output_path: s3://features/chiangmai_pm25_hourly_features}'

# 3. Chiang Mai from local R2-pulled Parquet (dry-run without MinIO export)
dbt build --full-refresh --profiles-dir . --vars '{cities: [ChiangMai], chiangmai_source_path: ../data/raw/chiangmai/chiangmai_30d.parquet, export_features: false}'

# 4. Multi-city build in one run (Beijing + Chiang Mai through the same staging model)
dbt build --full-refresh --profiles-dir . --vars '{cities: [Beijing, ChiangMai], export_features: false}'

# 5. Optional unified calendar join (holiday & event columns, off by default)
dbt build --full-refresh --profiles-dir . --vars '{cities: [Beijing], include_calendar_events: true, calendar_events_path: seeds/calendar_events.csv, export_features: false}'

# 6. Generate dbt docs catalog
dbt docs generate --profiles-dir .
```
