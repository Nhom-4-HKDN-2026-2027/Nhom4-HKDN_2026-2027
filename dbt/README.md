# dbt Feature Engineering (`dbt/`)

This dbt + DuckDB project produces the hourly PM2.5 feature mart (`pm25_hourly_features`)
from MinIO Parquet or local CSV/replay inputs and optionally exports partitioned Snappy Parquet
back to MinIO (`s3://features/pm25_hourly_features/`).

## Timezone & Holiday Configuration Rules

Timezones and holiday calendars are **configuration-driven** via `vars` in `dbt/dbt_project.yml`
(never hardcoded by city name in SQL):

| Config Variable | Default | Purpose |
|---|---|---|
| `local_timezone` | `''` | Explicit IANA timezone override for single-city runs (e.g., `'Asia/Bangkok'`). Takes precedence over `city_timezones`. |
| `city_timezones` | `Beijing: Asia/Shanghai`, `Hanoi/HCMC: Asia/Ho_Chi_Minh`, `ChiangMai: Asia/Bangkok` | Per-city timezone map used in multi-city runs when `local_timezone` is empty. |
| `default_timezone` | `'UTC'` | Fallback timezone for unconfigured cities. |
| `holiday_calendar` | `''` | Explicit holiday calendar override (`'cn'`, `'vn'`, `'th'`, or `'none'`). Takes precedence over `city_holiday_calendars`. |
| `city_holiday_calendars` | `Beijing: cn`, `Hanoi/HCMC: vn`, `ChiangMai: th` | Maps configured cities to their holiday seed (`cn_holidays`, `vn_holidays`, `th_holidays`). |
| `export_features` | `true` | Controls the Parquet `COPY` `post_hook`. Set `false` in tests/dry-runs to skip exporting to MinIO. |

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

# 2. Third city: Chiang Mai 30-day data from MinIO (explicit timezone & holiday config)
$v = '{"source_mode":"chiangmai_minio","local_timezone":"Asia/Bangkok","holiday_calendar":"th","features_output_path":"s3://features/chiangmai_pm25_hourly_features"}'
dbt build --full-refresh --profiles-dir . --vars $v

# 3. Generate dbt docs catalog
dbt docs generate --profiles-dir .
```
