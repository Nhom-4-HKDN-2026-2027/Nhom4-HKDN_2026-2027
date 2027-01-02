{% docs pm25_hourly_features_doc %}
Hourly PM2.5 feature mart aligned with `docs/CONTRACTS.md` and the AI team's 13 model features
(`station_id`, `pm25_ug_m3`, `pm25_lag_1h`, `pm25_lag_3h`, `pm25_lag_24h`, `hour`, `weekday`,
`month`, `temperature_c`, `relative_humidity_pct`, `wind_speed_m_s`, `wind_direction_deg`,
`precipitation_mm`), plus rolling means (`pm25_rolling_mean_3h`, `pm25_rolling_mean_24h`),
`city`, `event_time` (UTC), `is_weekend`, and `is_holiday`.

### Shared Multi-City Staging (Config-Only Onboarding)
All contract-shaped city observation sources (Beijing, Chiang Mai, and any future city) flow
through one shared staging model (`models/staging/stg_city_pm25_weather.sql`) driven by
`vars.city_sources` in `dbt/dbt_project.yml`. Adding a new city requires only a config entry
(`format`, `path`, and IANA timezone) — **no new SQL file is needed**.

### Strict Configuration-Driven Timezone Rule
Local calendar features (`hour`, `weekday`, `month`, `is_weekend`, `is_holiday`) never hardcode
timezone logic by city name in SQL and **never silently fall back to UTC**:
1. If `--vars '{"local_timezone": "<IANA_TZ>"}'` is provided (non-empty), that timezone is used directly
   (e.g., `Asia/Bangkok` for Chiang Mai).
2. Otherwise, every city in the build is resolved from `vars.city_timezones` (or inline
   `vars.city_sources.<city>.timezone`) in `dbt/dbt_project.yml`
   (`Beijing: Asia/Shanghai`, `Hanoi/HCMC: Asia/Ho_Chi_Minh`, `ChiangMai: Asia/Bangkok`).
3. If any configured or observed city has no timezone in config, `dbt build` **stops immediately
   with a clear error message** naming the missing city and how to configure its IANA timezone.

### Holiday Rule (`is_holiday`)
- `is_holiday` is `TRUE` if and only if the observation's **local calendar date**
  (`CAST(local_event_time AS DATE)`) matches a row in the city's configured holiday seed table
  where **`is_day_off = TRUE`**.
- Configured holiday seeds:
  - `cn` → `cn_holidays` (China / Beijing, 2013–2017; excludes adjusted makeup workdays where `is_day_off = FALSE`).
  - `vn` → `vn_holidays` (Vietnam / Hanoi & HCMC, 2024–2026; excludes non-day-off commemorative dates where `is_day_off = FALSE`).
  - `th` → `th_holidays` (Thailand / Chiang Mai, 2024–2026; excludes non-day-off traditional festivals such as Loy Krathong / Yi Peng where `is_day_off = FALSE`).
- **Fallback for cities without a holiday table:** If a city is not mapped in `vars.city_holiday_calendars`
  (or `--vars '{"holiday_calendar": "none"}'` is passed), `is_holiday` defaults cleanly to **`FALSE`**.

### Optional Unified Calendar Join (`include_calendar_events`, off by default)
When `vars.include_calendar_events` is `false` (default), the output schema remains unchanged so
the baseline 13-feature contract is unaffected. When enabled (`include_calendar_events: true`),
`pm25_hourly_features` left-joins the unified 7-column calendar table (`date, city, type, name,
source, source_url, fetched_at_utc`, defaulting to `vars.calendar_events_path: 'seeds/calendar_events.csv'`,
supporting both CSV and Parquet) on `(CAST(local_event_time AS DATE), city)` and appends:
- `calendar_is_holiday` (`BOOLEAN`, non-null): `TRUE` when `type = 'holiday'`, else `FALSE`.
- `calendar_is_event` (`BOOLEAN`, non-null): `TRUE` when `type IN ('event', 'weather_alert')`, else `FALSE`.
- `calendar_event_type` (`VARCHAR`, nullable): `'holiday'`, `'event'`, `'weather_alert'`, or `NULL`.
- `calendar_event_name` (`VARCHAR`, nullable): short label from the calendar table, or `NULL`.
{% enddocs %}

{% docs is_holiday_column_doc %}
Boolean flag indicating whether the observation falls on an official public day off (`is_day_off = TRUE`)
in the station's configured local timezone. Uses `vars.holiday_calendar` override if provided,
otherwise routes via `vars.city_holiday_calendars` (`cn_holidays`, `vn_holidays`, `th_holidays`),
and defaults to `FALSE` for any city without a configured holiday seed table.
{% enddocs %}

{% docs th_holidays_doc %}
Thailand statutory public holidays (2024–2026) compiled from Bank of Thailand (BOT) official annual
financial institution holiday schedules (`bot.or.th`) and Cabinet of Thailand special holiday announcements
(`is_day_off = TRUE`), plus major non-day-off cultural festivals (Loy Krathong / Yi Peng, `is_day_off = FALSE`).
{% enddocs %}
