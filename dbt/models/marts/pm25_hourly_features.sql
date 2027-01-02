-- depends_on: {{ ref('cn_holidays') }}
-- depends_on: {{ ref('vn_holidays') }}
-- depends_on: {{ ref('th_holidays') }}

{{
    config(
        materialized='table',
        post_hook=([
            "COPY (
                SELECT
                    *,
                    CAST(EXTRACT(YEAR FROM event_time AT TIME ZONE 'UTC') AS INTEGER) AS year
                FROM {{ this }}
                ORDER BY station_id, event_time
            ) TO '{{ var(\"features_output_path\", \"s3://features/pm25_hourly_features\") }}'
            (FORMAT PARQUET, COMPRESSION SNAPPY, PARTITION_BY (year, station_id), WRITE_PARTITION_COLUMNS 1, OVERWRITE_OR_IGNORE 1)"
        ] if var('export_features', true) else [])
    )
}}

{% set tz_override = (var('local_timezone', '') | string | trim) %}
{% set city_timezones = resolve_city_timezone_map() %}

{% set cal_override = (var('holiday_calendar', '') | string | trim) %}
{% set city_calendars = resolve_city_holiday_map() %}
{% set calendar_seeds = {
    'cn': ref('cn_holidays'),
    'vn': ref('vn_holidays'),
    'th': ref('th_holidays')
} %}

{% set include_cal_events = var('include_calendar_events', false) %}
{% set cal_events_path = (var('calendar_events_path', 'seeds/calendar_events.csv') | string | trim) %}
{% set cal_events_rel = none %}
{% if execute and include_cal_events and cal_events_path == '' %}
    {% set cal_events_rel = load_relation(adapter.Relation.create(database=target.database, schema=target.schema, identifier='calendar_events')) %}
    {% if cal_events_rel is none %}
        {{ exceptions.raise_compiler_error(
            "include_calendar_events=true requires either vars.calendar_events_path (CSV or Parquet path) "
            ~ "or a seeded 'calendar_events' table in DuckDB (run `dbt seed --select calendar_events`)."
        ) }}
    {% endif %}
{% endif %}

{% if execute and tz_override == '' %}
    {% set active_sources = resolve_active_city_sources() %}
    {% set static_cities = [] %}
    {% for src in active_sources %}
        {% if src.city_column == '' %}
            {% do static_cities.append(src.city) %}
        {% endif %}
    {% endfor %}
    {% if static_cities | length > 0 %}
        {% do validate_city_timezones(static_cities) %}
    {% endif %}

    {% set upstream_rel = load_relation(ref('int_pm25_weather_hourly')) %}
    {% if upstream_rel is not none %}
        {% set distinct_cities_sql %}
            SELECT DISTINCT city
            FROM {{ upstream_rel }}
            ORDER BY city
        {% endset %}
        {% set city_results = run_query(distinct_cities_sql) %}
        {% if city_results and city_results.rows | length > 0 %}
            {% set observed_cities = city_results.columns[0].values() | list %}
            {% do validate_city_timezones(observed_cities) %}
        {% endif %}
    {% endif %}
{% endif %}

WITH base AS (

    SELECT *
    FROM {{ ref('int_pm25_weather_hourly') }}

),

rolling_features AS (

    SELECT
        *,

        AVG(pm25_ug_m3) OVER (
            PARTITION BY city, station_id
            ORDER BY event_time
            RANGE BETWEEN INTERVAL 3 HOURS PRECEDING
            AND INTERVAL 1 HOUR PRECEDING
        ) AS pm25_rolling_mean_3h,

        AVG(pm25_ug_m3) OVER (
            PARTITION BY city, station_id
            ORDER BY event_time
            RANGE BETWEEN INTERVAL 24 HOURS PRECEDING
            AND INTERVAL 1 HOUR PRECEDING
        ) AS pm25_rolling_mean_24h

    FROM base

),

lag_features AS (

    SELECT
        b.*,

        p1.pm25_ug_m3 AS pm25_lag_1h,
        p3.pm25_ug_m3 AS pm25_lag_3h,
        p24.pm25_ug_m3 AS pm25_lag_24h

    FROM rolling_features AS b

    LEFT JOIN base AS p1
        ON b.city = p1.city
        AND b.station_id = p1.station_id
        AND p1.event_time = b.event_time - INTERVAL 1 HOUR

    LEFT JOIN base AS p3
        ON b.city = p3.city
        AND b.station_id = p3.station_id
        AND p3.event_time = b.event_time - INTERVAL 3 HOURS

    LEFT JOIN base AS p24
        ON b.city = p24.city
        AND b.station_id = p24.station_id
        AND p24.event_time = b.event_time - INTERVAL 24 HOURS

),

time_features AS (

    SELECT
        *,
        {% if tz_override != '' %}
        event_time AT TIME ZONE '{{ tz_override | replace("'", "''") }}' AS local_event_time
        {% elif city_timezones | length > 0 %}
        CASE
            {% for city_name, tz_name in city_timezones.items() %}
            WHEN city = '{{ city_name | replace("'", "''") }}'
                THEN event_time AT TIME ZONE '{{ tz_name | replace("'", "''") }}'
            {% endfor %}
            ELSE CAST(NULL AS TIMESTAMP)
        END AS local_event_time
        {% else %}
        CAST(NULL AS TIMESTAMP) AS local_event_time
        {% endif %}

    FROM lag_features

)
{% if include_cal_events %},

calendar_events_raw AS (

    SELECT
        TRY_CAST(date AS DATE) AS calendar_date,
        CAST(TRIM(CAST(city AS VARCHAR)) AS VARCHAR) AS city,
        LOWER(TRIM(CAST(type AS VARCHAR))) AS event_type,
        NULLIF(TRIM(CAST(name AS VARCHAR)), '') AS event_name
    {% if cal_events_path != '' %}
        {% if '.parquet' in (cal_events_path | lower) %}
    FROM read_parquet(
        '{{ cal_events_path | replace("'", "''") }}',
        hive_partitioning = false
    )
        {% else %}
    FROM read_csv_auto(
        '{{ cal_events_path | replace("'", "''") }}',
        header = true,
        all_varchar = true
    )
        {% endif %}
    {% else %}
    FROM {{ cal_events_rel }}
    {% endif %}
    WHERE TRY_CAST(date AS DATE) IS NOT NULL
      AND NULLIF(TRIM(CAST(city AS VARCHAR)), '') IS NOT NULL

),

calendar_events_agg AS (

    SELECT
        calendar_date,
        city,
        BOOL_OR(event_type = 'holiday') AS calendar_is_holiday,
        BOOL_OR(event_type IN ('event', 'weather_alert')) AS calendar_is_event,
        ARG_MAX(
            event_type,
            CASE event_type
                WHEN 'holiday' THEN 3
                WHEN 'weather_alert' THEN 2
                WHEN 'event' THEN 1
                ELSE 0
            END
        ) AS calendar_event_type,
        ARG_MAX(
            event_name,
            CASE event_type
                WHEN 'holiday' THEN 3
                WHEN 'weather_alert' THEN 2
                WHEN 'event' THEN 1
                ELSE 0
            END
        ) AS calendar_event_name
    FROM calendar_events_raw
    GROUP BY calendar_date, city

)
{% endif %}

SELECT
    f.city,
    f.station_id,
    f.event_time,

    f.pm25_ug_m3,

    f.pm25_lag_1h,
    f.pm25_lag_3h,
    f.pm25_lag_24h,

    f.pm25_rolling_mean_3h,
    f.pm25_rolling_mean_24h,

    f.temperature_c,
    f.relative_humidity_pct,
    f.wind_speed_m_s,
    f.wind_direction_deg,
    f.precipitation_mm,

    CAST(EXTRACT(HOUR FROM f.local_event_time) AS INTEGER)
        AS hour,

    CAST(EXTRACT(ISODOW FROM f.local_event_time) - 1 AS INTEGER)
        AS weekday,

    CAST(EXTRACT(MONTH FROM f.local_event_time) AS INTEGER)
        AS month,

    EXTRACT(ISODOW FROM f.local_event_time) IN (6, 7)
        AS is_weekend,

    {% if cal_override != '' %}
        {% if cal_override in calendar_seeds %}
        EXISTS (
            SELECT 1
            FROM {{ calendar_seeds[cal_override] }} AS h
            WHERE h.holiday_date = CAST(f.local_event_time AS DATE)
              AND h.is_day_off = TRUE
        )
        {% else %}
        FALSE
        {% endif %}
    {% else %}
    CASE
        {% for city_name, cal_key in city_calendars.items() %}
            {% if cal_key in calendar_seeds %}
        WHEN f.city = '{{ city_name | replace("'", "''") }}' THEN
            EXISTS (
                SELECT 1
                FROM {{ calendar_seeds[cal_key] }} AS h
                WHERE h.holiday_date = CAST(f.local_event_time AS DATE)
                  AND h.is_day_off = TRUE
            )
            {% endif %}
        {% endfor %}
        ELSE FALSE
    END
    {% endif %} AS is_holiday
    {% if include_cal_events %},

    COALESCE(ce.calendar_is_holiday, FALSE)
        AS calendar_is_holiday,

    COALESCE(ce.calendar_is_event, FALSE)
        AS calendar_is_event,

    ce.calendar_event_type
        AS calendar_event_type,

    ce.calendar_event_name
        AS calendar_event_name
    {% endif %}

FROM time_features AS f
{% if include_cal_events %}
LEFT JOIN calendar_events_agg AS ce
    ON CAST(f.local_event_time AS DATE) = ce.calendar_date
    AND f.city = ce.city
{% endif %}
