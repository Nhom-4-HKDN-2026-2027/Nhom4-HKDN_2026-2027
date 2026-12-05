{% set mode = var('source_mode', 'beijing_minio') %}

{% if execute and mode in ('replay_parquet', 'vietnam_sample') %}
SELECT
    CAST(NULL AS VARCHAR) AS city,
    CAST(NULL AS VARCHAR) AS station_id,
    CAST(NULL AS TIMESTAMPTZ) AS event_time,
    CAST(NULL AS DOUBLE) AS pm25_ug_m3,
    CAST(NULL AS DOUBLE) AS temperature_c,
    CAST(NULL AS DOUBLE) AS relative_humidity_pct,
    CAST(NULL AS DOUBLE) AS wind_speed_m_s,
    CAST(NULL AS DOUBLE) AS wind_direction_deg,
    CAST(NULL AS DOUBLE) AS precipitation_mm
WHERE 1 = 0
{% elif mode == 'beijing_sample' %}
SELECT
    CAST('Beijing' AS VARCHAR) AS city,
    CAST(TRIM(station_id) AS VARCHAR) AS station_id,

    TRY_CAST(event_time AS TIMESTAMPTZ) AS event_time,
    TRY_CAST(pm25_ug_m3 AS DOUBLE) AS pm25_ug_m3,

    TRY_CAST(temperature_c AS DOUBLE) AS temperature_c,
    TRY_CAST(relative_humidity_pct AS DOUBLE) AS relative_humidity_pct,
    TRY_CAST(wind_speed_m_s AS DOUBLE) AS wind_speed_m_s,
    TRY_CAST(wind_direction_deg AS DOUBLE) AS wind_direction_deg,
    TRY_CAST(precipitation_mm AS DOUBLE) AS precipitation_mm

FROM read_csv_auto(
    '../data/sample/beijing_multisite_features.csv',
    header = true,
    all_varchar = true
)

WHERE TRY_CAST(event_time AS TIMESTAMPTZ) IS NOT NULL
  AND NULLIF(TRIM(station_id), '') IS NOT NULL
{% else %}
SELECT
    CAST('Beijing' AS VARCHAR) AS city,
    CAST(TRIM(station_id) AS VARCHAR) AS station_id,

    CAST(event_time AS TIMESTAMPTZ) AS event_time,
    CAST(pm25_ug_m3 AS DOUBLE) AS pm25_ug_m3,

    CAST(temperature_c AS DOUBLE) AS temperature_c,
    CAST(relative_humidity_pct AS DOUBLE) AS relative_humidity_pct,
    CAST(wind_speed_m_s AS DOUBLE) AS wind_speed_m_s,
    CAST(wind_direction_deg AS DOUBLE) AS wind_direction_deg,
    CAST(precipitation_mm AS DOUBLE) AS precipitation_mm

FROM read_parquet(
    '{{ var("beijing_source_path", "s3://raw/beijing_pm25/year=*/station_id=*/data.parquet") }}',
    hive_partitioning = false
)

WHERE event_time IS NOT NULL
  AND NULLIF(TRIM(station_id), '') IS NOT NULL
{% endif %}
