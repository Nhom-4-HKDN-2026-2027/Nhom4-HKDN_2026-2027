{% set replay_path = var('replay_batches_path', '../data/raw/replay/beijing_2016_q1_delay24h/hourly_batches.parquet') %}
{% set as_of_cutoff = var('as_of_utc', '') %}
{% set fallback_city = var('default_city', '') %}

{% if execute and var('source_mode', 'beijing_minio') != 'replay_parquet' %}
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
{% else %}
SELECT
    CASE
        WHEN CAST(station_id AS VARCHAR) LIKE 'beijing_%' THEN 'Beijing'
        WHEN TRIM(CAST(station_id AS VARCHAR)) = '3276359' THEN 'HCMC'
        WHEN '{{ fallback_city }}' != '' THEN '{{ fallback_city }}'
        ELSE 'Hanoi'
    END AS city,
    CAST(TRIM(CAST(station_id AS VARCHAR)) AS VARCHAR) AS station_id,

    TRY_CAST(event_time AS TIMESTAMPTZ) AS event_time,
    TRY_CAST(pm25_ug_m3 AS DOUBLE) AS pm25_ug_m3,

    TRY_CAST(temperature_c AS DOUBLE) AS temperature_c,
    TRY_CAST(relative_humidity_pct AS DOUBLE) AS relative_humidity_pct,
    TRY_CAST(wind_speed_m_s AS DOUBLE) AS wind_speed_m_s,
    TRY_CAST(wind_direction_deg AS DOUBLE) AS wind_direction_deg,
    TRY_CAST(precipitation_mm AS DOUBLE) AS precipitation_mm

FROM read_parquet('{{ replay_path }}', hive_partitioning = false)

WHERE TRY_CAST(event_time AS TIMESTAMPTZ) IS NOT NULL
  AND NULLIF(TRIM(CAST(station_id AS VARCHAR)), '') IS NOT NULL
{% if as_of_cutoff != '' %}
  AND TRY_CAST(event_time AS TIMESTAMPTZ) <= TRY_CAST('{{ as_of_cutoff }}' AS TIMESTAMPTZ)
{% endif %}
{% endif %}
