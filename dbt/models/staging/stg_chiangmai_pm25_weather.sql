{% set mode = var('source_mode', 'beijing_minio') %}
{% set chiangmai_city = var('default_city', '') or 'ChiangMai' %}

{% if execute and mode != 'chiangmai_minio' %}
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
    CAST('{{ chiangmai_city }}' AS VARCHAR) AS city,
    CAST(TRIM(CAST(station_id AS VARCHAR)) AS VARCHAR) AS station_id,

    CAST(event_time AS TIMESTAMPTZ) AS event_time,
    CAST(pm25_ug_m3 AS DOUBLE) AS pm25_ug_m3,

    CAST(temperature_c AS DOUBLE) AS temperature_c,
    CAST(relative_humidity_pct AS DOUBLE) AS relative_humidity_pct,
    CAST(wind_speed_m_s AS DOUBLE) AS wind_speed_m_s,
    CAST(wind_direction_deg AS DOUBLE) AS wind_direction_deg,
    CAST(precipitation_mm AS DOUBLE) AS precipitation_mm

FROM read_parquet(
    '{{ var("chiangmai_source_path", "s3://raw/chiangmai/chiangmai_30d.parquet") }}',
    hive_partitioning = false
)

WHERE event_time IS NOT NULL
  AND NULLIF(TRIM(CAST(station_id AS VARCHAR)), '') IS NOT NULL
{% endif %}
