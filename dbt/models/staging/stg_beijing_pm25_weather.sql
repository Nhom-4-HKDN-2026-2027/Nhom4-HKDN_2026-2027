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
