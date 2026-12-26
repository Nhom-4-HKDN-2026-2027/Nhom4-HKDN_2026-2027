{% set selected_keys = resolve_selected_city_keys() %}
{% set mode = var('source_mode', 'beijing_minio') | string | trim %}

{% if selected_keys | length > 0 %}
SELECT
    city,
    station_id,
    event_time,
    pm25_ug_m3,
    temperature_c,
    relative_humidity_pct,
    wind_speed_m_s,
    wind_direction_deg,
    precipitation_mm
FROM {{ ref('stg_city_pm25_weather') }}

{% elif mode == 'replay_parquet' %}
SELECT
    city,
    station_id,
    event_time,
    pm25_ug_m3,
    temperature_c,
    relative_humidity_pct,
    wind_speed_m_s,
    wind_direction_deg,
    precipitation_mm
FROM {{ ref('stg_replay_hourly_batches') }}

{% elif mode == 'vietnam_sample' %}
SELECT
    p.city,
    p.station_id,
    p.event_time,
    p.pm25_ug_m3,
    w.temperature_c,
    w.relative_humidity_pct,
    w.wind_speed_m_s,
    w.wind_direction_deg,
    w.precipitation_mm
FROM {{ ref('stg_openaq_pm25') }} AS p
LEFT JOIN {{ ref('stg_openmeteo_weather') }} AS w
    ON p.city = w.city
    AND p.station_id = w.station_id
    AND p.event_time = w.event_time

{% else %}
SELECT
    city,
    station_id,
    event_time,
    pm25_ug_m3,

    temperature_c,
    relative_humidity_pct,
    wind_speed_m_s,
    wind_direction_deg,
    precipitation_mm

FROM {{ ref('stg_city_pm25_weather') }}

{% if var('include_vietnam', false) %}
UNION ALL

SELECT
    p.city,
    p.station_id,
    p.event_time,
    p.pm25_ug_m3,

    w.temperature_c,
    w.relative_humidity_pct,
    w.wind_speed_m_s,
    w.wind_direction_deg,
    w.precipitation_mm

FROM {{ ref('stg_openaq_pm25') }} AS p
LEFT JOIN {{ ref('stg_openmeteo_weather') }} AS w
    ON p.city = w.city
    AND p.station_id = w.station_id
    AND p.event_time = w.event_time
{% endif %}
{% endif %}
