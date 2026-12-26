{#
    Shared multi-city staging model for all contract-shaped city observation sources.
    Adding a new city requires only a config entry in dbt/dbt_project.yml (vars.city_sources
    and vars.city_timezones) — no new SQL file is needed.
#}

{% set active_sources = resolve_active_city_sources() %}

{% if execute and active_sources | length > 0 %}
    {% set configured_cities = [] %}
    {% for src in active_sources %}
        {% if src.city_column == '' %}
            {% do configured_cities.append(src.city) %}
        {% endif %}
    {% endfor %}
    {% if configured_cities | length > 0 %}
        {% do validate_city_timezones(configured_cities) %}
    {% endif %}
{% endif %}

{% if active_sources | length == 0 %}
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
{% for src in active_sources %}
{% if not loop.first %}
UNION ALL
{% endif %}
{% if src.format == 'csv' %}
SELECT
    {% if src.city_column != '' %}
    CAST(TRIM(CAST({{ src.city_column }} AS VARCHAR)) AS VARCHAR) AS city,
    {% else %}
    CAST('{{ src.city | replace("'", "''") }}' AS VARCHAR) AS city,
    {% endif %}
    CAST(TRIM(station_id) AS VARCHAR) AS station_id,

    TRY_CAST(event_time AS TIMESTAMPTZ) AS event_time,
    TRY_CAST(pm25_ug_m3 AS DOUBLE) AS pm25_ug_m3,

    TRY_CAST(temperature_c AS DOUBLE) AS temperature_c,
    TRY_CAST(relative_humidity_pct AS DOUBLE) AS relative_humidity_pct,
    TRY_CAST(wind_speed_m_s AS DOUBLE) AS wind_speed_m_s,
    TRY_CAST(wind_direction_deg AS DOUBLE) AS wind_direction_deg,
    TRY_CAST(precipitation_mm AS DOUBLE) AS precipitation_mm

FROM read_csv_auto(
    '{{ src.path | replace("'", "''") }}',
    header = true,
    all_varchar = true
)

WHERE TRY_CAST(event_time AS TIMESTAMPTZ) IS NOT NULL
  AND NULLIF(TRIM(station_id), '') IS NOT NULL
{% else %}
SELECT
    {% if src.city_column != '' %}
    CAST(TRIM(CAST({{ src.city_column }} AS VARCHAR)) AS VARCHAR) AS city,
    {% else %}
    CAST('{{ src.city | replace("'", "''") }}' AS VARCHAR) AS city,
    {% endif %}
    CAST(TRIM(CAST(station_id AS VARCHAR)) AS VARCHAR) AS station_id,

    CAST(event_time AS TIMESTAMPTZ) AS event_time,
    CAST(pm25_ug_m3 AS DOUBLE) AS pm25_ug_m3,

    CAST(temperature_c AS DOUBLE) AS temperature_c,
    CAST(relative_humidity_pct AS DOUBLE) AS relative_humidity_pct,
    CAST(wind_speed_m_s AS DOUBLE) AS wind_speed_m_s,
    CAST(wind_direction_deg AS DOUBLE) AS wind_direction_deg,
    CAST(precipitation_mm AS DOUBLE) AS precipitation_mm

FROM read_parquet(
    '{{ src.path | replace("'", "''") }}',
    hive_partitioning = false
)

WHERE event_time IS NOT NULL
  AND NULLIF(TRIM(CAST(station_id AS VARCHAR)), '') IS NOT NULL
{% endif %}
{% endfor %}
{% endif %}
