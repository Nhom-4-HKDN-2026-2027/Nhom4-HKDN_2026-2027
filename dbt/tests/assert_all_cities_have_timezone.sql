-- Ensure every city present in pm25_hourly_features has a configured IANA timezone
-- (via vars.local_timezone, vars.city_timezones, or vars.city_sources.<city>.timezone).

{% set tz_override = (var('local_timezone', '') | string | trim) %}
{% set city_timezones = resolve_city_timezone_map() %}

{% if tz_override != '' %}
SELECT
    city,
    COUNT(*) AS row_count
FROM {{ ref('pm25_hourly_features') }}
WHERE 1 = 0
GROUP BY city
{% else %}
SELECT
    city,
    COUNT(*) AS row_count
FROM {{ ref('pm25_hourly_features') }}
WHERE city IS NULL
   OR TRIM(city) = ''
   {% if city_timezones | length > 0 %}
   OR city NOT IN (
       {% for city_name in city_timezones.keys() %}
       '{{ city_name | replace("'", "''") }}'{% if not loop.last %}, {% endif %}
       {% endfor %}
   )
   {% endif %}
GROUP BY city
{% endif %}
