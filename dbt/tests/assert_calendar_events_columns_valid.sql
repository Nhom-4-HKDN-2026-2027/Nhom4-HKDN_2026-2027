-- When include_calendar_events is enabled, verify calendar_is_holiday and calendar_is_event
-- are never NULL and calendar_event_type only contains allowed contract values.

{% if var('include_calendar_events', false) %}
SELECT
    city,
    station_id,
    event_time,
    calendar_is_holiday,
    calendar_is_event,
    calendar_event_type
FROM {{ ref('pm25_hourly_features') }}
WHERE calendar_is_holiday IS NULL
   OR calendar_is_event IS NULL
   OR (
       calendar_event_type IS NOT NULL
       AND calendar_event_type NOT IN ('holiday', 'event', 'weather_alert')
   )
{% else %}
SELECT
    city,
    station_id,
    event_time
FROM {{ ref('pm25_hourly_features') }}
WHERE 1 = 0
{% endif %}
