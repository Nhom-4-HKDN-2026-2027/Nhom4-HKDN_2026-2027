-- Ensure composite key (date, city) has no duplicates in calendar_events.

SELECT
    date,
    city,
    COUNT(*) AS record_count
FROM {{ ref('calendar_events') }}
GROUP BY date, city
HAVING COUNT(*) > 1
