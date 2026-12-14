WITH durations AS (
    SELECT zone, shift, prep, travel, prep + travel AS elapsed, promised
    FROM orders
)
SELECT zone, shift, COUNT(*) AS orders,
       ROUND(AVG(elapsed > promised), 4) AS late_rate,
       ROUND(AVG(prep), 2) AS prep_min,
       ROUND(AVG(travel), 2) AS travel_min
FROM durations
GROUP BY zone, shift
ORDER BY late_rate DESC, zone, shift;
