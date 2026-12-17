SELECT
    CASE
        WHEN fico_range_low < 680 THEN '660-679'
        WHEN fico_range_low < 700 THEN '680-699'
        WHEN fico_range_low < 720 THEN '700-719'
        WHEN fico_range_low < 740 THEN '720-739'
        WHEN fico_range_low >= 740 THEN '740+'
        ELSE 'Missing'
    END AS fico_band,

    COUNT(*) AS total_loans,

    SUM(default_flag) AS charged_off,

    ROUND(100.0 * AVG(default_flag), 2)
        AS default_rate_pct

FROM modeling_loans

WHERE issue_date < DATE '2013-01-01'

GROUP BY fico_band
ORDER BY fico_band;