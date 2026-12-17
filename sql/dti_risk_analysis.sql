SELECT
    CASE
        WHEN dti < 10 THEN '00-10'
        WHEN dti < 20 THEN '10-20'
        WHEN dti < 30 THEN '20-30'
        WHEN dti >= 30 THEN '30+'
        ELSE 'Missing'
    END AS dti_band,

    COUNT(*) AS total_loans,
    SUM(default_flag) AS charged_off,

    ROUND(100.0 * AVG(default_flag), 2)
        AS default_rate_pct

FROM modeling_loans

WHERE issue_date < DATE '2013-01-01'

GROUP BY dti_band
ORDER BY dti_band;