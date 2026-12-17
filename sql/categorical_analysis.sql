WITH train_data AS (
    SELECT *
    FROM modeling_loans
    WHERE issue_date < DATE '2013-01-01'
)

SELECT
    'employment_length' AS feature,
    COALESCE(emp_length, 'Missing') AS category,
    COUNT(*) AS total_loans,
    SUM(default_flag) AS charged_off,
    ROUND(100.0 * AVG(default_flag), 2) AS default_rate_pct
FROM train_data
GROUP BY category

UNION ALL

SELECT
    'home_ownership' AS feature,
    COALESCE(home_ownership, 'Missing') AS category,
    COUNT(*) AS total_loans,
    SUM(default_flag) AS charged_off,
    ROUND(100.0 * AVG(default_flag), 2) AS default_rate_pct
FROM train_data
GROUP BY category

UNION ALL

SELECT
    'purpose' AS feature,
    COALESCE(purpose, 'Missing') AS category,
    COUNT(*) AS total_loans,
    SUM(default_flag) AS charged_off,
    ROUND(100.0 * AVG(default_flag), 2) AS default_rate_pct
FROM train_data
GROUP BY category

ORDER BY feature, total_loans DESC;