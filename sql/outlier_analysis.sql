WITH train_data AS (
    SELECT *
    FROM modeling_loans
    WHERE issue_date < DATE '2013-01-01'
)

SELECT
    'annual_inc' AS feature,
    ROUND(QUANTILE_CONT(annual_inc, 0.95), 2) AS p95,
    ROUND(QUANTILE_CONT(annual_inc, 0.99), 2) AS p99,
    ROUND(QUANTILE_CONT(annual_inc, 0.999), 2) AS p999,
    MAX(annual_inc) AS maximum
FROM train_data

UNION ALL

SELECT
    'revol_bal' AS feature,
    ROUND(QUANTILE_CONT(revol_bal, 0.95), 2) AS p95,
    ROUND(QUANTILE_CONT(revol_bal, 0.99), 2) AS p99,
    ROUND(QUANTILE_CONT(revol_bal, 0.999), 2) AS p999,
    MAX(revol_bal) AS maximum
FROM train_data;