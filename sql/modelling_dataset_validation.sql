WITH model_data AS (

    SELECT
        id,
        TRY_CAST(loan_amnt AS DOUBLE) AS loan_amnt,
        TRY_CAST(annual_inc AS DOUBLE) AS annual_inc,
        TRY_CAST(dti AS DOUBLE) AS dti,
        TRY_CAST(fico_range_low AS INTEGER) AS fico,

        emp_length,

        TRY_CAST(
            REPLACE(revol_util, '%', '') AS DOUBLE
        ) AS revol_util,

        CASE
            WHEN loan_status = 'Fully Paid' THEN 0
            WHEN loan_status = 'Charged Off' THEN 1
        END AS default_flag

    FROM raw_loans

    WHERE TRIM(term) = '36 months'
        AND YEAR(TRY_STRPTIME(issue_d, '%b-%Y'))
            BETWEEN 2011 AND 2014
        AND loan_status IN ('Fully Paid', 'Charged Off')
)

SELECT
    COUNT(*) AS total_loans,
    COUNT(DISTINCT id) AS unique_loans,

    COUNT(*) - COUNT(id) AS missing_ids,

    SUM(default_flag) AS charged_off_loans,

    ROUND(100.0 * AVG(default_flag), 2)
        AS default_rate_pct,

    COUNT(*) - COUNT(loan_amnt) AS missing_loan_amnt,
    COUNT(*) - COUNT(annual_inc) AS missing_income,
    COUNT(*) - COUNT(dti) AS missing_dti,
    COUNT(*) - COUNT(fico) AS missing_fico,
    COUNT(*) - COUNT(emp_length) AS missing_employment,
    COUNT(*) - COUNT(revol_util) AS missing_revol_util

FROM model_data;