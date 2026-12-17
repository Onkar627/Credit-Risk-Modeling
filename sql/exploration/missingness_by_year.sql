SELECT
    YEAR(TRY_STRPTIME(issue_d, '%b-%Y')) AS issue_year,

    COUNT(*) AS total_loans,

    ROUND(
        100.0 * (COUNT(*) - COUNT(tot_cur_bal)) / COUNT(*),
        2
    ) AS missing_balance_pct,

    ROUND(
        100.0 * (COUNT(*) - COUNT(mths_since_last_delinq)) / COUNT(*),
        2
    ) AS missing_delinq_pct,

    ROUND(
        100.0 * (COUNT(*) - COUNT(emp_length)) / COUNT(*),
        2
    ) AS missing_employment_pct

FROM raw_loans

WHERE
    TRIM(term) = '36 months'
    AND YEAR(TRY_STRPTIME(issue_d, '%b-%Y'))
        BETWEEN 2011 AND 2014
    AND loan_status IN ('Fully Paid', 'Charged Off')

GROUP BY issue_year
ORDER BY issue_year;