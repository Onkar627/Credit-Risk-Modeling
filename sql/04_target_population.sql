SELECT
    *,
    CASE
        WHEN loan_status = 'Fully Paid' THEN 0
        WHEN loan_status = 'Charged Off' THEN 1
    END AS default_flag

FROM raw_loans

WHERE TRIM(term) = '36 months'
    AND YEAR(TRY_STRPTIME(issue_d, '%b-%Y'))
        BETWEEN 2011 AND 2014
    AND loan_status IN ('Fully Paid', 'Charged Off');