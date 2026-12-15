SELECT
    YEAR(TRY_STRPTIME(issue_d, '%b-%Y')) AS issue_year,
    TRIM(term) AS loan_term,

    COUNT(*) AS total_loans,

    COUNT(*) FILTER (
        WHERE loan_status = 'Fully Paid'
    ) AS fully_paid,

    COUNT(*) FILTER (
        WHERE loan_status = 'Charged Off'
    ) AS charged_off,

    COUNT(*) FILTER (
        WHERE loan_status = 'Current'
    ) AS current_loans

FROM raw_loans
GROUP BY issue_year, loan_term
ORDER BY issue_year, loan_term;