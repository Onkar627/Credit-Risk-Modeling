SELECT
    id,
    loan_amnt,
    issue_d,
    term,
    loan_status
FROM raw_loans
WHERE loan_status IS NULL
   OR TRIM(loan_status) = ''
   OR LOWER(TRIM(loan_status)) = 'nan'
   OR TRY_STRPTIME(issue_d, '%b-%Y') IS NULL
   OR term IS NULL;