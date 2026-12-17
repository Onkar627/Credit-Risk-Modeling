SELECT
    loan_status,
    COUNT(*) AS total_loans
FROM raw_loans
GROUP BY loan_status
ORDER BY total_loans DESC;