SELECT
    loan_status,
    COUNT(*) AS total_loans,
    ROUND(
        100.0 * COUNT(*) / SUM(COUNT(*)) OVER (),
        2
    ) AS percentage

FROM raw_loans

WHERE TRIM(term) = '36 months'
    AND YEAR(TRY_STRPTIME(issue_d, '%b-%Y'))
        BETWEEN 2011 AND 2014

GROUP BY loan_status
ORDER BY total_loans DESC;