SELECT
    m.*,
    r.sub_grade,

    TRY_CAST(
        REPLACE(r.int_rate, '%', '') AS DOUBLE
    ) AS int_rate

FROM modeling_loans AS m

LEFT JOIN raw_loans AS r
    ON m.id = r.id
    AND TRIM(r.term) = '36 months'
    AND YEAR(TRY_STRPTIME(r.issue_d, '%b-%Y'))
        BETWEEN 2011 AND 2014
    AND r.loan_status IN ('Fully Paid', 'Charged Off')

WHERE m.issue_date < DATE '2014-01-01'

