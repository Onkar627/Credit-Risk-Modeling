CREATE OR REPLACE TABLE modeling_loans AS
SELECT
    id,
    CAST(TRY_STRPTIME(issue_d, '%b-%Y') AS DATE)
        AS issue_date,

    TRY_CAST(loan_amnt AS DOUBLE) AS loan_amnt,
    TRY_CAST(annual_inc AS DOUBLE) AS annual_inc,
    TRY_CAST(dti AS DOUBLE) AS dti,
    TRY_CAST(fico_range_low AS INTEGER) AS fico_range_low,

    emp_length,
    home_ownership,
    purpose,

    TRY_CAST(delinq_2yrs AS INTEGER) AS delinq_2yrs,
    TRY_CAST(inq_last_6mths AS INTEGER) AS inq_last_6mths,
    TRY_CAST(open_acc AS INTEGER) AS open_acc,
    TRY_CAST(total_acc AS INTEGER) AS total_acc,
    TRY_CAST(revol_bal AS DOUBLE) AS revol_bal,

    TRY_CAST(REPLACE(revol_util, '%', '') AS DOUBLE)
        AS revol_util,

    TRY_CAST(pub_rec AS INTEGER) AS pub_rec,

    CASE
        WHEN loan_status = 'Fully Paid' THEN 0
        WHEN loan_status = 'Charged Off' THEN 1
    END AS default_flag

FROM raw_loans

WHERE TRIM(term) = '36 months'
    AND YEAR(TRY_STRPTIME(issue_d, '%b-%Y'))
        BETWEEN 2011 AND 2014
    AND loan_status IN ('Fully Paid', 'Charged Off');

