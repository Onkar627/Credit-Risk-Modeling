SUMMARIZE
SELECT
    loan_amnt,
    annual_inc,
    dti,
    fico_range_low,
    delinq_2yrs,
    inq_last_6mths,
    open_acc,
    total_acc,
    revol_bal,
    revol_util,
    pub_rec

FROM modeling_loans

WHERE issue_date < DATE '2013-01-01';