-- Modeling population: 36-month LendingClub loans issued 2011-2014 that reached a
-- final outcome (fully paid or charged off).
--
-- modeling_loans keeps only what was known when the loan was approved and priced.
-- Repayment and recovery fields go to loan_outcomes, which is used to measure losses
-- and returns but never as a model input.

CREATE OR REPLACE TABLE modeling_loans AS
SELECT
    id,
    CAST(TRY_STRPTIME(issue_d, '%b-%Y') AS DATE)       AS issue_date,

    -- Application and credit-bureau fields
    TRY_CAST(loan_amnt AS DOUBLE)                       AS loan_amnt,
    TRY_CAST(annual_inc AS DOUBLE)                      AS annual_inc,
    TRY_CAST(dti AS DOUBLE)                             AS dti,
    TRY_CAST(fico_range_low AS INTEGER)                 AS fico_range_low,
    emp_length,
    home_ownership,
    purpose,
    TRY_CAST(delinq_2yrs AS INTEGER)                    AS delinq_2yrs,
    TRY_CAST(inq_last_6mths AS INTEGER)                 AS inq_last_6mths,
    TRY_CAST(open_acc AS INTEGER)                       AS open_acc,
    TRY_CAST(total_acc AS INTEGER)                      AS total_acc,
    TRY_CAST(revol_bal AS DOUBLE)                       AS revol_bal,
    TRY_CAST(REPLACE(revol_util, '%', '') AS DOUBLE)    AS revol_util,
    TRY_CAST(pub_rec AS INTEGER)                        AS pub_rec,

    -- Pricing set by LendingClub: used by the enhanced model and the benchmark only
    sub_grade,
    TRY_CAST(REPLACE(int_rate, '%', '') AS DOUBLE)      AS int_rate,

    -- Target
    CASE loan_status
        WHEN 'Charged Off' THEN 1
        WHEN 'Fully Paid' THEN 0
    END                                                 AS default_flag

FROM raw_loans
WHERE TRIM(term) = '36 months'
  AND YEAR(TRY_STRPTIME(issue_d, '%b-%Y')) BETWEEN 2011 AND 2014
  AND loan_status IN ('Fully Paid', 'Charged Off');


CREATE OR REPLACE TABLE loan_outcomes AS
SELECT
    id,
    TRY_CAST(funded_amnt AS DOUBLE)                     AS funded_amnt,
    TRY_CAST(total_pymnt AS DOUBLE)                     AS total_pymnt,
    TRY_CAST(total_rec_prncp AS DOUBLE)                 AS total_rec_prncp,
    TRY_CAST(total_rec_int AS DOUBLE)                   AS total_rec_int,
    TRY_CAST(recoveries AS DOUBLE)                      AS recoveries,
    TRY_CAST(collection_recovery_fee AS DOUBLE)         AS collection_recovery_fee
FROM raw_loans
WHERE id IN (SELECT id FROM modeling_loans);
