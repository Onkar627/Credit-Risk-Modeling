-- Data quality rules for the modeling tables. Each row is one rule and counts the
-- records that break it. The pipeline stops if any rule reports failures.

SELECT 'unique_ids' AS rule,
       'Loan IDs are present and unique' AS description,
       COUNT(*) - COUNT(DISTINCT id) + COUNT(*) FILTER (WHERE id IS NULL) AS failures
FROM modeling_loans

UNION ALL
SELECT 'binary_target', 'Target is 1 (charged off) or 0 (fully paid)',
       COUNT(*) FILTER (WHERE default_flag IS NULL OR default_flag NOT IN (0, 1))
FROM modeling_loans

UNION ALL
SELECT 'issue_window', 'Issue dates fall within 2011-2014',
       COUNT(*) FILTER (WHERE issue_date IS NULL OR YEAR(issue_date) NOT BETWEEN 2011 AND 2014)
FROM modeling_loans

UNION ALL
SELECT 'loan_amount_range', 'Loan amount is between $1,000 and $35,000',
       COUNT(*) FILTER (WHERE loan_amnt IS NULL OR loan_amnt NOT BETWEEN 1000 AND 35000)
FROM modeling_loans

UNION ALL
SELECT 'fico_range', 'FICO lower bound is between 300 and 850',
       COUNT(*) FILTER (WHERE fico_range_low IS NULL OR fico_range_low NOT BETWEEN 300 AND 850)
FROM modeling_loans

UNION ALL
SELECT 'income_not_negative', 'Annual income is not negative',
       COUNT(*) FILTER (WHERE annual_inc < 0)
FROM modeling_loans

UNION ALL
SELECT 'ratios_not_negative', 'Debt-to-income and revolving utilization are not negative',
       COUNT(*) FILTER (WHERE dti < 0 OR revol_util < 0)
FROM modeling_loans

UNION ALL
SELECT 'pricing_present', 'Sub-grade and interest rate are present',
       COUNT(*) FILTER (WHERE sub_grade IS NULL OR int_rate IS NULL)
FROM modeling_loans

UNION ALL
SELECT 'interest_rate_range', 'Interest rate is between 5% and 30%',
       COUNT(*) FILTER (WHERE int_rate NOT BETWEEN 5 AND 30)
FROM modeling_loans

UNION ALL
SELECT 'outcomes_complete', 'Every loan has a complete repayment record',
       (SELECT COUNT(*)
        FROM modeling_loans AS m
        LEFT JOIN loan_outcomes AS o USING (id)
        WHERE o.id IS NULL OR o.funded_amnt IS NULL OR o.total_pymnt IS NULL
           OR o.total_rec_prncp IS NULL OR o.recoveries IS NULL)

UNION ALL
SELECT 'principal_repaid_bounded', 'Principal repaid never exceeds the funded amount',
       COUNT(*) FILTER (WHERE total_rec_prncp > funded_amnt + 1)
FROM loan_outcomes

UNION ALL
SELECT 'charged_off_short_paid', 'Charged-off loans repaid less than their funded principal',
       (SELECT COUNT(*)
        FROM modeling_loans AS m
        JOIN loan_outcomes AS o USING (id)
        WHERE m.default_flag = 1 AND o.total_rec_prncp >= o.funded_amnt);
