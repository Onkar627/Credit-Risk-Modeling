# SQL

DuckDB SQL, run against the `raw_loans` table that `credit-risk ingest` loads from the LendingClub CSV.

| Folder | Purpose |
| --- | --- |
| [`pipeline/`](pipeline) | [`create_modeling_tables.sql`](pipeline/create_modeling_tables.sql) builds `modeling_loans` (fields known at application and pricing, plus the target) and `loan_outcomes` (repayments and recoveries, kept apart to prevent leakage) |
| [`checks/`](checks) | [`data_quality.sql`](checks/data_quality.sql): 12 rules that must report zero failures before any model is trained |
| [`exploration/`](exploration) | Queries used to understand the data and choose the cohort, run by hand |

## Exploratory queries

| Query | Question it answered |
| --- | --- |
| [`schema.sql`](exploration/schema.sql) | Which of the 151 raw fields exist, and as what types? |
| [`loan_status.sql`](exploration/loan_status.sql) | Which loan statuses occur, and how often? |
| [`loan_maturity.sql`](exploration/loan_maturity.sql) | Which issue years and terms have mostly final outcomes? This led to 36-month loans from 2011–2014. |
| [`invalid_records.sql`](exploration/invalid_records.sql) | Are there rows with no status, date or term? |
| [`target_population.sql`](exploration/target_population.sql), [`target_validation.sql`](exploration/target_validation.sql) | How is the target population defined, and how are statuses distributed in it? |
| [`modeling_dataset_validation.sql`](exploration/modeling_dataset_validation.sql) | Counts, duplicates, default rate and missing values in the cohort |
| [`missingness_by_year.sql`](exploration/missingness_by_year.sql) | Which fields are missing in early vintages, and so unusable? |
| [`temporal_split.sql`](exploration/temporal_split.sql) | Size and date range of each vintage split |
| [`numerical_summary.sql`](exploration/numerical_summary.sql), [`outlier_analysis.sql`](exploration/outlier_analysis.sql) | Distributions and extreme values of numeric fields |
| [`fico_risk_analysis.sql`](exploration/fico_risk_analysis.sql), [`dti_risk_analysis.sql`](exploration/dti_risk_analysis.sql), [`categorical_analysis.sql`](exploration/categorical_analysis.sql) | How does the default rate change across FICO bands, debt-to-income bands and categories? |
