import duckdb

con = duckdb.connect(
    "data/credit_risk.duckdb",
    read_only=True
)

# Select our provisional modelling population
con.execute("""
    CREATE TEMP VIEW cohort AS
    SELECT *
    FROM raw_loans
    WHERE TRIM(term) = '36 months'
      AND YEAR(TRY_STRPTIME(issue_d, '%b-%Y'))
          BETWEEN 2011 AND 2014
""")

# Retrieve column names
columns = con.execute("""
    DESCRIBE cohort
""").df()["column_name"].tolist()

# Generate missing-value queries
queries = []

for col in columns:
    queries.append(f"""
        SELECT
            '{col}' AS column_name,
            COUNT(*) AS total_rows,

            COUNT(*) FILTER (
                WHERE "{col}" IS NULL
                   OR TRIM("{col}") = ''
                   OR LOWER(TRIM("{col}")) = 'nan'
            ) AS missing_count

        FROM cohort
    """)

query = " UNION ALL ".join(queries)

# Calculate missing percentages
result = con.execute(f"""
    SELECT
        *,
        ROUND(
            100.0 * missing_count / total_rows,
            2
        ) AS missing_pct

    FROM ({query}) AS profile

    ORDER BY missing_pct DESC
""").df()

print(result.to_string(index=False))

con.close()