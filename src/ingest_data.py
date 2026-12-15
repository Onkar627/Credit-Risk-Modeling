import duckdb

# Connect to a persistent database
con = duckdb.connect("data/credit_risk.duckdb")

# Import the CSV into a database table
con.execute("""
    CREATE TABLE IF NOT EXISTS raw_loans AS
    SELECT *
    FROM read_csv(
        'data/raw/accepted_2007_to_2018Q4.csv.gz',
        header = true,
        all_varchar = true,
        null_padding = true
    )
""")

# Verify the number of records
result = con.execute("""
    SELECT COUNT(*) AS total_records
    FROM raw_loans
""").df()

print(result)

con.close()
