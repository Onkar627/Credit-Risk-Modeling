import duckdb
from pathlib import Path

con = duckdb.connect(
    "data/credit_risk.duckdb",
    read_only=True
)

# Check available tables
print(con.execute("SHOW TABLES").fetchall())

# Read SQL file
query = Path("sql/enhanced_modeling_data.sql").read_text()

print("SQL query:")
print(repr(query))

# Execute SQL
con.execute(query)
print("SQL execution successful")

# Convert to Pandas DataFrame
result = con.df()

print(result.to_string(index=False))

con.close()