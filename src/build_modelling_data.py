import duckdb
from pathlib import Path

con = duckdb.connect("data/credit_risk.duckdb")

query = Path("sql/create_modelling_table.sql").read_text()

con.execute(query)

result = con.execute("""
    SELECT COUNT(*) AS total_loans
    FROM modeling_loans
""").df()

print("Modelling table created successfully")
print(result)

con.close()