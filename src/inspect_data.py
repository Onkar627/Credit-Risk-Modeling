from pathlib import Path
import pandas as pd

DATA_PATH = Path("data/raw/accepted_2007_to_2018Q4.csv.gz")

df = pd.read_csv(DATA_PATH, nrows=1000)

print("Dataset sample shape:")
print(df.shape)

print("\nColumn names:")
print(df.columns.tolist())

print("\nFirst five rows:")
print(df.head())

print("\nLoan status distribution:")
print(df["loan_status"].value_counts())