"""DuckDB storage: load the raw file, build the modeling tables and read cohorts."""

from contextlib import contextmanager

import duckdb
import pandas as pd

from . import config


@contextmanager
def connect(database=None, read_only=True):
    con = duckdb.connect(str(database or config.DATABASE), read_only=read_only)
    try:
        yield con
    finally:
        con.close()


def read_sql(relative_path, sql_dir=None):
    return ((sql_dir or config.SQL_DIR) / relative_path).read_text()


def ingest_raw(raw_file=None, database=None):
    """Load the LendingClub CSV into raw_loans, keeping every field as text."""
    raw_file = raw_file or config.RAW_FILE
    if not raw_file.is_file():
        raise FileNotFoundError(
            f"{raw_file} not found. Download accepted_2007_to_2018Q4.csv.gz from "
            "https://www.kaggle.com/datasets/wordsforthewise/lending-club"
        )
    database = database or config.DATABASE
    database.parent.mkdir(parents=True, exist_ok=True)
    with connect(database, read_only=False) as con:
        con.execute(
            "CREATE OR REPLACE TABLE raw_loans AS SELECT * FROM read_csv(?, header = true, "
            "all_varchar = true, null_padding = true)",
            [str(raw_file)],
        )
        return con.execute("SELECT COUNT(*) FROM raw_loans").fetchone()[0]


def build_tables(database=None, sql_dir=None):
    """Create modeling_loans and loan_outcomes, then run the data quality rules."""
    with connect(database, read_only=False) as con:
        con.execute(read_sql("pipeline/create_modeling_tables.sql", sql_dir))
        return con.execute(read_sql("checks/data_quality.sql", sql_dir)).df()


def split_of(issue_dates):
    """Name the split ('train', 'validation' or 'test') of each issue date."""
    years = pd.to_datetime(issue_dates).dt.year
    split = pd.Series(pd.NA, index=years.index, dtype=object)
    for name, (first, last) in config.SPLIT_YEARS.items():
        split[years.between(first, last)] = name
    return split


def load_loans(database=None):
    """All modeling loans, with their split, ordered by issue date and ID."""
    with connect(database) as con:
        df = con.execute("SELECT * FROM modeling_loans ORDER BY issue_date, id").df()
    df["issue_date"] = pd.to_datetime(df["issue_date"])
    df["split"] = split_of(df["issue_date"])
    return df


def load_split(name, database=None, expected_rows=None):
    """One vintage split. Checks the row count when the expected size is known."""
    first, last = config.SPLIT_YEARS[name]
    with connect(database) as con:
        df = con.execute(
            "SELECT * FROM modeling_loans WHERE YEAR(issue_date) BETWEEN ? AND ? ORDER BY id",
            [first, last],
        ).df()
    df["issue_date"] = pd.to_datetime(df["issue_date"])
    if expected_rows is not None and len(df) != expected_rows:
        raise ValueError(f"{name} split has {len(df):,} loans, expected {expected_rows:,}")
    if not df["id"].is_unique:
        raise ValueError(f"{name} split has duplicate loan IDs")
    return df


def load_splits(database=None, check_counts=True):
    expected = config.EXPECTED_ROWS if check_counts else {}
    return {name: load_split(name, database, expected.get(name)) for name in config.SPLIT_YEARS}


def load_outcomes(database=None):
    """Repayment and recovery amounts, for loss and return analysis only."""
    with connect(database) as con:
        return con.execute("SELECT * FROM loan_outcomes").df()
