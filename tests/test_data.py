"""Cohort construction, data quality rules and the vintage split."""

import duckdb
import pytest
from synthetic import synthetic_raw_loans, write_raw

from credit_risk import data
from credit_risk.features import OUTCOME_COLUMNS


def test_cohort_keeps_only_final_36_month_loans_from_2011_to_2014(database, raw_loans):
    with duckdb.connect(str(database), read_only=True) as con:
        ids = {r[0] for r in con.execute("SELECT id FROM modeling_loans").fetchall()}
        outcomes = con.execute("SELECT COUNT(*) FROM loan_outcomes").fetchone()[0]
    assert ids.isdisjoint({"x1", "x2", "x3", "x4"})
    assert len(ids) == len(raw_loans) - 4 == outcomes


def test_modeling_table_holds_no_outcome_fields(database):
    with duckdb.connect(str(database), read_only=True) as con:
        columns = {r[0] for r in con.execute("DESCRIBE modeling_loans").fetchall()}
    assert columns & OUTCOME_COLUMNS == {"default_flag"}


def test_quality_rules_catch_bad_records(tmp_path):
    raw = synthetic_raw_loans(n=300)
    raw.loc[0, "fico_range_low"] = "900"
    raw.loc[1, "int_rate"] = None
    db = tmp_path / "bad.duckdb"
    write_raw(db, raw)
    failures = data.build_tables(db).set_index("rule")["failures"]
    assert failures["fico_range"] == 1
    assert failures["pricing_present"] == 1
    assert failures.drop(["fico_range", "pricing_present"]).eq(0).all()


def test_vintage_splits_do_not_overlap_in_time(splits):
    train, validation, test = splits["train"], splits["validation"], splits["test"]
    assert train["issue_date"].max() < validation["issue_date"].min()
    assert validation["issue_date"].max() < test["issue_date"].min()
    assert set(train["issue_date"].dt.year) == {2011, 2012}
    assert set(test["issue_date"].dt.year) == {2014}
    assert not set(train["id"]) & set(test["id"])


def test_split_size_is_checked(database):
    with pytest.raises(ValueError, match="expected"):
        data.load_split("test", database, expected_rows=1)


def test_split_names_follow_issue_year(database):
    loans = data.load_loans(database)
    expected = loans["issue_date"].dt.year.map(
        {2011: "train", 2012: "train", 2013: "validation", 2014: "test"}
    )
    assert (loans["split"] == expected).all()
