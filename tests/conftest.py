"""Shared fixtures: a synthetic database and a temporary project folder."""

import shutil

import pytest
from synthetic import synthetic_raw_loans, write_raw

from credit_risk import config, data


@pytest.fixture(scope="session")
def raw_loans():
    return synthetic_raw_loans()


@pytest.fixture(scope="session")
def database(tmp_path_factory, raw_loans):
    """A DuckDB file with raw_loans loaded and the modeling tables built."""
    path = tmp_path_factory.mktemp("db") / "credit_risk.duckdb"
    write_raw(path, raw_loans)
    checks = data.build_tables(path)
    assert (checks["failures"] == 0).all(), checks
    return path


@pytest.fixture(scope="session")
def splits(database):
    return data.load_splits(database, check_counts=False)


@pytest.fixture
def project(tmp_path, monkeypatch, database):
    """Point every pipeline path at a temporary project folder."""
    db = tmp_path / "data" / "credit_risk.duckdb"
    db.parent.mkdir()
    shutil.copy(database, db)
    counts = {name: len(df) for name, df in data.load_splits(db, check_counts=False).items()}
    monkeypatch.setattr(config, "ROOT", tmp_path)
    monkeypatch.setattr(config, "DATABASE", db)
    monkeypatch.setattr(config, "MODELS_DIR", tmp_path / "models")
    monkeypatch.setattr(config, "REPORTS_DIR", tmp_path / "reports")
    monkeypatch.setattr(config, "FIGURES_DIR", tmp_path / "reports" / "figures")
    monkeypatch.setattr(config, "DASHBOARD_SNAPSHOT", tmp_path / "snapshot.json")
    monkeypatch.setattr(config, "EXPECTED_ROWS", counts)
    return tmp_path
