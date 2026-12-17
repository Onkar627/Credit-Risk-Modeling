"""Paths and study design shared by every pipeline stage."""

import os
from pathlib import Path

ROOT = Path(os.environ.get("CREDIT_RISK_ROOT", Path(__file__).resolve().parents[2]))

RAW_FILE = ROOT / "data" / "raw" / "accepted_2007_to_2018Q4.csv.gz"
DATABASE = ROOT / "data" / "credit_risk.duckdb"
SQL_DIR = ROOT / "sql"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
DASHBOARD_SNAPSHOT = ROOT / "risk_app" / "snapshot.json"

# Vintage split: every model is tested on loans issued after the ones it learned from.
SPLIT_YEARS = {"train": (2011, 2012), "validation": (2013, 2013), "test": (2014, 2014)}
EXPECTED_ROWS = {"train": 57_571, "validation": 100_422, "test": 162_570}

RANDOM_STATE = 42

# Loss given default assumed in the dashboard's default scenario, applied to
# original principal. The empirical equivalent is estimated in evaluation.py.
SCENARIO_LGD = 0.60
