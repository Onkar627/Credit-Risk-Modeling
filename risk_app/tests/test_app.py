"""FastAPI integration tests. All loan rows and trained pipelines here are synthetic."""

import sys
from pathlib import Path

import duckdb
import joblib
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from credit_risk.features import model_inputs

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from run import create_app  # noqa: E402

EXAMPLE = dict(
    loan_amnt=10000,
    annual_inc=58000,
    dti=15,
    fico_range_low=710,
    emp_length="5 years",
    home_ownership="RENT",
    purpose="credit_card",
    delinq_2yrs=0,
    inq_last_6mths=1,
    open_acc=10,
    total_acc=22,
    revol_bal=6000,
    revol_util=42,
    pub_rec=0,
    int_rate=12.69,
)


def test_snapshot():
    client = TestClient(create_app())
    assert client.get("/").status_code == 200
    report = client.get("/api/portfolio").json()
    assert report["mode"] == "snapshot"
    for model in report["models"]:
        assert sum(r[0] for r in model["rows"]) == round(report["volume"])
        assert sum(r[-1] for r in model["rows"]) == report["n"]
        assert abs(sum(r[4] for r in model["rows"]) - model["loss"][0]) < 20
    assert client.post("/api/simulate", json=EXAMPLE).status_code == 409


def synthetic_database(path, train_rows=57_571, test_rows=162_570):
    with duckdb.connect(str(path)) as con:
        con.execute(f"""
            CREATE TABLE modeling_loans AS
            SELECT i::VARCHAR AS id,
                   CASE WHEN i < {test_rows} THEN DATE '2014-01-01' ELSE DATE '2011-06-01' END AS issue_date,
                   2000 + i % 30000 AS loan_amnt, 24000 + i % 80000 AS annual_inc,
                   (i % 75) * 4 AS revol_bal, 'RENT' AS home_ownership,
                   'credit_card' AS purpose, '5 years' AS emp_length,
                   'A' || (1 + i % 5)::VARCHAR AS sub_grade, (i % 10 + 6)::DOUBLE AS int_rate,
                   (i % 6 = 0)::INT AS default_flag
            FROM range({test_rows + train_rows}) AS t(i)
        """)


def synthetic_bundles(models_dir):
    rng = np.random.default_rng(42)
    frame = pd.DataFrame([EXAMPLE] * 700)
    frame["loan_amnt"] = rng.uniform(1000, 35000, len(frame))
    frame["annual_inc"] = rng.uniform(20000, 115000, len(frame))
    frame["int_rate"] = rng.uniform(6, 20, len(frame))
    y = (rng.random(len(frame)) < frame["loan_amnt"] / 50000).astype(int)
    for name in ("independent", "enhanced"):
        numeric = ["loan_to_income", "log_annual_inc", "log_revol_bal"]
        if name == "enhanced":
            numeric.append("int_rate")
        categorical = ["emp_length", "home_ownership", "purpose"]
        transformer = ColumnTransformer(
            [("num", StandardScaler(), numeric), ("cat", OneHotEncoder(), categorical)]
        )
        estimator = (
            LogisticRegression()
            if name == "independent"
            else XGBClassifier(max_depth=2, n_estimators=15, n_jobs=2)
        )
        model = Pipeline([("preprocessor", transformer), ("classifier", estimator)])
        model.fit(model_inputs(frame, numeric, categorical), y)
        bundle = {
            "name": name,
            "model": model,
            "numerical_features": numeric,
            "categorical_features": categorical,
            "calibrator": LogisticRegression().fit([[-1], [1]], [0, 1]),
        }
        joblib.dump(bundle, models_dir / f"{name}_calibrated.joblib")


def test_live(tmp_path):
    (tmp_path / "models").mkdir()
    (tmp_path / "data").mkdir()
    synthetic_database(tmp_path / "data" / "credit_risk.duckdb")
    synthetic_bundles(tmp_path / "models")

    client = TestClient(create_app(True, tmp_path))
    report = client.get("/api/portfolio").json()
    assert report["mode"] == "live" and report["n"] == 162_570
    assert all(sum(r[-1] for r in model["rows"]) == 162_570 for model in report["models"])
    assert report["categories"]["purpose"] == ["credit_card"]

    result = client.post("/api/simulate", json=EXAMPLE).json()
    assert set(result) == {"Enhanced", "Independent"}
    assert all(0 <= p <= 1 for values in result.values() for p in values)
    # Only the enhanced model reads the interest rate.
    higher_rate = client.post("/api/simulate", json={**EXAMPLE, "int_rate": 20}).json()
    assert higher_rate["Independent"] == result["Independent"]
    assert client.post("/api/simulate", json={**EXAMPLE, "annual_inc": 0}).status_code == 422
    assert client.post("/api/simulate", json={**EXAMPLE, "open_acc": 30}).status_code == 422
