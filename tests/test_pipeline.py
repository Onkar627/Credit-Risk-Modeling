"""End-to-end run of every pipeline stage on synthetic loans."""

import json

import pandas as pd

from credit_risk import cli


def test_full_pipeline_runs_on_synthetic_data(project):
    for stage in ("build", "select", "train", "scorecard", "evaluate", "stability", "explain", "dashboard"):
        cli.run(stage)

    reports = project / "reports"
    metrics = pd.read_csv(reports / "test_metrics.csv")
    assert set(metrics["model"]) == {"enhanced", "independent", "scorecard", "benchmark"}
    assert metrics["roc_auc"].between(0.5, 1).all()  # synthetic data carries a real signal

    selection = pd.read_csv(reports / "model_selection.csv")
    assert set(selection["selected_as"].dropna()) == {"independent", "enhanced", "benchmark"}

    strategy = pd.read_csv(reports / "approval_strategy.csv")
    full = strategy[strategy["approval_rate"] == 1.0]
    assert full["approved_bad_rate"].nunique() == 1 and (full["charge_offs_avoided"] == 0).all()

    for name in (
        "deciles",
        "roc_ks",
        "approval_strategy",
        "scorecard",
        "calibration_drift",
        "stability",
        "permutation_importance",
        "shap_enhanced",
    ):
        assert (reports / "figures" / f"{name}.png").stat().st_size > 10_000

    for name in ("independent.json", "enhanced.json", "enhanced_xgboost.json", "scorecard.json"):
        assert (project / "models" / name).is_file()

    snapshot = json.loads((project / "snapshot.json").read_text())
    assert [m["model"] for m in snapshot["models"]] == ["Enhanced", "Independent"]
    assert sum(r[-1] for r in snapshot["models"][0]["rows"]) == snapshot["n"]
    assert set(snapshot["strategy"]) == {"independent", "scorecard", "benchmark"}
    for name, rows in snapshot["strategy"].items():
        report = strategy[strategy["model"] == name]
        assert [row[5] for row in rows] == report["approved_loans"].tolist()
        assert [row[1] for row in rows] == report["approved_bad_rate"].tolist()
        assert [row[6] for row in rows] == [round(v, 2) for v in report["net_cash"]]
