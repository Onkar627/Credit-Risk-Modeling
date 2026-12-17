"""Live mode: report on the 2014 test vintage and score fictional loans with your own models.

All modeling logic comes from the credit_risk package, so the app and the
pipeline always compute features, predictions and metrics the same way.
"""

import pandas as pd

from credit_risk import config, data, evaluation, export, models

NAMES = {"Enhanced": "enhanced", "Independent": "independent"}


class Scoring:
    def __init__(self, root):
        self.db = root / "data" / "credit_risk.duckdb"
        if not self.db.is_file():
            raise FileNotFoundError(f"Missing project file {self.db}")
        self.bundles = {label: models.load_bundle(name, root / "models") for label, name in NAMES.items()}
        for bundle in self.bundles.values():
            if bundle["calibrator"].coef_[0, 0] <= 0:
                raise ValueError("This report expects positive calibration slopes.")

    def portfolio(self):
        train = data.load_split("train", self.db, config.EXPECTED_ROWS["train"])
        test = data.load_split("test", self.db, config.EXPECTED_ROWS["test"])
        bundles = {NAMES[label]: bundle for label, bundle in self.bundles.items()}
        scored = evaluation.score_loans(test, bundles, train)
        deciles = {name: evaluation.deciles(scored, name, config.SCENARIO_LGD) for name in bundles}
        report = export.dashboard_snapshot(
            evaluation.test_metrics(scored),
            deciles,
            n=len(test),
            volume=test["loan_amnt"].sum(),
            charged=test["default_flag"].sum(),
        )
        encoder = self.bundles["Enhanced"]["model"].named_steps["preprocessor"].named_transformers_["cat"]
        report["categories"] = {
            column: [str(level) for level in levels]
            for column, levels in zip(self.bundles["Enhanced"]["categorical_features"], encoder.categories_)
        }
        report["mode"] = "live"
        return report

    def simulate(self, values):
        loan = pd.DataFrame([values])
        return {
            label: [float(p[0]) for p in models.predict(bundle, loan)]
            for label, bundle in self.bundles.items()
        }
