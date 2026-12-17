"""Read-only DuckDB and inference adapter for the two saved project pipelines."""
import numpy as np
import pandas as pd
import joblib
import duckdb
from sklearn.metrics import roc_auc_score, roc_curve, average_precision_score, brier_score_loss


def inputs(df, bundle):
    # Reproduce src/final_models.py on the same raw units as modeling_loans.
    X = df.copy()
    income = X["annual_inc"]
    X["loan_to_income"] = X["loan_amnt"] / income.where(income > 0)
    X["log_annual_inc"] = np.log1p(income.where(income >= 0))
    X["log_revol_bal"] = np.log1p(X.revol_bal.where(X.revol_bal >= 0))
    cats = bundle["categorical_features"]
    X[cats] = X[cats].fillna("Missing")
    return X[bundle["numerical_features"] + cats]


def predict(df, bundle):
    raw = bundle["model"].predict_proba(inputs(df, bundle))[:, 1]
    p = np.clip(raw, 1e-6, 1 - 1e-6)
    logit = np.log(p / (1 - p)).reshape(-1, 1)
    adjusted = bundle["calibrator"].predict_proba(logit)[:, 1]
    return raw, adjusted


def metrics(y, p):
    auc = roc_auc_score(y, p)
    fpr, tpr, _ = roc_curve(y, p)
    return list(map(float, (auc, 2 * auc - 1, max(tpr - fpr),
                            average_precision_score(y, p), brier_score_loss(y, p), np.mean(p))))


def summarize(name, test, raw, adjusted):
    y = test.default_flag.to_numpy()
    amount = test.loan_amnt.to_numpy()
    auc, gini, ks, ap, brier, rate = metrics(y, raw)
    # Project reports use the 60% scenario. Browser rescales these sums for other LGDs.
    base = amount * raw * .60
    cal = amount * adjusted * .60
    groups = pd.qcut(raw, 10, labels=False, duplicates="drop")
    if len(np.unique(groups)) != 10 or not np.isfinite(groups).all():
        raise ValueError("Ten distinct risk bands are required for this report.")
    rows = []
    for i in range(10):
        mask = groups == i
        rows.append([float(amount[mask].sum()), float(y[mask].mean()*100),
                     float(raw[mask].mean()*100), float(adjusted[mask].mean()*100),
                     float(base[mask].sum()), float(cal[mask].sum()), int(mask.sum())])
    return dict(model=name, auc=auc, gini=gini, ks=ks, ap=ap,
                brier=[brier, float(brier_score_loss(y, adjusted))],
                pred=[rate, float(adjusted.mean())],
                loss=[float(base.sum()), float(cal.sum())], rows=rows)


class Scoring:
    def __init__(self, root):
        self.db = root / "data/credit_risk.duckdb"
        paths = {n: root / "models" / f"{n.lower()}_calibrated.joblib"
                 for n in ["Enhanced", "Independent"]}
        for path in [self.db, *paths.values()]:
            if not path.is_file():
                raise FileNotFoundError(f"Missing project file {path}")
        self.bundles = {name: joblib.load(path) for name, path in paths.items()}
        for b in self.bundles.values():
            if b["calibrator"].coef_[0, 0] <= 0:
                raise ValueError("This report expects positive calibration slopes.")

    def portfolio(self):
        with duckdb.connect(str(self.db), read_only=True) as con:
            test = con.execute("""
                SELECT m.*, r.sub_grade,
                       TRY_CAST(REPLACE(r.int_rate, '%', '') AS DOUBLE) AS int_rate
                FROM modeling_loans AS m
                LEFT JOIN raw_loans AS r
                  ON m.id = r.id AND TRIM(r.term) = '36 months'
                 AND YEAR(TRY_STRPTIME(r.issue_d, '%b-%Y')) = 2014
                 AND r.loan_status IN ('Fully Paid','Charged Off')
                WHERE YEAR(m.issue_date) = 2014 ORDER BY m.id
            """).df()
            training = con.execute("""
                SELECT sub_grade, COUNT(*) AS n,
                       SUM(CASE WHEN loan_status = 'Charged Off' THEN 1 ELSE 0 END) AS bad
                FROM raw_loans WHERE TRIM(term) = '36 months'
                  AND YEAR(TRY_STRPTIME(issue_d,'%b-%Y')) BETWEEN 2011 AND 2012
                  AND loan_status IN ('Fully Paid','Charged Off') GROUP BY sub_grade
            """).df()
        if (len(test) != 162570 or not test.id.is_unique or test.id.isna().any()
                or training.n.sum() != 57571 or not test.default_flag.isin([0, 1]).all()
                or test[['loan_amnt','sub_grade','int_rate']].isna().any().any()):
            raise ValueError("The cohort or join differs from the validated project. Check IDs, dates and pricing.")
        train_rates = (training.bad / training.n).set_axis(training.sub_grade)
        bench = test.sub_grade.map(train_rates).fillna(training.bad.sum() / training.n.sum())
        models = [summarize(n, test, *predict(test, b)) for n, b in self.bundles.items()]
        bundle = self.bundles["Enhanced"]
        encoder = bundle["model"].named_steps["preprocessor"].named_transformers_["cat"]
        cats = dict(zip(bundle["categorical_features"], [list(map(str,c)) for c in encoder.categories_]))
        return dict(mode="live", n=len(test), charged=int(test.default_flag.sum()),
                    volume=float(test.loan_amnt.sum()), models=models,
                    benchmark=metrics(test.default_flag, bench), categories=cats)

    def simulate(self, values):
        return {name: [float(p[0]) for p in predict(pd.DataFrame([values]), b)]
                for name, b in self.bundles.items()}
