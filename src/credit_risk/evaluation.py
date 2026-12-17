"""Out-of-time evaluation: performance, risk deciles, approval strategy and losses."""

import numpy as np
import pandas as pd

from .metrics import calibration_slope, decile_table, gains_table, performance, roc_points
from .models import predict

APPROVAL_RATES = np.round(np.arange(0.50, 1.0001, 0.01), 2)

MODEL_LABELS = {
    "enhanced": "Enhanced XGBoost",
    "independent": "Independent logistic regression",
    "scorecard": "Points scorecard",
    "benchmark": "LendingClub sub-grade",
}


def subgrade_benchmark(train, target):
    """LendingClub's own grade as a model: each sub-grade's charge-off rate in training."""
    rates = train.groupby("sub_grade")["default_flag"].mean()
    fallback = train["default_flag"].mean()
    return target["sub_grade"].map(rates).fillna(fallback).to_numpy(dtype=float)


def score_loans(df, bundles, train, scorecard=None):
    """One row per loan with every model's predictions alongside the outcome."""
    keep = ["id", "issue_date", "split", "default_flag", "loan_amnt", "sub_grade", "int_rate"]
    scored = df[[c for c in keep if c in df]].copy()
    for name, bundle in bundles.items():
        scored[f"{name}_pd"], scored[f"{name}_pd_calibrated"] = predict(bundle, df)
    scored["benchmark_pd"] = subgrade_benchmark(train, df)
    if scorecard is not None:
        scored["scorecard_points"] = scorecard.score(df)
        scored["scorecard_pd"] = scorecard.probability(df)
    return scored


def risk_columns(scored):
    """Probability column per model, ordered for display."""
    names = [n for n in ("enhanced", "independent", "scorecard", "benchmark") if f"{n}_pd" in scored]
    return {n: f"{n}_pd" for n in names}


def test_metrics(scored):
    """Discrimination and calibration of every model on the test vintage."""
    y = scored["default_flag"]
    rows = []
    for name, column in risk_columns(scored).items():
        variants = [("original", column)]
        if f"{column}_calibrated" in scored:
            variants.append(("calibrated", f"{column}_calibrated"))
        for variant, col in variants:
            intercept, slope = calibration_slope(y, scored[col])
            rows.append(
                {
                    "model": name,
                    "label": MODEL_LABELS[name],
                    "variant": variant,
                    "uses_pricing": name in ("enhanced", "benchmark"),
                    **performance(y, scored[col]),
                    "calibration_intercept": intercept,
                    "calibration_slope": slope,
                }
            )
    return pd.DataFrame(rows)


def curves(scored):
    """ROC and gains curves on fixed grids, ready to plot without loan-level data."""
    y = scored["default_flag"]
    roc, gains = [], []
    for name, column in risk_columns(scored).items():
        roc.append(roc_points(y, scored[column]).assign(model=name))
        gains.append(gains_table(y, scored[column]).assign(model=name))
    return pd.concat(roc, ignore_index=True), pd.concat(gains, ignore_index=True)


def deciles(scored, name, lgd):
    table = decile_table(
        scored["default_flag"],
        scored[f"{name}_pd"],
        scored[f"{name}_pd_calibrated"],
        scored["loan_amnt"],
        lgd,
    )
    return table.assign(model=name, lgd=lgd)


def exposure_at_default(df):
    """Principal still owed when a loan defaulted: funded amount less principal repaid."""
    return (df["funded_amnt"] - df["total_rec_prncp"]).clip(lower=0)


def realized_losses(df):
    """Principal lost on each charged-off loan: exposure at default less net recoveries."""
    recovered = (df["recoveries"] - df["collection_recovery_fee"]).clip(lower=0)
    loss = (exposure_at_default(df) - recovered).clip(lower=0)
    return np.where(df["default_flag"].to_numpy() == 1, loss, 0.0)


def with_outcomes(loans, outcomes):
    """Attach repayment outcomes, realized loss and net cash to each loan."""
    df = loans.merge(outcomes, on="id", how="left", validate="one_to_one")
    if df["funded_amnt"].isna().any():
        raise ValueError("Some loans have no repayment outcome")
    df["realized_loss"] = realized_losses(df)
    df["net_cash"] = df["total_pymnt"] - df["funded_amnt"]
    return df


def loss_parameters(loans, outcomes):
    """Exposure at default (EAD) and loss given default (LGD) from charged-off loans."""
    return _loss_summary(with_outcomes(loans, outcomes))


def _loss_summary(df):
    bad = df[df["default_flag"] == 1]
    ead = exposure_at_default(bad)
    return {
        "ead_share_of_principal": ead.sum() / bad["funded_amnt"].sum(),
        "lgd": bad["realized_loss"].sum() / ead.sum(),
        "loss_share_of_principal": bad["realized_loss"].sum() / bad["funded_amnt"].sum(),
    }


def loss_by_vintage(loans, outcomes):
    """Default rate, EAD, LGD, portfolio loss and realized return by issue year."""
    df = with_outcomes(loans, outcomes)
    rows = []
    for year, group in df.groupby(df["issue_date"].dt.year):
        rows.append(
            {
                "issue_year": year,
                "loans": len(group),
                "default_rate": group["default_flag"].mean(),
                **_loss_summary(group),
                "portfolio_loss_rate": group["realized_loss"].sum() / group["funded_amnt"].sum(),
                "net_return_on_principal": group["net_cash"].sum() / group["funded_amnt"].sum(),
            }
        )
    return pd.DataFrame(rows)


def expected_loss_backtest(scored, outcomes, params):
    """Expected loss (PD x EAD x LGD, from training parameters) against realized loss."""
    test = with_outcomes(scored, outcomes)
    realized = test["realized_loss"].sum()
    rows = []
    for name, column in risk_columns(scored).items():
        for variant, col in (("original", column), ("calibrated", f"{column}_calibrated")):
            if col in test:
                expected = (test[col] * test["funded_amnt"]).sum() * params["loss_share_of_principal"]
                rows.append(
                    {
                        "model": name,
                        "variant": variant,
                        "expected_loss": expected,
                        "realized_loss": realized,
                        "expected_to_realized": expected / realized,
                    }
                )
    return pd.DataFrame(rows)


def approval_strategy(
    scored,
    outcomes,
    models=("independent", "enhanced", "scorecard", "benchmark"),
    approval_rates=APPROVAL_RATES,
):
    """Approve the lowest-risk share of loans and measure what the approved book did.

    Retrospective: every loan in the data was in fact approved, so declines are
    counterfactual. Net cash ignores servicing fees, funding costs and timing.
    """
    df = with_outcomes(scored, outcomes)
    y = df["default_flag"].to_numpy()
    funded = df["funded_amnt"].to_numpy()
    total_bads, total_goods = y.sum(), (1 - y).sum()
    rows = []
    for name in models:
        column = f"{name}_pd"
        if column not in df:
            continue
        order = np.argsort(df[column].to_numpy(), kind="stable")  # safest first
        cum_bad = np.cumsum(y[order])
        cum_good = np.cumsum(1 - y[order])
        cum_funded = np.cumsum(funded[order])
        cum_loss = np.cumsum(df["realized_loss"].to_numpy()[order])
        cum_net = np.cumsum(df["net_cash"].to_numpy()[order])
        for rate in approval_rates:
            k = int(round(rate * len(df))) - 1
            rows.append(
                {
                    "model": name,
                    "approval_rate": float(rate),
                    "approved_loans": k + 1,
                    "approved_bad_rate": cum_bad[k] / (k + 1),
                    "charge_offs_avoided": 1 - cum_bad[k] / total_bads,
                    "good_loans_declined": 1 - cum_good[k] / total_goods,
                    "approved_principal": cum_funded[k],
                    "realized_loss_rate": cum_loss[k] / cum_funded[k],
                    "net_return_on_principal": cum_net[k] / cum_funded[k],
                    "net_cash": cum_net[k],
                }
            )
    return pd.DataFrame(rows)


def calibration_by_quarter(scored_all):
    """Observed default rate against mean predictions for every issue quarter."""
    df = scored_all.copy()
    df["quarter"] = df["issue_date"].dt.to_period("Q").astype(str)
    columns = [c for c in df if c.endswith("_pd") or c.endswith("_pd_calibrated")]
    out = df.groupby(["quarter", "split"]).agg(
        loans=("default_flag", "size"),
        observed_rate=("default_flag", "mean"),
        **{c: (c, "mean") for c in columns},
    )
    return out.reset_index()
