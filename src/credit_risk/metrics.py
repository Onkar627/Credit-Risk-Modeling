"""Discrimination, calibration and rank-ordering measures for probability scores."""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score, roc_curve

GRID = np.linspace(0, 1, 101)  # curve resolution: every percentage point


def ks_statistic(y, score):
    """Kolmogorov-Smirnov: the largest gap between cumulative bad and good distributions."""
    fpr, tpr, _ = roc_curve(y, score)
    return float(np.max(tpr - fpr))


def calibration_slope(y, probabilities):
    """Intercept and slope of a logistic fit of outcomes on predicted log-odds.

    A well-calibrated model has an intercept near 0 and a slope near 1. A slope
    below 1 means predictions are too spread out; above 1, too compressed.
    """
    p = np.clip(np.asarray(probabilities, dtype=float), 1e-6, 1 - 1e-6)
    x = np.log(p / (1 - p)).reshape(-1, 1)
    fit = LogisticRegression(alpha=1e-6, max_iter=1000).fit(x, np.asarray(y))
    return float(fit.intercept_[0]), float(fit.coef_[0, 0])


def performance(y, probabilities):
    """Standard validation measures for one set of predicted probabilities."""
    y = np.asarray(y)
    p = np.asarray(probabilities, dtype=float)
    auc = roc_auc_score(y, p)
    return {
        "roc_auc": auc,
        "gini": 2 * auc - 1,
        "ks": ks_statistic(y, p),
        "average_precision": average_precision_score(y, p),
        "brier_score": brier_score_loss(y, p),
        "mean_pd": float(p.mean()),
        "observed_rate": float(y.mean()),
    }


def rank_performance(y, score):
    """Measures that only need a ranking, for scores that are not probabilities."""
    auc = roc_auc_score(y, score)
    return {"roc_auc": auc, "gini": 2 * auc - 1, "ks": ks_statistic(y, score)}


def roc_points(y, score, grid=GRID):
    """True positive rate on a fixed false positive grid, for compact plotting."""
    fpr, tpr, _ = roc_curve(y, score)
    return pd.DataFrame({"false_positive_rate": grid, "true_positive_rate": np.interp(grid, fpr, tpr)})


def gains_table(y, score, grid=GRID):
    """Cumulative share of bads and goods captured, riskiest loans first.

    The KS statistic is the largest vertical gap between the two curves.
    """
    y = np.asarray(y)
    order = np.argsort(-np.asarray(score, dtype=float), kind="stable")
    bads = np.cumsum(y[order]) / y.sum()
    goods = np.cumsum(1 - y[order]) / (1 - y).sum()
    population = np.arange(1, len(y) + 1) / len(y)
    return pd.DataFrame(
        {
            "population_share": grid,
            "bad_share": np.interp(grid, population, bads, left=0),
            "good_share": np.interp(grid, population, goods, left=0),
        }
    )


def decile_table(y, probabilities, calibrated, exposure, lgd):
    """Ten equal-sized groups by predicted risk, with expected loss at a given LGD."""
    df = pd.DataFrame(
        {
            "default": np.asarray(y),
            "pd": np.asarray(probabilities, dtype=float),
            "pd_calibrated": np.asarray(calibrated, dtype=float),
            "exposure": np.asarray(exposure, dtype=float),
        }
    )
    df["risk_decile"] = pd.qcut(df["pd"], 10, labels=False) + 1
    df["expected_loss"] = df["pd"] * lgd * df["exposure"]
    df["expected_loss_calibrated"] = df["pd_calibrated"] * lgd * df["exposure"]
    return (
        df.groupby("risk_decile")
        .agg(
            loans=("default", "size"),
            loan_volume=("exposure", "sum"),
            charged_off=("default", "sum"),
            observed_rate=("default", "mean"),
            mean_pd=("pd", "mean"),
            mean_pd_calibrated=("pd_calibrated", "mean"),
            expected_loss=("expected_loss", "sum"),
            expected_loss_calibrated=("expected_loss_calibrated", "sum"),
        )
        .reset_index()
    )
