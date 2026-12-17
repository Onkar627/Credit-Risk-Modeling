"""Render README figures from the aggregate results in reports/.

Run after evaluate_final.py, explain_models.py and portfolio_risk.py:

    python src/make_figures.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"

# Categorical slots 1-3 (validated all-pairs for colour-vision deficiency).
OBSERVED, ORIGINAL, CALIBRATED = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"

MODELS = {"enhanced": "Enhanced XGBoost (with interest rate)",
          "independent": "Independent logistic regression"}

LABELS = {
    "int_rate": "Interest rate", "annual_inc": "Annual income", "loan_amnt": "Loan amount",
    "fico_range_low": "FICO (lower bound)", "inq_last_6mths": "Inquiries, last 6 months",
    "purpose": "Loan purpose", "open_acc": "Open accounts", "emp_length": "Employment length",
    "revol_util": "Revolving utilization", "dti": "Debt-to-income", "home_ownership": "Home ownership",
    "total_acc": "Total accounts", "delinq_2yrs": "Delinquencies, 2 years",
    "pub_rec": "Public records", "revol_bal": "Revolving balance",
}

plt.rcParams.update({
    "font.family": ["Inter", "DejaVu Sans"], "font.size": 10,
    "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "axes.titlecolor": INK,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.dpi": 200,
})


def decile_chart():
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, (name, title) in zip(axes, MODELS.items()):
        df = pd.read_csv(REPORTS / f"{name}_portfolio_risk.csv")
        x = df["risk_decile"]
        series = [("Observed", df["actual_rate"], OBSERVED, "-"),
                  ("Predicted", df["original_pd"], ORIGINAL, "-"),
                  ("Calibrated", df["calibrated_pd"], CALIBRATED, "--")]
        for label, y, color, style in series:
            ax.plot(x, y * 100, style, color=color, lw=2, marker="o", ms=4.5,
                    markeredgecolor="white", markeredgewidth=1.2, label=label, zorder=3)
        top = df["actual_rate"].iloc[-1] * 100
        lift = df["actual_rate"].iloc[-1] / df["actual_rate"].iloc[0]
        ax.text(0.02, 0.96, f"Decile 10 observed: {top:.1f}%   |   Top vs bottom decile: {lift:.1f}x",
                transform=ax.transAxes, va="top", color=INK, fontsize=9)
        ax.set_title(title, pad=10)
        ax.set_xticks(range(1, 11))
        ax.set_xlim(0.4, 10.8)
        ax.set_xlabel("Risk decile (1 = lowest predicted risk)")
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Charge-off rate")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncol=3, frameon=False,
               bbox_to_anchor=(0.99, 1.0), fontsize=9.5, labelcolor=INK)
    fig.suptitle("2014 out-of-time test: observed vs predicted charge-off by risk decile",
                 x=0.01, ha="left", fontsize=12.5, fontweight="bold", color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(FIGURES / "decile_calibration.png")
    plt.close(fig)


def importance_chart():
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharex=True)
    for ax, (name, title), color in zip(axes, MODELS.items(), [OBSERVED, ORIGINAL]):
        df = pd.read_csv(REPORTS / f"{name}_importance.csv")
        df = df.sort_values("Importance").tail(10)
        labels = [LABELS.get(f, f) for f in df["Feature"]]
        ax.barh(labels, df["Importance"], color=color, height=0.62,
                xerr=df["Std"], error_kw=dict(ecolor=MUTED, lw=1, capsize=0), zorder=3)
        for y, v in enumerate(df["Importance"]):
            if v == df["Importance"].max():
                ax.annotate(f"{v:.3f}", (v + df["Std"].iloc[y], y), xytext=(6, 0), textcoords="offset points",
                            va="center", color=INK, fontsize=9)
        ax.set_title(title, pad=10)
        ax.set_xlabel("Mean drop in ROC-AUC when the feature is shuffled")
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", length=0, labelcolor=INK)
    fig.suptitle("Permutation importance on the 2013 validation sample (top 10 features)",
                 x=0.01, ha="left", fontsize=12.5, fontweight="bold", color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(FIGURES / "feature_importance.png")
    plt.close(fig)


if __name__ == "__main__":
    FIGURES.mkdir(parents=True, exist_ok=True)
    decile_chart()
    importance_chart()
    print("Saved figures to", FIGURES)
