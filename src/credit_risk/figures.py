"""Report figures. Each model keeps one colour across every chart."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .evaluation import MODEL_LABELS  # noqa: E402
from .features import label  # noqa: E402

COLORS = {"enhanced": "#257de0", "independent": "#f47230", "benchmark": "#00b894", "scorecard": "#f2a600"}
INK, MUTED, GRID, NEUTRAL = "#191919", "#666666", "#e6e6e6", "#4a4a4a"
STATUS = {"stable": "#c2c2c2", "monitor": "#fbb315", "significant shift": "#dc3c3d"}

plt.rcParams.update(
    {
        "font.family": ["Inter", "DejaVu Sans"],
        "font.size": 10,
        "axes.edgecolor": GRID,
        "axes.labelcolor": MUTED,
        "axes.titlecolor": INK,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.dpi": 200,
        "legend.frameon": False,
        "legend.fontsize": 9.5,
    }
)


def _finish(fig, title, path):
    fig.suptitle(title, x=0.01, ha="left", fontsize=12.5, fontweight="bold", color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path)
    plt.close(fig)


def _percent(axis, decimals=0):
    axis.set_major_formatter(lambda v, _: f"{v * 100:.{decimals}f}%")


def deciles(tables, path):
    """Observed and predicted charge-off rate by risk decile, one panel per model."""
    fig, axes = plt.subplots(1, len(tables), figsize=(11, 4.2), sharey=True)
    for ax, (name, t) in zip(np.atleast_1d(axes), tables.items()):
        color = COLORS[name]
        ax.plot(
            t["risk_decile"],
            t["observed_rate"],
            "-o",
            color=NEUTRAL,
            lw=2,
            ms=4.5,
            mec="white",
            mew=1.2,
            label="Observed",
            zorder=4,
        )
        ax.plot(
            t["risk_decile"],
            t["mean_pd"],
            "-o",
            color=color,
            lw=2,
            ms=4.5,
            mec="white",
            mew=1.2,
            label="Predicted",
            zorder=3,
        )
        ax.plot(
            t["risk_decile"],
            t["mean_pd_calibrated"],
            "--",
            color=color,
            lw=1.6,
            label="Calibrated on 2013",
            zorder=3,
        )
        top, bottom = t["observed_rate"].iloc[-1], t["observed_rate"].iloc[0]
        lift = f"  |  lift {top / bottom:.1f}x vs decile 1" if bottom > 0 else ""
        ax.text(
            0.02,
            0.96,
            f"Decile 10: {top:.1%} observed{lift}",
            transform=ax.transAxes,
            va="top",
            color=INK,
            fontsize=9,
        )
        ax.set_title(MODEL_LABELS[name], pad=10)
        ax.set_xticks(range(1, 11))
        ax.set_xlabel("Risk decile (1 = lowest predicted risk)")
        _percent(ax.yaxis)
        ax.grid(axis="x", visible=False)
        ax.legend(loc="center left", bbox_to_anchor=(0.0, 0.72), fontsize=9)
    np.atleast_1d(axes)[0].set_ylabel("Charge-off rate")
    _finish(fig, "Rank ordering on the 2014 out-of-time test", path)


def roc_and_gains(roc, gains, metrics, path):
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.6))
    auc = metrics[metrics["variant"] == "original"].set_index("model")["roc_auc"]
    ks = metrics[metrics["variant"] == "original"].set_index("model")["ks"]
    left.plot([0, 1], [0, 1], color=GRID, lw=1.2)
    for name in COLORS:
        r = roc[roc["model"] == name]
        if len(r):
            left.plot(
                r["false_positive_rate"],
                r["true_positive_rate"],
                color=COLORS[name],
                lw=2,
                label=f"{MODEL_LABELS[name]} (AUC {auc[name]:.3f})",
            )
    left.set_title("ROC curve", pad=10)
    left.set_xlabel("Good loans flagged (false positive rate)")
    left.set_ylabel("Charged-off loans flagged (true positive rate)")
    left.legend(loc="lower right", fontsize=8.5)
    _percent(left.xaxis)
    _percent(left.yaxis)

    g = gains[gains["model"] == "enhanced"]
    gap = (g["bad_share"] - g["good_share"]).to_numpy()
    i = int(np.argmax(gap))
    right.plot(
        g["population_share"],
        g["bad_share"],
        color=COLORS["enhanced"],
        lw=2,
        label="Charged-off loans captured",
    )
    right.plot(g["population_share"], g["good_share"], color=NEUTRAL, lw=2, label="Good loans captured")
    x = g["population_share"].iloc[i]
    right.vlines(x, g["good_share"].iloc[i], g["bad_share"].iloc[i], color=INK, lw=1.2, linestyles=":")
    right.annotate(
        f"KS {ks['enhanced']:.3f}",
        (x, (g["bad_share"].iloc[i] + g["good_share"].iloc[i]) / 2),
        xytext=(-8, 0),
        textcoords="offset points",
        ha="right",
        va="center",
        color=INK,
        fontsize=9,
    )
    right.set_title("KS: Enhanced XGBoost", pad=10)
    right.set_xlabel("Loans reviewed, riskiest first")
    right.set_ylabel("Cumulative share captured")
    right.legend(loc="lower right")
    _percent(right.xaxis)
    _percent(right.yaxis)
    _finish(fig, "Discrimination on the 2014 out-of-time test", path)


def strategy(table, overall_rate, path):
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.4), sharex=True)
    for name in ("independent", "scorecard", "benchmark", "enhanced"):
        t = table[table["model"] == name]
        if not len(t):
            continue
        style = "--" if name == "enhanced" else "-"
        left.plot(
            t["approval_rate"],
            t["approved_bad_rate"],
            style,
            color=COLORS[name],
            lw=2,
            label=MODEL_LABELS[name],
        )
        right.plot(
            t["approval_rate"],
            t["net_return_on_principal"],
            style,
            color=COLORS[name],
            lw=2,
            label=MODEL_LABELS[name],
        )
    left.axhline(overall_rate, color=MUTED, lw=1, ls=":")
    left.text(0.505, overall_rate, f"Approve all: {overall_rate:.1%}", va="bottom", color=MUTED, fontsize=9)
    point = table[(table["model"] == "independent") & np.isclose(table["approval_rate"], 0.8)]
    if len(point):
        p = point.iloc[0]
        left.annotate(
            f"Independent model, decline riskiest 20%:\n{p['approved_bad_rate']:.1%} bad rate, "
            f"{p['charge_offs_avoided']:.0%} of charge-offs avoided",
            (0.8, p["approved_bad_rate"]),
            xytext=(0.505, overall_rate - 0.004),
            textcoords="data",
            va="top",
            fontsize=8.5,
            color=INK,
            arrowprops={"arrowstyle": "-", "color": MUTED, "lw": 1},
        )
    left.set_title("Bad rate of the approved book", pad=10)
    left.set_ylabel("Charge-off rate")
    right.set_title("Realized net return of the approved book", pad=10)
    right.set_ylabel("Net cash return on principal")
    for ax in (left, right):
        ax.set_xlabel("Approval rate (safest loans first)")
        _percent(ax.xaxis)
        _percent(ax.yaxis, 1 if ax is right else 0)
    left.legend(loc="lower right", fontsize=8.5)
    _finish(fig, "Approval strategy on 2014 loans (dashed: after pricing)", path)


def scorecard(bands, points_scored, path):
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.4))
    x = np.arange(len(bands))
    left.bar(x, bands["bad_rate"], color=COLORS["scorecard"], width=0.72, zorder=3)
    for i, (rate, share) in enumerate(zip(bands["bad_rate"], bands["share"])):
        left.text(i, rate, f"{rate:.0%}", ha="center", va="bottom", fontsize=8, color=INK)
        left.text(i, 0.004, f"{share:.0%}", ha="center", va="bottom", fontsize=7, color="white")
    left.set_xticks(x, bands["score_band"], rotation=45, ha="right")
    left.set_title("Charge-off rate by score band (white: share of loans)", pad=10)
    left.set_xlabel("Scorecard points")
    _percent(left.yaxis)
    left.grid(axis="x", visible=False)

    bins = np.arange(
        points_scored["scorecard_points"].min() - 2.5, points_scored["scorecard_points"].max() + 5, 5
    )
    for flag, name, color in ((0, "Fully paid", NEUTRAL), (1, "Charged off", COLORS["scorecard"])):
        s = points_scored.loc[points_scored["default_flag"] == flag, "scorecard_points"]
        right.hist(s, bins=bins, density=True, histtype="step", lw=2, color=color, label=name)
    right.set_title("Score distribution", pad=10)
    right.set_xlabel("Scorecard points")
    right.set_yticks([])
    right.legend(loc="upper left")
    right.grid(axis="y", visible=False)
    _finish(fig, "Application scorecard on the 2014 out-of-time test", path)


def stability(csi, psi, path):
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.6), gridspec_kw={"width_ratios": [1.5, 1]})
    t = csi[csi["compared_to"] == "test"].sort_values("csi")
    colors = [STATUS[s] for s in t["status"]]
    left.barh([label(v) for v in t["variable"]], t["csi"], color=colors, height=0.62, zorder=3)
    for y, (value, state) in enumerate(zip(t["csi"], t["status"])):
        if state != "stable":
            left.text(value + 0.004, y, f"{value:.2f} {state}", va="center", fontsize=8.5, color=INK)
    for v in (0.10, 0.25):
        left.axvline(v, color=MUTED, lw=1, ls=":")
    left.set_title("Characteristic stability, 2011-12 vs 2014", pad=10)
    left.set_xlabel("CSI (dotted lines: 0.10 monitor, 0.25 significant)")
    left.tick_params(axis="y", length=0, labelcolor=INK)
    left.grid(axis="y", visible=False)

    order = ["enhanced", "independent", "scorecard", "benchmark"]
    models = [m for m in order if m in set(psi["model"])]
    width = 0.38
    for j, split in enumerate(("validation", "test")):
        values = [psi[(psi["model"] == m) & (psi["compared_to"] == split)]["psi"].iloc[0] for m in models]
        positions = np.arange(len(models)) + (j - 0.5) * width
        right.bar(
            positions,
            values,
            width=width * 0.92,
            color=[COLORS[m] for m in models],
            alpha=0.5 if split == "validation" else 1,
            zorder=3,
        )
        for xpos, value in zip(positions, values):
            right.text(
                xpos,
                value,
                "2013" if split == "validation" else "2014",
                ha="center",
                va="bottom",
                fontsize=7.5,
                color=MUTED,
            )
    right.axhline(0.10, color=MUTED, lw=1, ls=":")
    right.set_xticks(
        np.arange(len(models)), [MODEL_LABELS[m].replace(" ", "\n", 1) for m in models], fontsize=8.5
    )
    right.set_title("Score PSI vs 2011-12 (light: 2013, solid: 2014)", pad=10)
    right.grid(axis="x", visible=False)
    _finish(fig, "Population stability", path)


def calibration_drift(table, path):
    t = table.sort_values("quarter")
    x = np.arange(len(t))
    fig, ax = plt.subplots(figsize=(11, 4.2))
    ax.plot(x, t["observed_rate"], "-o", color=NEUTRAL, lw=2, ms=4, mec="white", label="Observed")
    for name in ("enhanced", "independent"):
        ax.plot(
            x,
            t[f"{name}_pd_calibrated"],
            "--",
            color=COLORS[name],
            lw=1.8,
            label=f"{MODEL_LABELS[name]}, calibrated on 2013",
        )
    ax.set_ylim(0.06, 0.17)
    start = 0
    for split, size in t.groupby("split", sort=False).size().items():
        if split == "validation":
            ax.axvspan(start - 0.5, start + size - 0.5, color="#f3f3f3", zorder=0)
        ax.text(start + size / 2 - 0.5, 0.163, split.capitalize(), ha="center", color=MUTED, fontsize=9)
        start += size
    ax.set_xticks(x, t["quarter"], rotation=45, ha="right", fontsize=8.5)
    _percent(ax.yaxis)
    ax.set_ylabel("Charge-off rate")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="lower right")
    _finish(fig, "Default rates drift between vintages: predicted vs observed by issue quarter", path)


def permutation_importance(tables, path):
    fig, axes = plt.subplots(1, len(tables), figsize=(11, 4.8), sharex=True)
    for ax, (name, t) in zip(np.atleast_1d(axes), tables.items()):
        t = t.sort_values("importance").tail(10)
        ax.barh(
            [label(f) for f in t["feature"]],
            t["importance"],
            xerr=t["std"],
            color=COLORS[name],
            height=0.62,
            error_kw={"ecolor": MUTED, "lw": 1},
            zorder=3,
        )
        ax.set_title(MODEL_LABELS[name], pad=10)
        ax.set_xlabel("Mean drop in ROC-AUC when the field is shuffled")
        ax.tick_params(axis="y", length=0, labelcolor=INK)
        ax.grid(axis="y", visible=False)
    _finish(fig, "Permutation importance on the 2013 validation sample", path)


def shap_summary(values, inputs, path, top=10):
    """Mean |SHAP| for every input, and a beeswarm of the top numeric inputs."""
    order = values.abs().mean().sort_values(ascending=False)
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 5), gridspec_kw={"width_ratios": [1, 1.3]})
    bars = order.head(top)[::-1]
    left.barh([label(f) for f in bars.index], bars.values, color=COLORS["enhanced"], height=0.62, zorder=3)
    left.set_title("Mean |SHAP| (log-odds)", pad=10)
    left.tick_params(axis="y", length=0, labelcolor=INK)
    left.grid(axis="y", visible=False)

    numeric = [f for f in order.index if f in inputs and np.issubdtype(inputs[f].dtype, np.number)][:8][::-1]
    rng = np.random.default_rng(0)
    cmap = matplotlib.colormaps["coolwarm"]
    for i, f in enumerate(numeric):
        x = values[f].to_numpy()
        rank = inputs[f].rank(pct=True).to_numpy()
        jitter = rng.uniform(-0.32, 0.32, len(x))
        right.scatter(
            x, i + jitter, c=cmap(np.nan_to_num(rank, nan=0.5)), s=3, alpha=0.6, linewidths=0, rasterized=True
        )
    right.axvline(0, color=MUTED, lw=1)
    right.set_yticks(range(len(numeric)), [label(f) for f in numeric])
    right.tick_params(axis="y", length=0, labelcolor=INK)
    right.set_title("Effect on predicted risk (blue: low value, red: high)", pad=10)
    right.set_xlabel("SHAP value (log-odds of charge-off)")
    right.grid(axis="y", visible=False)
    _finish(fig, "TreeSHAP explanations of Enhanced XGBoost, 2014 sample", path)
