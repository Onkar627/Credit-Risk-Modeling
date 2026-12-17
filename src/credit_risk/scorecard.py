"""Points-based application scorecard.

The classic retail credit approach: bin each characteristic so that risk moves
in one direction across bins, replace values with their weight of evidence
(WoE), keep characteristics with enough information value (IV), fit a logistic
regression, and scale the result to points.

    score = offset + factor x ln(odds of good),  factor = PDO / ln 2

With the defaults, 600 points means 50:1 odds of repaying and every 20 points
doubles the odds.
"""

import json
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from .features import engineer_features

# Application data only: the scorecard must work before a loan is priced.
CANDIDATES = [
    "fico_range_low",
    "annual_inc",
    "loan_to_income",
    "loan_amnt",
    "dti",
    "revol_util",
    "revol_bal",
    "inq_last_6mths",
    "delinq_2yrs",
    "pub_rec",
    "open_acc",
    "total_acc",
    "emp_length",
    "home_ownership",
    "purpose",
]
CATEGORICAL = {"emp_length", "home_ownership", "purpose"}

SMOOTHING = 0.5  # added to good and bad counts so empty cells do not give infinite WoE


def woe_iv(goods, bads):
    """Weight of evidence and information value contribution of each bin.

    WoE = ln(share of all goods / share of all bads). Positive WoE marks a bin
    that is safer than average.
    """
    goods = np.asarray(goods, dtype=float) + SMOOTHING
    bads = np.asarray(bads, dtype=float) + SMOOTHING
    dist_good, dist_bad = goods / goods.sum(), bads / bads.sum()
    woe = np.log(dist_good / dist_bad)
    return woe, (dist_good - dist_bad) * woe


def iv_strength(iv):
    """Conventional reading of information value."""
    if iv < 0.02:
        return "not predictive"
    if iv < 0.1:
        return "weak"
    if iv < 0.3:
        return "medium"
    return "strong"


def _bin_counts(groups, y, n_bins):
    counts = np.bincount(groups, minlength=n_bins).astype(float)
    bads = np.bincount(groups, weights=y, minlength=n_bins)
    return counts, bads


def _merge_adjacent(counts, bads, i):
    """Merge bin i with bin i + 1."""
    counts = np.concatenate([counts[:i], [counts[i] + counts[i + 1]], counts[i + 2 :]])
    bads = np.concatenate([bads[:i], [bads[i] + bads[i + 1]], bads[i + 2 :]])
    return counts, bads


def merge_bins(counts, bads, direction=0, min_share=0.05, max_bins=8):
    """Merge adjacent bins until risk is monotonic, bins are large enough and few enough.

    Returns, for each original bin, the index of the merged bin it belongs to.
    `direction` is +1 if risk should rise across bins, -1 if it should fall and
    0 if bins are already ordered by risk (categorical levels).
    """
    members = [[i] for i in range(len(counts))]
    counts, bads = np.asarray(counts, dtype=float), np.asarray(bads, dtype=float)

    def merge(i):
        nonlocal counts, bads
        counts, bads = _merge_adjacent(counts, bads, i)
        members[i : i + 2] = [members[i] + members[i + 1]]

    # 1. Pool adjacent bins that break the risk trend.
    if direction:
        while True:
            rates = bads / counts
            breaks = np.flatnonzero(np.diff(rates) * direction < 0)
            if not len(breaks):
                break
            merge(int(breaks[0]))
    # 2. Fold bins with too few loans into the neighbour with the closest risk.
    total = counts.sum()
    while len(counts) > 1 and (counts / total).min() < min_share:
        i = int(np.argmin(counts))
        rates = bads / counts
        if i == 0:
            merge(0)
        elif i == len(counts) - 1 or abs(rates[i] - rates[i - 1]) <= abs(rates[i] - rates[i + 1]):
            merge(i - 1)
        else:
            merge(i)
    # 3. Merge the most similar neighbours until there are at most max_bins bins.
    while len(counts) > max_bins:
        merge(int(np.argmin(np.abs(np.diff(bads / counts)))))

    assignment = np.empty(sum(len(m) for m in members), dtype=int)
    for new, old in enumerate(members):
        assignment[old] = new
    return assignment


def _format_number(value):
    if abs(value) >= 1000:
        return f"{value:,.0f}"
    if float(value).is_integer():
        return f"{value:.0f}"
    return f"{value:.2f}".rstrip("0").rstrip(".")


@dataclass
class Characteristic:
    """Binning and WoE for one input. Numeric bins are right-closed intervals."""

    variable: str
    kind: str
    edges: list
    groups: dict
    labels: list
    woe: list
    missing_woe: float
    missing_label: str
    table: pd.DataFrame

    @classmethod
    def fit(cls, values, y, min_share=0.05, max_bins=8, initial_bins=20):
        y = np.asarray(y, dtype=float)
        if values.name in CATEGORICAL:
            return cls._fit_categorical(values, y, min_share, max_bins)
        return cls._fit_numeric(values, y, min_share, max_bins, initial_bins)

    @classmethod
    def _fit_numeric(cls, values, y, min_share, max_bins, initial_bins):
        x = values.to_numpy(dtype=float)
        present = ~np.isnan(x)
        xp, yp = x[present], y[present]
        # Start from quantile cut points taken from observed values, so no bin is empty.
        quantiles = np.linspace(0, 1, initial_bins + 1)[1:-1]
        edges = np.unique(np.quantile(xp, quantiles, method="inverted_cdf"))
        edges = edges[edges < xp.max()]
        groups = np.searchsorted(edges, xp, side="left")
        counts, bads = _bin_counts(groups, yp, len(edges) + 1)
        trend = np.corrcoef(pd.Series(xp).rank().to_numpy(), yp)[0, 1]
        assignment = merge_bins(counts, bads, 1 if trend >= 0 else -1, min_share, max_bins)
        # A cut point survives where the bins on either side were not merged together.
        edges = [float(e) for e, a, b in zip(edges, assignment[:-1], assignment[1:]) if a != b]
        groups = np.searchsorted(edges, xp, side="left")
        counts, bads = _bin_counts(groups, yp, len(edges) + 1)
        return cls._finish(
            values.name,
            "numeric",
            edges,
            {},
            cls._interval_labels(edges),
            counts,
            bads,
            missing=int((~present).sum()),
            missing_bads=float(y[~present].sum()),
            min_share=min_share,
            total=len(y),
        )

    @classmethod
    def _fit_categorical(cls, values, y, min_share, max_bins):
        levels = values.astype(object).where(values.notna(), "Missing")
        stats = pd.DataFrame({"level": levels, "bad": y}).groupby("level")["bad"].agg(["size", "sum"])
        stats = stats.assign(rate=stats["sum"] / stats["size"]).sort_values("rate")
        # Levels are ordered by risk, so only neighbouring levels are ever grouped.
        assignment = merge_bins(stats["size"].to_numpy(), stats["sum"].to_numpy(), 0, min_share, max_bins)
        n_bins = int(assignment.max()) + 1
        groups = {str(level): int(a) for level, a in zip(stats.index, assignment)}
        labels = [
            ", ".join(str(lv) for lv, a in zip(stats.index, assignment) if a == b) for b in range(n_bins)
        ]
        counts = np.bincount(assignment, weights=stats["size"].to_numpy(), minlength=n_bins)
        bads = np.bincount(assignment, weights=stats["sum"].to_numpy(), minlength=n_bins)
        return cls._finish(
            values.name,
            "categorical",
            [],
            groups,
            labels,
            counts,
            bads,
            missing=0,
            missing_bads=0.0,
            min_share=min_share,
            total=len(y),
        )

    @staticmethod
    def _interval_labels(edges):
        if not edges:
            return ["All values"]
        fmt = [_format_number(e) for e in edges]
        middle = [f"({a}, {b}]" for a, b in zip(fmt[:-1], fmt[1:])]
        return [f"<= {fmt[0]}", *middle, f"> {fmt[-1]}"]

    @classmethod
    def _finish(
        cls, variable, kind, edges, groups, labels, counts, bads, missing, missing_bads, min_share, total
    ):
        counts, bads = list(counts), list(bads)
        labels = list(labels)
        has_missing_bin = missing > 0 and missing / total >= min_share
        if has_missing_bin:
            counts.append(missing)
            bads.append(missing_bads)
            labels.append("Missing")
        counts, bads = np.array(counts), np.array(bads)
        woe, iv = woe_iv(counts - bads, bads)
        missing_woe = float(woe[-1]) if has_missing_bin else 0.0
        if has_missing_bin:
            woe = woe[:-1]
        table = pd.DataFrame(
            {
                "variable": variable,
                "bin": labels,
                "loans": counts.astype(int),
                "share": counts / total,
                "bad_rate": bads / counts,
                "woe": np.append(woe, missing_woe) if has_missing_bin else woe,
                "iv": iv,
            }
        )
        if missing and not has_missing_bin:
            table.loc[len(table)] = [
                variable,
                "Missing (too few, neutral)",
                int(missing),
                missing / total,
                missing_bads / missing,
                0.0,
                0.0,
            ]
        missing_label = "Missing" if has_missing_bin else "Missing (too few, neutral)"
        return cls(
            variable, kind, edges, groups, labels, [float(w) for w in woe], missing_woe, missing_label, table
        )

    @property
    def iv(self):
        return float(self.table["iv"].sum())

    def bin_index(self, values):
        """Bin number of each value; -1 for missing, -2 for a category not seen in training."""
        if self.kind == "numeric":
            x = pd.Series(values).to_numpy(dtype=float)
            out = np.searchsorted(np.asarray(self.edges, dtype=float), x, side="left")
            return np.where(np.isnan(x), -1, out)
        levels = pd.Series(values).astype(object).where(pd.Series(values).notna(), "Missing")
        return levels.map(self.groups).fillna(-2).astype(int).to_numpy()

    def transform(self, values):
        """Replace values by their WoE. Missing or unseen values get the missing WoE or 0."""
        index = self.bin_index(values)
        woe = np.asarray(self.woe)[np.clip(index, 0, None)]
        woe = np.where(index == -1, self.missing_woe, woe)
        return np.where(index == -2, 0.0, woe)

    def to_dict(self):
        return {
            "variable": self.variable,
            "kind": self.kind,
            "edges": self.edges,
            "groups": self.groups,
            "labels": self.labels,
            "woe": self.woe,
            "missing_woe": self.missing_woe,
            "missing_label": self.missing_label,
        }


class Scorecard:
    def __init__(self, pdo=20, base_score=600, base_odds=50, min_iv=0.02, min_share=0.05, max_bins=8):
        self.pdo, self.base_score, self.base_odds = pdo, base_score, base_odds
        self.min_iv, self.min_share, self.max_bins = min_iv, min_share, max_bins
        self.factor = pdo / np.log(2)
        self.offset = base_score - self.factor * np.log(base_odds)

    def fit(self, df, candidates=CANDIDATES):
        """Bin every candidate, keep informative ones with the expected sign, scale to points."""
        X = engineer_features(df)
        y = df["default_flag"].to_numpy()
        self.characteristics = {
            v: Characteristic.fit(X[v], y, self.min_share, self.max_bins) for v in candidates
        }
        self.information_value = pd.DataFrame(
            [
                {"variable": v, "iv": c.iv, "strength": iv_strength(c.iv), "bins": len(c.woe)}
                for v, c in self.characteristics.items()
            ]
        ).sort_values("iv", ascending=False, ignore_index=True)
        selected = [
            v for v in self.information_value["variable"] if self.characteristics[v].iv >= self.min_iv
        ]
        # With WoE inputs every coefficient should be negative (higher WoE, lower risk).
        # A positive one signals collinearity, so drop that characteristic and refit.
        while True:
            woe = self._woe_matrix(X, selected)
            fit = LogisticRegression(alpha=1e-6, max_iter=2000).fit(woe, y)
            wrong = [v for v, b in zip(selected, fit.coef_[0]) if b >= 0]
            if not wrong:
                break
            selected = [v for v in selected if v != wrong[0]]
        self.selected, self.intercept = selected, float(fit.intercept_[0])
        self.coefficients = dict(zip(selected, map(float, fit.coef_[0])))
        self.information_value["selected"] = self.information_value["variable"].isin(selected)
        self.information_value["coefficient"] = self.information_value["variable"].map(self.coefficients)
        return self

    def _woe_matrix(self, X, variables):
        return np.column_stack([self.characteristics[v].transform(X[v]) for v in variables])

    def _points(self, woe, coefficient):
        share = (self.offset - self.factor * self.intercept) / len(self.selected)
        return np.round(-self.factor * coefficient * np.asarray(woe) + share)

    def points_table(self):
        rows = []
        for v in self.selected:
            c, b = self.characteristics[v], self.coefficients[v]
            t = c.table.copy()
            t["points"] = self._points(t["woe"], b).astype(int)
            rows.append(t)
        return pd.concat(rows, ignore_index=True)

    def score(self, df):
        """Total points per loan. Higher scores mean lower risk."""
        X = engineer_features(df)
        total = np.zeros(len(X))
        for v in self.selected:
            total += self._points(self.characteristics[v].transform(X[v]), self.coefficients[v])
        return total

    def probability(self, df):
        """Probability of charge-off implied by the score."""
        return 1 / (1 + np.exp((self.score(df) - self.offset) / self.factor))

    def to_dict(self):
        return {
            "scaling": {
                "pdo": self.pdo,
                "base_score": self.base_score,
                "base_odds": self.base_odds,
                "factor": self.factor,
                "offset": self.offset,
            },
            "intercept": self.intercept,
            "coefficients": self.coefficients,
            "characteristics": {v: self.characteristics[v].to_dict() for v in self.selected},
        }

    def save(self, path):
        path.write_text(json.dumps(self.to_dict(), indent=2) + "\n")

    @classmethod
    def load(cls, path):
        """Rebuild a fitted scorecard from `save` output (training tables are not kept)."""
        spec = json.loads(path.read_text())
        s = spec["scaling"]
        card = cls(pdo=s["pdo"], base_score=s["base_score"], base_odds=s["base_odds"])
        card.intercept, card.coefficients = spec["intercept"], spec["coefficients"]
        card.selected = list(spec["coefficients"])
        card.characteristics = {
            v: Characteristic(table=None, **c) for v, c in spec["characteristics"].items()
        }
        return card


def score_bands(scored, width=10, min_share=0.03):
    """Bad rate and cumulative capture by score band, lowest scores first.

    Bands are `width` points wide; sparse bands at either end are folded inward
    until each holds at least `min_share` of loans.
    """
    points = scored["scorecard_points"].to_numpy()
    edges = list(np.arange(np.floor(points.min() / width) * width, points.max() + width, width))
    share = lambda lo, hi: np.mean((points >= lo) & (points < hi))  # noqa: E731
    while len(edges) > 3 and share(-np.inf, edges[1]) < min_share:
        edges.pop(1)
    while len(edges) > 3 and share(edges[-2], np.inf) < min_share:
        edges.pop(-2)
    edges[0], edges[-1] = -np.inf, np.inf
    band = pd.cut(scored["scorecard_points"], edges, right=False)
    table = scored.groupby(band, observed=True)["default_flag"].agg(loans="size", charged_off="sum")
    table["bad_rate"] = table["charged_off"] / table["loans"]
    table["share"] = table["loans"] / table["loans"].sum()
    table["cumulative_bad_share"] = table["charged_off"].cumsum() / table["charged_off"].sum()
    table.index = [_band_label(iv) for iv in table.index]
    return table.rename_axis("score_band").reset_index()


def _band_label(interval):
    if np.isinf(interval.left):
        return f"< {interval.right:.0f}"
    if np.isinf(interval.right):
        return f">= {interval.left:.0f}"
    return f"{interval.left:.0f}-{interval.right - 1:.0f}"
