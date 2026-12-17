"""Population and characteristic stability: has the applicant mix drifted since training?

PSI = sum over bins of (actual share - expected share) x ln(actual share / expected share).
Conventional reading: below 0.10 stable, 0.10 to 0.25 worth monitoring, above 0.25 a
significant shift that calls for review.
"""

import numpy as np
import pandas as pd

from .features import engineer_features

FLOOR = 1e-4  # share used for empty bins so the log stays finite


def psi_from_shares(expected, actual):
    expected = np.clip(np.asarray(expected, dtype=float), FLOOR, None)
    actual = np.clip(np.asarray(actual, dtype=float), FLOOR, None)
    return float(np.sum((actual - expected) * np.log(actual / expected)))


def shares(groups, n_groups):
    counts = np.bincount(np.asarray(groups), minlength=n_groups)
    return counts / counts.sum()


def psi(expected_values, actual_values, bins=10):
    """PSI of a continuous score, with bins at the deciles of the expected sample."""
    expected_values = np.asarray(expected_values, dtype=float)
    actual_values = np.asarray(actual_values, dtype=float)
    edges = np.unique(np.quantile(expected_values, np.linspace(0, 1, bins + 1))[1:-1])
    e = shares(np.searchsorted(edges, expected_values, side="right"), len(edges) + 1)
    a = shares(np.searchsorted(edges, actual_values, side="right"), len(edges) + 1)
    return psi_from_shares(e, a)


def status(value):
    if value < 0.10:
        return "stable"
    if value < 0.25:
        return "monitor"
    return "significant shift"


def score_stability(scored, columns, reference="train"):
    """PSI of each model score from the training vintage to every later vintage."""
    base = scored[scored["split"] == reference]
    rows = []
    for split in ("validation", "test"):
        later = scored[scored["split"] == split]
        for model, column in columns.items():
            value = psi(base[column], later[column])
            rows.append({"model": model, "compared_to": split, "psi": value, "status": status(value)})
    return pd.DataFrame(rows)


def characteristic_stability(scorecard, splits, reference="train"):
    """Characteristic stability index (CSI) of every scorecard input, using its bins."""
    frames = {name: engineer_features(df) for name, df in splits.items()}
    rows = []
    for variable, characteristic in scorecard.characteristics.items():
        n_bins = len(characteristic.woe) + 2  # plus missing and unseen

        def bin_shares(df, c=characteristic, n=n_bins):
            index = c.bin_index(df[c.variable])
            return shares(np.where(index < 0, n + index, index), n)

        base = bin_shares(frames[reference])
        for split in ("validation", "test"):
            value = psi_from_shares(base, bin_shares(frames[split]))
            rows.append(
                {
                    "variable": variable,
                    "selected": variable in scorecard.selected,
                    "compared_to": split,
                    "csi": value,
                    "status": status(value),
                }
            )
    return pd.DataFrame(rows)
