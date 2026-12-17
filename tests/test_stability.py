"""Population and characteristic stability."""

import numpy as np
import pytest

from credit_risk import stability
from credit_risk.scorecard import Scorecard


def test_psi_of_known_shares():
    expected = 0.1 * np.log(1.2) + 0.1 * np.log(1 / 0.8)
    assert stability.psi_from_shares([0.5, 0.5], [0.6, 0.4]) == pytest.approx(expected)


def test_psi_is_near_zero_for_the_same_population_and_grows_with_shift():
    rng = np.random.default_rng(0)
    base = rng.normal(0, 1, 50_000)
    assert stability.psi(base, rng.normal(0, 1, 50_000)) < 0.01
    assert stability.psi(base, rng.normal(0.5, 1, 50_000)) > 0.1


@pytest.mark.parametrize(
    ("value", "status"), [(0.05, "stable"), (0.15, "monitor"), (0.4, "significant shift")]
)
def test_status_thresholds(value, status):
    assert stability.status(value) == status


def test_characteristic_stability_covers_every_variable(splits):
    card = Scorecard().fit(splits["train"])
    csi = stability.characteristic_stability(card, splits)
    assert set(csi["variable"]) == set(card.characteristics)
    assert set(csi["compared_to"]) == {"validation", "test"}
    assert (csi["csi"] >= 0).all()
