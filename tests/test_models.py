"""Pipelines, calibration, reproducibility and saved bundles."""

import numpy as np
import pytest

from credit_risk import models
from credit_risk.features import FEATURE_SETS, model_inputs


def test_both_algorithms_fit_and_predict_probabilities(splits):
    train = splits["train"]
    for algorithm in ("logistic", "xgboost"):
        pipe = models.build_pipeline(algorithm, FEATURE_SETS["enhanced"])
        pipe.fit(model_inputs(train, FEATURE_SETS["enhanced"]), train["default_flag"])
        p = pipe.predict_proba(model_inputs(splits["test"], FEATURE_SETS["enhanced"]))[:, 1]
        assert ((p > 0) & (p < 1)).all()


def test_unknown_algorithm_is_rejected():
    with pytest.raises(ValueError):
        models.build_pipeline("random_forest", FEATURE_SETS["independent"])


def test_platt_calibration_repairs_a_biased_score():
    rng = np.random.default_rng(0)
    true = rng.uniform(0.02, 0.4, 50_000)
    y = (rng.random(len(true)) < true).astype(int)
    biased = true / 2  # ranks correctly, but predicts half the risk
    calibrator = models.fit_calibrator(biased, y)
    calibrated = models.calibrate(calibrator, biased)
    assert calibrated.mean() == pytest.approx(y.mean(), abs=0.003)
    assert (np.argsort(calibrated) == np.argsort(biased)).all()


def test_training_is_reproducible(splits):
    spec = models.FINAL_MODELS["enhanced"]
    first = models.train_model(spec, splits["train"], splits["validation"])
    second = models.train_model(spec, splits["train"], splits["validation"])
    np.testing.assert_array_equal(
        models.predict(first, splits["test"])[0], models.predict(second, splits["test"])[0]
    )


def test_bundle_round_trip(tmp_path, splits):
    bundle = models.train_model(models.FINAL_MODELS["independent"], splits["train"], splits["validation"])
    models.save_bundle(bundle, tmp_path)
    loaded = models.load_bundle("independent", tmp_path)
    np.testing.assert_allclose(
        models.predict(loaded, splits["test"])[1], models.predict(bundle, splits["test"])[1]
    )
    with pytest.raises(FileNotFoundError):
        models.load_bundle("enhanced", tmp_path)
