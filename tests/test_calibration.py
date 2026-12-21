"""Unit tests for probability calibration and cost-based threshold optimization."""

import numpy as np
import pytest

from src.generate_data import generate_employee_data
from src.preprocessing import build_preprocessor, clean_data, split_features_target, split_train_test
from src.train_model import calibrate_model, optimize_cost_threshold
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline


def test_optimize_cost_threshold_lowers_threshold_when_fn_cost_dominates():
    y_true = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    probs = np.array([0.1, 0.2, 0.35, 0.45, 0.38, 0.42, 0.7, 0.9])
    res_high_fn = optimize_cost_threshold(y_true, probs, fn_cost=100_000, fp_cost=10_000)
    res_high_fp = optimize_cost_threshold(y_true, probs, fn_cost=10_000, fp_cost=100_000)
    assert 0.05 <= res_high_fn["optimal_threshold"] <= 0.95
    assert res_high_fn["optimal_threshold"] <= res_high_fp["optimal_threshold"]


def test_calibrate_model_improves_probability_bounds():
    raw_df = generate_employee_data(n_rows=400, seed=42)
    X, y = split_features_target(clean_data(raw_df))
    X_train, X_test, y_train, _ = split_train_test(X, y)
    pipe = Pipeline([
        ("preprocess", build_preprocessor()),
        ("model", LogisticRegression(max_iter=1000, class_weight="balanced")),
    ]).fit(X_train, y_train)
    calibrated = calibrate_model(pipe, X_train, y_train, method="sigmoid", cv_folds=3)
    probs = calibrated.predict_proba(X_test)[:, 1]
    assert np.all((probs >= 0.0) & (probs <= 1.0))
    assert probs.mean() == pytest.approx(y_train.mean(), abs=0.10)
