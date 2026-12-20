# test_regression.py
import numpy as np
import pandas as pd
import pytest

from stat_workbench.engines.regression import (
    RegressionError, fit_linear_regression, fit_logistic_regression,
)


def test_simple_linear_regression_recovers_known_line():
    x = np.arange(1, 21, dtype=float)
    frame = pd.DataFrame({"X": x, "Y": 2 + 3 * x})
    result = fit_linear_regression(frame, "Y", ["X"])
    assert result.metrics["R-squared"] == pytest.approx(1.0, abs=1e-10)
    assert result.coefficients.loc["const", "Coefficient"] == pytest.approx(2.0, abs=1e-10)
    assert result.coefficients.loc["X", "Coefficient"] == pytest.approx(3.0, abs=1e-10)


def test_multiple_linear_regression_recovers_known_coefficients():
    rng = np.random.default_rng(42)
    x1 = rng.normal(size=100)
    x2 = rng.normal(size=100)
    y = 4.0 + 1.5 * x1 - 2.2 * x2
    frame = pd.DataFrame({"A": x1, "B": x2, "Y": y})
    result = fit_linear_regression(frame, "Y", ["A", "B"])
    assert result.coefficients.loc["A", "Coefficient"] == pytest.approx(1.5, abs=1e-9)
    assert result.coefficients.loc["B", "Coefficient"] == pytest.approx(-2.2, abs=1e-9)


def test_linear_regression_requires_predictor():
    frame = pd.DataFrame({"X": [1, 2, 3], "Y": [2, 4, 6]})
    with pytest.raises(RegressionError, match="at least one"):
        fit_linear_regression(frame, "Y", [])


def test_logistic_regression_runs_and_reports_odds_ratios():
    rng = np.random.default_rng(19)
    x = rng.normal(size=800)
    probability = 1 / (1 + np.exp(-(-0.3 + 1.1 * x)))
    y = rng.binomial(1, probability)
    frame = pd.DataFrame({"StudyHours": x, "Pass": y})
    result = fit_logistic_regression(frame, "Pass", ["StudyHours"])
    assert result.model_type == "Binary logistic regression"
    assert "Odds ratio" in result.coefficients.columns
    assert result.nobs == 800
    assert 0 <= result.metrics["Accuracy (threshold 0.50)"] <= 1


def test_logistic_requires_two_classes():
    frame = pd.DataFrame({"X": np.arange(10), "Y": np.ones(10)})
    with pytest.raises(RegressionError, match="exactly two"):
        fit_logistic_regression(frame, "Y", ["X"])
