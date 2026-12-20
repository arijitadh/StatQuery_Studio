# regression.py
"""Deterministic regression calculations for the pilot."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tools.sm_exceptions import PerfectSeparationError


class RegressionError(ValueError):
    """Raised for invalid regression specifications or failed estimation."""


@dataclass
class RegressionResult:
    model_type: str
    dependent: str
    predictors: list[str]
    nobs: int
    coefficients: pd.DataFrame
    metrics: dict[str, float]
    summary_text: str
    fitted: np.ndarray
    actual: np.ndarray
    chart_x: np.ndarray | None = None
    chart_y: np.ndarray | None = None
    encoded_labels: tuple[str, str] | None = None
    warnings: list[str] | None = None


def _prepare(frame: pd.DataFrame, dependent: str, predictors: list[str]) -> tuple[pd.Series, pd.DataFrame, pd.DataFrame, list[str]]:
    if frame is None or frame.empty:
        raise RegressionError("Load a dataset before fitting a model.")
    if not dependent or dependent not in frame.columns:
        raise RegressionError("Select a valid dependent variable.")
    if not predictors:
        raise RegressionError("Select at least one independent variable.")
    if dependent in predictors:
        raise RegressionError("The dependent variable cannot also be an independent variable.")
    missing_columns = [name for name in predictors if name not in frame.columns]
    if missing_columns:
        raise RegressionError(f"Unknown predictor column(s): {', '.join(missing_columns)}")

    selected = frame[[dependent, *predictors]].copy()
    for column in selected.columns:
        selected[column] = pd.to_numeric(selected[column], errors="coerce")
    before = len(selected)
    selected = selected.replace([np.inf, -np.inf], np.nan).dropna()
    dropped = before - len(selected)
    if selected.empty:
        raise RegressionError("No complete numeric observations remain for the selected variables.")
    if selected[predictors].nunique().min() <= 1:
        constant = [column for column in predictors if selected[column].nunique() <= 1]
        raise RegressionError(f"Predictor(s) have no variation: {', '.join(constant)}")
    y = selected[dependent]
    X = selected[predictors]
    warnings = []
    if dropped:
        warnings.append(f"{dropped} row(s) with missing or non-numeric selected values were excluded from this model only.")
    if len(selected) <= len(predictors) + 1:
        raise RegressionError("Insufficient complete observations. Provide more rows than predictors plus the intercept.")
    return y, X, selected, warnings


def fit_linear_regression(frame: pd.DataFrame, dependent: str, predictors: list[str], include_intercept: bool = True) -> RegressionResult:
    """Fit ordinary least squares using one or more numeric predictors."""
    y, X, selected, warnings = _prepare(frame, dependent, predictors)
    design = sm.add_constant(X, has_constant="add") if include_intercept else X
    try:
        fitted_model = sm.OLS(y, design).fit()
    except Exception as exc:
        raise RegressionError(f"OLS estimation failed: {exc}") from exc

    if not np.isfinite(np.asarray(fitted_model.params, dtype=float)).all():
        raise RegressionError("The model produced non-finite coefficients. Check for collinearity or insufficient data.")
    coeff = pd.DataFrame({
        "Coefficient": fitted_model.params,
        "Std. Error": fitted_model.bse,
        "t statistic": fitted_model.tvalues,
        "p-value": fitted_model.pvalues,
    })
    metrics = {
        "R-squared": float(fitted_model.rsquared),
        "Adjusted R-squared": float(fitted_model.rsquared_adj),
        "F-statistic": float(fitted_model.fvalue) if pd.notna(fitted_model.fvalue) else math.nan,
        "F-test p-value": float(fitted_model.f_pvalue) if pd.notna(fitted_model.f_pvalue) else math.nan,
        "AIC": float(fitted_model.aic),
        "BIC": float(fitted_model.bic),
    }
    if len(predictors) > 1:
        corr = X.corr().abs()
        upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
        high_pairs = [(col, row, float(upper.loc[row, col])) for col in upper.columns for row in upper.index if pd.notna(upper.loc[row, col]) and upper.loc[row, col] >= 0.9]
        if high_pairs:
            warnings.append("Some predictors are highly correlated (absolute pairwise correlation ≥ 0.90); investigate multicollinearity.")
    if len(selected) < 30:
        warnings.append("Small sample: coefficient estimates and diagnostic tests may be unstable.")
    if not include_intercept:
        warnings.append("The model was fitted without an intercept. R-squared interpretation differs from the usual intercept model.")

    return RegressionResult(
        model_type="OLS", dependent=dependent, predictors=list(predictors), nobs=len(selected),
        coefficients=coeff, metrics=metrics, summary_text=fitted_model.summary().as_text(),
        fitted=np.asarray(fitted_model.fittedvalues), actual=np.asarray(y),
        chart_x=np.asarray(X[predictors[0]]) if len(predictors) == 1 else None,
        chart_y=np.asarray(fitted_model.fittedvalues) if len(predictors) == 1 else None,
        warnings=warnings,
    )


def fit_logistic_regression(frame: pd.DataFrame, dependent: str, predictors: list[str], include_intercept: bool = True) -> RegressionResult:
    """Fit binary logistic regression using statsmodels Logit.

    For a dependent variable with two distinct values, the sorted lower value
    is encoded as 0 and the higher value as 1. The mapping is returned.
    """
    if not include_intercept:
        # Logistic regression without an intercept is supported, but should be explicit.
        pass
    if frame is None or dependent not in frame.columns:
        raise RegressionError("Select a valid binary dependent variable.")
    if not predictors:
        raise RegressionError("Select at least one independent variable.")
    if dependent in predictors:
        raise RegressionError("The dependent variable cannot also be an independent variable.")
    subset = frame[[dependent, *predictors]].copy()
    y_raw = subset[dependent]
    category_values = y_raw.dropna().unique().tolist()
    try:
        categories = sorted(category_values)
    except TypeError:
        categories = sorted(category_values, key=lambda value: str(value))
    if len(categories) != 2:
        raise RegressionError(f"Logistic regression requires exactly two outcome classes; found {len(categories)}.")
    mapping = {categories[0]: 0, categories[1]: 1}
    subset[dependent] = y_raw.map(mapping)
    for column in predictors:
        subset[column] = pd.to_numeric(subset[column], errors="coerce")
    before = len(subset)
    subset = subset.replace([np.inf, -np.inf], np.nan).dropna()
    dropped = before - len(subset)
    if len(subset) <= len(predictors) + 1:
        raise RegressionError("Insufficient complete observations for logistic regression.")
    y = subset[dependent].astype(int)
    X = subset[predictors].astype(float)
    if y.nunique() != 2:
        raise RegressionError("Both outcome classes must remain after excluding incomplete rows.")
    constant = [column for column in predictors if X[column].nunique() <= 1]
    if constant:
        raise RegressionError(f"Predictor(s) have no variation: {', '.join(constant)}")
    design = sm.add_constant(X, has_constant="add") if include_intercept else X
    warnings = []
    if dropped:
        warnings.append(f"{dropped} row(s) with missing or non-numeric selected values were excluded from this model only.")
    if len(subset) < 50:
        warnings.append("Small sample for logistic regression: estimates may be unstable.")
    try:
        model = sm.Logit(y, design).fit(disp=False, maxiter=200)
    except (PerfectSeparationError, np.linalg.LinAlgError) as exc:
        raise RegressionError("Logistic regression could not estimate this model (possible perfect separation or singular predictors). Try more observations or fewer/less-correlated predictors.") from exc
    except Exception as exc:
        raise RegressionError(f"Logistic regression failed to converge or estimate: {exc}") from exc

    probabilities = np.asarray(model.predict(design), dtype=float)
    predicted = (probabilities >= 0.5).astype(int)
    actual = np.asarray(y, dtype=int)
    accuracy = float(np.mean(predicted == actual))
    tp = int(np.sum((predicted == 1) & (actual == 1)))
    tn = int(np.sum((predicted == 0) & (actual == 0)))
    fp = int(np.sum((predicted == 1) & (actual == 0)))
    fn = int(np.sum((predicted == 0) & (actual == 1)))
    coeff = pd.DataFrame({
        "Coefficient": model.params,
        "Std. Error": model.bse,
        "z statistic": model.tvalues,
        "p-value": model.pvalues,
        "Odds ratio": np.exp(np.clip(model.params, -700, 700)),
    })
    metrics = {
        "McFadden pseudo R-squared": float(model.prsquared),
        "Log-likelihood": float(model.llf),
        "LLR p-value": float(model.llr_pvalue),
        "AIC": float(model.aic),
        "BIC": float(model.bic),
        "Accuracy (threshold 0.50)": accuracy,
        "True positives": float(tp), "True negatives": float(tn),
        "False positives": float(fp), "False negatives": float(fn),
    }
    if not include_intercept:
        warnings.append("The model was fitted without an intercept; this is less common and should be justified.")
    warnings.append(f"Outcome encoding: {categories[0]!s} → 0; {categories[1]!s} → 1.")
    warnings.append("Classification accuracy uses a 0.50 probability threshold; this is not necessarily the best threshold for the application.")

    return RegressionResult(
        model_type="Binary logistic regression", dependent=dependent, predictors=list(predictors), nobs=len(subset),
        coefficients=coeff, metrics=metrics, summary_text=model.summary().as_text(),
        fitted=probabilities, actual=actual, chart_x=None, chart_y=None,
        encoded_labels=(str(categories[0]), str(categories[1])), warnings=warnings,
    )
