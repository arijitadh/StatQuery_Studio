# run_engine_smoke_test.py
"""Run representative regression and probability calculations without launching the GUI."""

from pathlib import Path
import pandas as pd

from stat_workbench.engines.regression import fit_linear_regression, fit_logistic_regression
from stat_workbench.engines.distributions import calculate_distribution


workbook = Path(__file__).parent / "sample_data" / "pilot_demo_data.xlsx"

sales = pd.read_excel(workbook, sheet_name="Sales_OLS")
ols = fit_linear_regression(sales, "Sales", ["Advertising", "Price", "Competitor_Spend"])
print("MULTIPLE LINEAR REGRESSION")
print(f"Observations: {ols.nobs}")
print(f"R-squared: {ols.metrics['R-squared']:.6f}")
print(ols.coefficients.to_string())

students = pd.read_excel(workbook, sheet_name="Student_Logit")
logit = fit_logistic_regression(students, "Pass", ["Study_Hours", "Attendance_Pct"])
print("\nBINARY LOGISTIC REGRESSION")
print(f"Observations: {logit.nobs}")
print(f"Accuracy at 0.50 threshold: {logit.metrics['Accuracy (threshold 0.50)']:.6f}")
print(logit.coefficients.to_string())

cases = [
    ("Normal CDF at 0", "normal", "Cumulative probability P(X ≤ target)", {"mu": 0, "sigma": 1, "x": 0}),
    ("Binomial PMF at 5", "binomial", "Density/PMF at x", {"n": 10, "p": 0.5, "k": 5}),
    ("Poisson PMF at 2", "poisson", "Density/PMF at x", {"lam": 3, "k": 2}),
    ("Uniform interval (2,8)", "uniform", "Interval probability", {"a": 0, "b": 10, "lower": 2, "upper": 8}),
]
print("\nPROBABILITY DISTRIBUTIONS")
for label, distribution, operation, parameters in cases:
    result = calculate_distribution(distribution, operation, **parameters)
    print(f"{label}: {result.probability:.10f}")
