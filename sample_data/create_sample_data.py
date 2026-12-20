# create_sample_data.py
"""Create deterministic example workbook for regression pilot testing."""

from pathlib import Path
import numpy as np
import pandas as pd


output = Path(__file__).with_name("pilot_demo_data.xlsx")
rng = np.random.default_rng(20261220)

# Multiple linear regression demonstration: Sales depends on advertising and price.
n = 120
advertising = rng.uniform(20, 100, n)
price = rng.uniform(8, 18, n)
competitor_spend = rng.uniform(10, 80, n)
sales = 35 + 2.4 * advertising - 3.1 * price + 0.55 * competitor_spend + rng.normal(0, 12, n)
sales_df = pd.DataFrame({
    "Sales": sales.round(3),
    "Advertising": advertising.round(3),
    "Price": price.round(3),
    "Competitor_Spend": competitor_spend.round(3),
})

# Logistic regression demonstration: outcome is sampled from a known probability model.
count = 600
study_hours = rng.uniform(0, 10, count)
attendance = rng.uniform(50, 100, count)
log_odds = -5.0 + 0.48 * study_hours + 0.045 * attendance
pass_probability = 1 / (1 + np.exp(-log_odds))
passed = rng.binomial(1, pass_probability)
student_df = pd.DataFrame({
    "Pass": passed,
    "Study_Hours": study_hours.round(2),
    "Attendance_Pct": attendance.round(2),
})

with pd.ExcelWriter(output, engine="openpyxl") as writer:
    sales_df.to_excel(writer, sheet_name="Sales_OLS", index=False)
    student_df.to_excel(writer, sheet_name="Student_Logit", index=False)
print(f"Created {output}")
