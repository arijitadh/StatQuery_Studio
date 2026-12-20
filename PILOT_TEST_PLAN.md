# Pilot Test Plan — P0

## 1. Purpose

Validate the end-to-end pilot architecture using regression and probability distributions. This plan separates deterministic calculation tests from desktop GUI acceptance tests.

## 2. Automated test status

The included automated suite currently contains 17 passing tests in the build environment:

- Manual numeric input parsing and non-mutating data preparation.
- Simple linear regression with a known intercept and slope.
- Multiple linear regression with known coefficients.
- Binary logistic regression using a deterministic generated sample.
- Regression validation for missing predictors and non-binary outcomes.
- Normal, Binomial, Poisson and Uniform distribution reference calculations.
- Parameter validation for invalid standard deviation and binomial probability.

Run `python -m pytest -q` to repeat the suite.

## 3. Example workbook

`sample_data/pilot_demo_data.xlsx` contains two worksheets generated deterministically:

| Worksheet | Intended test | Columns |
|---|---|---|
| `Sales_OLS` | Multiple linear regression | Sales, Advertising, Price, Competitor_Spend |
| `Student_Logit` | Binary logistic regression | Pass, Study_Hours, Attendance_Pct |

The workbook is a synthetic demonstration dataset. It is not real-world evidence.

## 4. Regression GUI tests

### RG-01: Multiple linear regression

1. Import the `Sales_OLS` worksheet.
2. Select OLS.
3. Set `Sales` as the dependent variable.
4. Select `Advertising`, `Price` and `Competitor_Spend` as predictors.
5. Fit the model.

Expected:
- Model completes without an error.
- 120 observations are used.
- Coefficient table contains an intercept and the three predictors.
- R-squared is approximately 0.954 (the exact display depends on library formatting).
- An observed-versus-fitted chart appears.
- Interpretation states that coefficients are associations, not proof of causation.

### RG-02: Simple linear regression

Use an editable grid or create a small dataset with X = 1, 2, 3, 4, 5 and Y = 5, 8, 11, 14, 17. Set Y as dependent and X as the predictor.

Expected:
- Intercept = 2.
- Slope = 3.
- R-squared = 1.0 (subject to floating-point tolerance).
- A scatterplot and fitted line appear.

### RG-03: Binary logistic regression

1. Import the `Student_Logit` worksheet.
2. Select binary logistic regression.
3. Set `Pass` as Y.
4. Select `Study_Hours` and `Attendance_Pct` as predictors.
5. Fit the model.

Expected:
- Model completes without an estimation error.
- 600 observations are used.
- Coefficient table contains coefficients, standard errors, z statistics, p-values and odds ratios.
- McFadden pseudo R-squared, log-likelihood, classification accuracy and confusion counts appear.
- Outcome encoding is stated as 0/1.
- A predicted-probability chart appears.
- Explanation describes odds ratios and states that the 0.50 threshold is a pilot convention.

### RG-04: Variable-role validation

Try fitting a model without selecting a predictor, or select the dependent variable as its own predictor.

Expected: the application prevents estimation and presents a clear validation message.

### RG-05: Missing observation confirmation

Use a selected model variable with one or more missing/non-numeric values.

Expected:
- The application counts incomplete rows.
- A confirmation prompt appears before those rows are excluded from the model.
- Choosing No cancels the fit.
- Choosing Yes fits the model on complete observations and reports the exclusion count.
- The original dataset preview is unchanged.

## 5. Probability distribution GUI tests

| ID | Distribution | Operation and parameters | Expected result |
|---|---|---|---:|
| PD-01 | Normal | CDF, μ=0, σ=1, x=0 | 0.5000000000 |
| PD-02 | Normal | Interval, μ=0, σ=1, L=-1, U=1 | 0.6826894921 |
| PD-03 | Binomial | PMF, n=10, p=0.5, k=5 | 0.2460937500 |
| PD-04 | Binomial | Inclusive range, n=10, p=0.5, L=4, U=6 | 0.6562500000 |
| PD-05 | Poisson | PMF, λ=3, k=2 | 0.2240418077 |
| PD-06 | Poisson | CDF, λ=3, k=2 | 0.4231900811 |
| PD-07 | Uniform | Interval, a=0, b=10, L=2, U=8 | 0.6000000000 |

Expected for every valid case:
- A numerical result appears.
- The relevant formula and plain-language explanation appear.
- A chart is displayed.
- Continuous distributions are labelled as density curves; discrete distributions are labelled as probabilities.

### PD-08: Invalid parameters

Try Normal σ=0, Binomial p=1.2, Poisson λ=-1, and Uniform a≥b.

Expected: each case is rejected with a readable validation message; the application remains open.

## 6. Data input tests

| ID | Test | Expected result |
|---|---|---|
| DI-01 | Enter comma-separated numeric values | One-column dataset is loaded |
| DI-02 | Enter newline-separated numeric values | One-column dataset is loaded |
| DI-03 | Enter text within a numeric sequence | User receives a validation error |
| DI-04 | Load grid with multiple columns | Dataset preview and variable lists update |
| DI-05 | Add additional grid rows | Grid expands and data can be loaded |
| DI-06 | Import .xlsx and choose a worksheet | The selected worksheet loads |
| DI-07 | Dataset contains numeric text with whitespace | Analysis copy normalises it; source remains unchanged |
| DI-08 | Dataset contains missing values | Warning is displayed; values are not silently deleted |
| DI-09 | Dataset contains duplicates | Duplicate warning is displayed; rows are retained |

## 7. Chat and Ollama tests

| ID | Test | Expected result |
|---|---|---|
| AI-01 | Ask “Run a linear regression” with Ollama disabled | Rule-based route opens Regression tab |
| AI-02 | Ask “Help me calculate a normal distribution probability” | Probability tab opens |
| AI-03 | Ask a request unrelated to the pilot | Assistant states supported capabilities |
| AI-04 | Ask for regression without loading data | Assistant asks user to load a multi-column dataset |
| AI-05 | Ask for regression with data loaded | Assistant directs user to explicitly select Y and X variables |
| AI-06 | Check Ollama with valid local model | Local model status is displayed |
| AI-07 | Check Ollama when service is unavailable | Clear message appears; direct GUI remains usable |
| AI-08 | Configure a non-loopback endpoint | Application rejects the endpoint; no remote request is made |
| AI-09 | Ask Ollama to explain a computed result | Explanation is shown in chat; deterministic result remains unchanged |

## 8. Pilot exit criteria

The pilot can be considered technically validated when:

1. All automated tests pass.
2. The application launches and remains stable on the target Windows environment.
3. RG-01 to RG-05 pass.
4. PD-01 to PD-08 pass.
5. Data ingestion and validation tests pass.
6. Chat routing works both with and without Ollama.
7. No statistical value is calculated by the LLM.
8. No cloud endpoint or cloud fallback is used.
9. The user confirms the layout and explanation style are usable.

## 9. Known validation limitation

The calculation engine has been executed in the build environment, including the supplied example workbook. The PySide6 desktop window and Ollama runtime have not been launched on the user's Windows machine as part of this package-generation step. GUI and model integration therefore require local acceptance testing.
