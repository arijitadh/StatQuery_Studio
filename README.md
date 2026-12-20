# StatQuery_Studio — Pilot (P0)
**Pilot v0.1:** Desktop application with linear regression, logistic regression and probability distributions.

**Pilot scope:** end-to-end desktop GUI with simple/multiple linear regression, binary logistic regression, and Normal, Binomial, Poisson and Uniform probability distributions.

This is a local Windows desktop pilot. It uses deterministic Python libraries for every calculation. Ollama is optional and is used only to interpret chat intent or produce a plain-language explanation of an already-computed result. The application does not send data to a cloud model and does not execute model-generated code.

- Pilot GUI successfully launched and independently tested on Windows 11.
- Calculation engine passed 22 automated tests and the regression/probability smoke test.
- Broader statistical validation and additional feature testing remain ongoing.

## 1. What is included

- Windows desktop GUI built with PySide6.
- Manual entry of a one-column sequence of numbers.
- Editable multi-column grid with additional rows.
- Basic `.xlsx` ingestion with worksheet selection and preview.
- Basic validation and safe normalisation to a separate analysis copy.
- OLS simple and multiple linear regression.
- Binary logistic regression, coefficient table, odds ratios, model measures and a probability visualisation.
- Normal, Binomial, Poisson and Uniform distribution calculations.
- PDF/PMF, CDF and interval/range calculations appropriate to each distribution.
- Embedded charts using Matplotlib.
- Chat routing to the regression and probability workspaces.
- Optional local Ollama intent interpretation and result explanations.
- Deterministic calculation tests and a two-worksheet example workbook.

## 2. Requirements

- Windows 10 or Windows 11.
- Python 3.11 (recommended for the pilot; 64-bit installation).
- 8 GB RAM minimum for the GUI and statistical libraries; 16 GB recommended when using a local LLM.
- Ollama is optional. If used, it must be installed locally and have a model downloaded. The starter model configured in the GUI is `llama3.2:1b`; change it to a model available on the machine.
- Internet is needed only to install Python dependencies or download an Ollama model. The application itself uses local files and local services.

The statistical engine does not require a discrete GPU. LLM latency depends on the model and available CPU/RAM/GPU.

## 3. Setup on Windows

1. Extract the project folder to a writable location, for example `C:\Projects\LSAW_Pilot`.
2. Install Python 3.11 (64-bit) and ensure the Python Launcher (`py`) is installed.
3. Double-click `setup_windows.bat`.
4. When setup finishes, double-click `run_windows.bat`.

The setup script creates a project-local `.venv` and installs the libraries from `requirements.txt`. It does not modify global Python packages.

### Manual setup

From PowerShell in the project directory:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python main.py
```

If PowerShell blocks activation, run the batch files instead; they activate the virtual environment without requiring a policy change.

## 4. Optional Ollama setup

1. Install Ollama for Windows from its official distribution.
2. Open a terminal and run `ollama pull llama3.2:1b` if that model is not already present.
3. Start Ollama (normally it runs as a local background service).
4. In the app, open **Ask the assistant**, retain `http://localhost:11434`, enter the exact model tag shown by `ollama list`, and select **Check connection**.
5. Enable **Use local model for intent interpretation**.

The application accepts only loopback Ollama endpoints (`localhost`, `127.0.0.1` or `::1`). There is no cloud fallback. If Ollama is not running, turn off local-model intent interpretation; direct GUI workflows remain available.

## 5. First-run pilot test

1. Open **Data input**.
2. Choose **Choose Excel file and worksheet**.
3. Select `sample_data\pilot_demo_data.xlsx`.
4. Select `Sales_OLS`.
5. Open **Regression**; choose OLS, set `Sales` as Y, and tick `Advertising`, `Price` and `Competitor_Spend` as X variables.
6. Select **Fit regression model**. Review coefficients, R-squared, warnings and the observed-versus-fitted chart.
7. Return to **Data input** and load the same workbook, selecting `Student_Logit`.
8. Open **Regression**; choose binary logistic regression, set `Pass` as Y, and tick `Study_Hours` and `Attendance_Pct` as X variables.
9. Fit the model. Review coefficient estimates, odds ratios, classification threshold note and predicted-probability chart.
10. Open **Probability** and test each distribution. The pilot test plan contains expected reference values.
11. Open **Ask the assistant** and try `Run a logistic regression` or `Help me calculate a normal distribution probability`.

## 6. Run calculation tests

From a terminal in the project directory, with the virtual environment activated:

```powershell
python -m pytest -q
```

The tests validate data input handling, linear regression, logistic regression and reference probability calculations.

## 7. Important interpretation and data rules

- Regression variables are chosen by the user. The assistant does not guess which column is dependent or independent.
- OLS requires a numeric dependent variable and numeric predictors.
- Logistic regression requires exactly two outcome classes. The lower sorted category is encoded 0 and the higher is encoded 1; the mapping is displayed.
- When selected model columns contain incomplete/non-numeric observations, the GUI asks before excluding those rows from that model. The source dataset is not altered.
- Logistic classification accuracy uses a 0.50 probability threshold. It is a simple pilot metric, not an optimised business decision threshold.
- Regression indicates association, not causation. Model assumptions and data quality affect interpretation.
- For continuous distributions, PDF values are densities. Probability is calculated over an interval; the probability of one exact continuous value is zero.
- For discrete distributions, PMF values are probabilities at individual integer outcomes.
- The app does not automatically remove duplicates, impute missing values or modify the source workbook.

## 8. Pilot limitations (intentional)

- No hypothesis testing, advanced descriptive statistics or time-series analysis yet; these belong to later development stages.
- No multivariate multiple regression in this pilot.
- No polynomial regression or probit regression.
- No advanced Excel transformations, write-back, export, or report generation.
- No arbitrary Python/formula execution.
- Chat is a conservative workflow router, not a general-purpose autonomous data analyst. The actual model and distribution parameters are supplied through the GUI.
- GUI runtime has not been exercised on the user's Windows machine yet. The calculation engine and sample workbook are independently testable using the included test suite.

## 9. Project structure

```text
LSAW_Pilot/
├── main.py
├── requirements.txt
├── setup_windows.bat
├── run_windows.bat
├── README.md
├── PILOT_TEST_PLAN.md
├── PILOT_TEST_RESULTS.md
├── run_engine_smoke_test.py
├── stat_workbench/
│   ├── data/loader.py
│   ├── engines/regression.py
│   ├── engines/distributions.py
│   ├── services/intent_router.py
│   ├── services/ollama_client.py
│   └── ui/main_window.py, charts.py
├── sample_data/
│   ├── create_sample_data.py
│   └── pilot_demo_data.xlsx
└── tests/
    ├── conftest.py
    ├── test_data_loader.py
    ├── test_regression.py
    └── test_distributions.py
```

## 10. Next pilot validation

Run the app on the target Windows 10/11 machine, complete the manual test plan, and capture any UI/runtime issues. Only after that should the pilot architecture be treated as validated and the first statistical expansion stage begin.
