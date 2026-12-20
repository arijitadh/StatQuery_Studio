# main_window.py
"""Desktop GUI for the Local Statistical Analysis Workbench pilot."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from PySide6.QtCore import QThread, Signal, Qt
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QFileDialog, QFormLayout, QFrame, QGridLayout,
    QGroupBox, QHBoxLayout, QHeaderView, QLabel, QLineEdit, QListWidget,
    QListWidgetItem, QMainWindow, QMessageBox, QPushButton, QPlainTextEdit,
    QScrollArea, QSpinBox, QSplitter, QTabWidget, QTableWidget,
    QTableWidgetItem, QTextBrowser, QVBoxLayout, QWidget, QInputDialog,
)

from stat_workbench.data.loader import (
    DataInputError, dataframe_from_grid, load_excel_sheet, parse_number_series,
    validate_and_prepare,
)
from stat_workbench.engines.distributions import DistributionError, calculate_distribution
from stat_workbench.engines.regression import (
    RegressionError, fit_linear_regression, fit_logistic_regression,
)
from stat_workbench.services.intent_router import route_intent
from stat_workbench.services.ollama_client import OllamaClient
from stat_workbench.ui.charts import ChartCanvas


class IntentWorker(QThread):
    completed = Signal(dict)

    def __init__(self, client: OllamaClient, message: str, columns: list[str]):
        super().__init__()
        self.client, self.message, self.columns = client, message, columns

    def run(self):
        self.completed.emit(self.client.interpret_intent(self.message, self.columns))


class ExplanationWorker(QThread):
    completed = Signal(str)

    def __init__(self, client: OllamaClient, prompt: str):
        super().__init__()
        self.client, self.prompt = client, prompt

    def run(self):
        self.completed.emit(self.client.explain(self.prompt))


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("StatQuery Studio | Pilot v0.1")
        self.resize(1450, 930)
        self.setMinimumSize(1120, 760)
        self.raw_df: pd.DataFrame | None = None
        self.df: pd.DataFrame | None = None
        self.source_label = "No dataset loaded"
        self.intent_worker: IntentWorker | None = None
        self.explanation_worker: ExplanationWorker | None = None
        self.last_regression_prompt = ""
        self.last_distribution_prompt = ""
        self._build_ui()
        self._apply_style()
        self.statusBar().showMessage("Pilot ready. Calculations are local; Ollama is optional.")

    # ------------------------------------------------------------------
    # Main layout and shared data controls
    # ------------------------------------------------------------------
    def _build_ui(self):
        root = QWidget()
        layout = QVBoxLayout(root)
        layout.setContentsMargins(18, 14, 18, 14)

        title_row = QHBoxLayout()
        title_block = QVBoxLayout()
        title = QLabel("StatQuery Studio")
        title.setObjectName("appTitle")
        subtitle = QLabel("Pilot build  •  Regression and probability distributions")
        subtitle.setObjectName("subtitle")
        title_block.addWidget(title)
        title_block.addWidget(subtitle)
        title_row.addLayout(title_block)
        title_row.addStretch()
        self.dataset_badge = QLabel("No dataset loaded")
        self.dataset_badge.setObjectName("badge")
        title_row.addWidget(self.dataset_badge)
        layout.addLayout(title_row)

        self.tabs = QTabWidget()
        self.data_tab = self._build_data_tab()
        self.regression_tab = self._build_regression_tab()
        self.probability_tab = self._build_probability_tab()
        self.chat_tab = self._build_chat_tab()
        self.tabs.addTab(self.data_tab, "1  Data input")
        self.tabs.addTab(self.regression_tab, "2  Regression")
        self.tabs.addTab(self.probability_tab, "3  Probability")
        self.tabs.addTab(self.chat_tab, "4  Ask the assistant")
        layout.addWidget(self.tabs)
        self.setCentralWidget(root)

    def _build_data_tab(self) -> QWidget:
        page = QWidget()
        outer = QVBoxLayout(page)
        intro = QLabel("Provide values manually, use the editable grid, or import a basic .xlsx worksheet.")
        intro.setObjectName("sectionIntro")
        outer.addWidget(intro)

        source_split = QSplitter(Qt.Horizontal)
        manual_box = QGroupBox("Manual numerical entry")
        manual_layout = QVBoxLayout(manual_box)
        self.manual_input = QPlainTextEdit()
        self.manual_input.setPlaceholderText("Example: 12, 15, 18, 20, 25\nSeparate numbers with commas or new lines.")
        self.manual_input.setMaximumHeight(125)
        self.manual_column_name = QLineEdit("Value")
        self.manual_column_name.setMaximumWidth(180)
        manual_btn = QPushButton("Load numbers")
        manual_btn.clicked.connect(self._load_manual_numbers)
        manual_row = QHBoxLayout()
        manual_row.addWidget(QLabel("Column name"))
        manual_row.addWidget(self.manual_column_name)
        manual_row.addStretch()
        manual_row.addWidget(manual_btn)
        manual_layout.addWidget(self.manual_input)
        manual_layout.addLayout(manual_row)

        excel_box = QGroupBox("Excel workbook (.xlsx)")
        excel_layout = QVBoxLayout(excel_box)
        self.excel_path_label = QLabel("No workbook selected")
        self.excel_path_label.setWordWrap(True)
        excel_btn = QPushButton("Choose Excel file and worksheet")
        excel_btn.clicked.connect(self._load_excel)
        excel_note = QLabel("The pilot reads one worksheet at a time. It does not modify the source workbook.")
        excel_note.setObjectName("muted")
        excel_layout.addWidget(self.excel_path_label)
        excel_layout.addWidget(excel_btn)
        excel_layout.addWidget(excel_note)
        excel_layout.addStretch()
        source_split.addWidget(manual_box)
        source_split.addWidget(excel_box)
        source_split.setSizes([650, 450])
        outer.addWidget(source_split)

        grid_box = QGroupBox("Editable data grid")
        grid_layout = QVBoxLayout(grid_box)
        self.grid_names = [QLineEdit(name) for name in ["X", "Y", "Z", "W"]]
        name_row = QHBoxLayout()
        for index, name_edit in enumerate(self.grid_names, start=1):
            name_edit.setPlaceholderText(f"Column {index}")
            name_row.addWidget(name_edit)
        grid_layout.addWidget(QLabel("Column names"))
        grid_layout.addLayout(name_row)
        self.input_grid = QTableWidget(9, 4)
        self.input_grid.setHorizontalHeaderLabels(["Column 1", "Column 2", "Column 3", "Column 4"])
        self.input_grid.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.input_grid.verticalHeader().setDefaultSectionSize(25)
        grid_layout.addWidget(self.input_grid)
        grid_row = QHBoxLayout()
        grid_row.addWidget(QLabel("Enter values below the headings. Empty rows are ignored."))
        grid_row.addStretch()
        add_rows_btn = QPushButton("Add 10 rows")
        add_rows_btn.clicked.connect(lambda: self.input_grid.setRowCount(self.input_grid.rowCount() + 10))
        grid_row.addWidget(add_rows_btn)
        grid_btn = QPushButton("Load grid data")
        grid_btn.clicked.connect(self._load_grid)
        grid_row.addWidget(grid_btn)
        grid_layout.addLayout(grid_row)
        outer.addWidget(grid_box)

        preview_box = QGroupBox("Active dataset and validation")
        preview_layout = QVBoxLayout(preview_box)
        preview_split = QSplitter(Qt.Horizontal)
        self.preview_table = QTableWidget()
        self.preview_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.preview_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.validation_text = QTextBrowser()
        self.validation_text.setMinimumWidth(340)
        preview_split.addWidget(self.preview_table)
        preview_split.addWidget(self.validation_text)
        preview_split.setSizes([760, 380])
        preview_layout.addWidget(preview_split)
        outer.addWidget(preview_box, 1)
        return page

    def _build_regression_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        intro = QLabel("Select the dependent variable and predictor(s) explicitly. The application will not infer their roles.")
        intro.setObjectName("sectionIntro")
        layout.addWidget(intro)
        splitter = QSplitter(Qt.Horizontal)

        controls = QGroupBox("Model specification")
        form = QFormLayout(controls)
        self.reg_model = QComboBox()
        self.reg_model.addItems(["Simple / multiple linear regression (OLS)", "Binary logistic regression"])
        self.reg_y = QComboBox()
        self.reg_predictors = QListWidget()
        self.reg_predictors.setMinimumHeight(190)
        self.reg_intercept = QCheckBox("Include intercept")
        self.reg_intercept.setChecked(True)
        self.reg_fit_btn = QPushButton("Fit regression model")
        self.reg_fit_btn.clicked.connect(self._run_regression)
        form.addRow("Model", self.reg_model)
        form.addRow("Dependent variable (Y)", self.reg_y)
        form.addRow("Independent variable(s) (X)", self.reg_predictors)
        form.addRow("", self.reg_intercept)
        form.addRow("", self.reg_fit_btn)
        self.reg_model.currentIndexChanged.connect(self._update_regression_help)
        self.reg_help = QLabel("OLS estimates the relationship between one numeric outcome and one or more numeric predictors.")
        self.reg_help.setWordWrap(True)
        self.reg_help.setObjectName("muted")
        form.addRow("Model note", self.reg_help)

        results_box = QGroupBox("Model results")
        results_layout = QVBoxLayout(results_box)
        self.reg_results = QTextBrowser()
        self.reg_results.setOpenExternalLinks(False)
        self.reg_results.setPlaceholderText("Regression output, coefficient table and interpretation will appear here.")
        self.reg_chart = ChartCanvas()
        right_split = QSplitter(Qt.Vertical)
        right_split.addWidget(self.reg_results)
        right_split.addWidget(self.reg_chart)
        right_split.setSizes([450, 330])
        results_layout.addWidget(right_split)
        self.explain_reg_btn = QPushButton("Explain this result with Ollama")
        self.explain_reg_btn.clicked.connect(self._explain_regression)
        self.explain_reg_btn.setEnabled(False)
        results_layout.addWidget(self.explain_reg_btn)
        splitter.addWidget(controls)
        splitter.addWidget(results_box)
        splitter.setSizes([390, 950])
        layout.addWidget(splitter)
        self._refresh_variable_selectors()
        return page

    def _build_probability_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        intro = QLabel("Choose a distribution, enter its parameters and select the probability calculation.")
        intro.setObjectName("sectionIntro")
        layout.addWidget(intro)
        splitter = QSplitter(Qt.Horizontal)

        form_box = QGroupBox("Distribution setup")
        form = QFormLayout(form_box)
        self.dist_name = QComboBox()
        self.dist_name.addItems(["Normal", "Binomial", "Poisson", "Uniform"])
        self.dist_operation = QComboBox()
        self.dist_operation.addItems(["Density/PMF at x", "Cumulative probability P(X ≤ target)", "Interval probability"])
        self.dist_fields: dict[str, QLineEdit] = {}
        field_specs = [
            ("mu", "Mean (μ)", "0"), ("sigma", "Standard deviation (σ)", "1"),
            ("n", "Number of trials (n)", "10"), ("p", "Success probability (p)", "0.5"),
            ("lam", "Rate (λ)", "3"), ("a", "Lower bound (a)", "0"),
            ("b", "Upper bound (b)", "10"), ("x", "Target value (x)", "0"),
            ("k", "Count / successes (k)", "2"), ("lower", "Interval lower bound", "1"),
            ("upper", "Interval upper bound", "3"),
        ]
        for key, label, default in field_specs:
            edit = QLineEdit(default)
            edit.setMaximumWidth(180)
            self.dist_fields[key] = edit
            setattr(self, f"dist_{key}", edit)
            form.addRow(label, edit)
        form.insertRow(0, "Distribution", self.dist_name)
        form.insertRow(1, "Calculation", self.dist_operation)
        self.dist_name.currentTextChanged.connect(self._update_distribution_fields)
        self.dist_operation.currentTextChanged.connect(self._update_distribution_fields)
        run_btn = QPushButton("Calculate and plot")
        run_btn.clicked.connect(self._run_distribution)
        form.addRow("", run_btn)
        note = QLabel("For continuous distributions, PDF gives density; exact-point probability is zero. For discrete distributions, PMF gives point probability.")
        note.setWordWrap(True)
        note.setObjectName("muted")
        form.addRow("Interpretation", note)

        output_box = QGroupBox("Probability result and distribution graph")
        output_layout = QVBoxLayout(output_box)
        self.dist_results = QTextBrowser()
        self.dist_chart = ChartCanvas()
        out_split = QSplitter(Qt.Vertical)
        out_split.addWidget(self.dist_results)
        out_split.addWidget(self.dist_chart)
        out_split.setSizes([220, 500])
        output_layout.addWidget(out_split)
        self.explain_dist_btn = QPushButton("Explain this result with Ollama")
        self.explain_dist_btn.clicked.connect(self._explain_distribution)
        self.explain_dist_btn.setEnabled(False)
        output_layout.addWidget(self.explain_dist_btn)
        splitter.addWidget(form_box)
        splitter.addWidget(output_box)
        splitter.setSizes([400, 940])
        layout.addWidget(splitter)
        self._update_distribution_fields()
        self.dist_chart.clear_message()
        return page

    def _build_chat_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        intro = QLabel("Ask for a regression workflow or a probability distribution. The assistant routes requests; deterministic Python code performs calculations.")
        intro.setObjectName("sectionIntro")
        layout.addWidget(intro)
        settings_box = QGroupBox("Local Ollama connection (optional)")
        settings_row = QHBoxLayout(settings_box)
        self.ollama_url = QLineEdit("http://localhost:11434")
        self.ollama_model = QLineEdit("llama3.2:1b")
        self.use_ollama = QCheckBox("Use local model for intent interpretation")
        self.use_ollama.setChecked(True)
        check_btn = QPushButton("Check connection")
        check_btn.clicked.connect(self._check_ollama)
        settings_row.addWidget(QLabel("URL")); settings_row.addWidget(self.ollama_url, 2)
        settings_row.addWidget(QLabel("Model")); settings_row.addWidget(self.ollama_model, 1)
        settings_row.addWidget(self.use_ollama)
        settings_row.addWidget(check_btn)
        layout.addWidget(settings_box)
        self.chat_history = QTextBrowser()
        self.chat_history.setOpenExternalLinks(False)
        self.chat_history.setHtml("<p><b>Assistant:</b> Pilot ready. Try asking: <i>Run a linear regression</i> or <i>Help me calculate a normal distribution probability</i>.</p>")
        layout.addWidget(self.chat_history, 1)
        composer = QHBoxLayout()
        self.chat_input = QLineEdit()
        self.chat_input.setPlaceholderText("Ask about regression or probability distributions…")
        self.chat_input.returnPressed.connect(self._send_chat)
        send_btn = QPushButton("Send")
        send_btn.clicked.connect(self._send_chat)
        composer.addWidget(self.chat_input, 1)
        composer.addWidget(send_btn)
        layout.addLayout(composer)
        return page

    def _apply_style(self):
        self.setStyleSheet("""
            QMainWindow, QWidget { background: #f5f7fb; color: #1f2937; font-family: 'Segoe UI'; font-size: 10pt; }
            QLabel#appTitle { font-size: 22pt; font-weight: 700; color: #172554; }
            QLabel#subtitle, QLabel#muted { color: #64748b; }
            QLabel#sectionIntro { color: #334155; padding: 5px 2px 10px 2px; font-size: 10.5pt; }
            QLabel#badge { background: #e0e7ff; color: #3730a3; border-radius: 12px; padding: 7px 12px; font-weight: 600; }
            QTabWidget::pane { border: 1px solid #dbe2ea; border-radius: 8px; background: white; }
            QTabBar::tab { background: #e9eef5; padding: 11px 18px; margin-right: 4px; border-top-left-radius: 7px; border-top-right-radius: 7px; }
            QTabBar::tab:selected { background: white; color: #1d4ed8; font-weight: 700; }
            QGroupBox { background: white; border: 1px solid #dbe2ea; border-radius: 8px; margin-top: 11px; padding: 11px; font-weight: 600; }
            QGroupBox::title { subcontrol-origin: margin; left: 12px; padding: 0 5px; color: #334155; }
            QLineEdit, QPlainTextEdit, QTextBrowser, QComboBox, QListWidget, QTableWidget { background: white; border: 1px solid #cbd5e1; border-radius: 5px; padding: 6px; selection-background-color: #bfdbfe; }
            QPushButton { background: #1d4ed8; color: white; border: none; border-radius: 5px; padding: 8px 13px; font-weight: 600; }
            QPushButton:hover { background: #1e40af; }
            QPushButton:disabled { background: #94a3b8; }
            QHeaderView::section { background: #eaf0f7; border: none; padding: 6px; font-weight: 600; }
            QStatusBar { background: #eef2f7; color: #475569; }
        """)

    # ------------------------------------------------------------------
    # Data ingestion and validation
    # ------------------------------------------------------------------
    def _load_manual_numbers(self):
        try:
            name = self.manual_column_name.text().strip() or "Value"
            frame = parse_number_series(self.manual_input.toPlainText(), name)
            self._set_dataset(frame, f"Manual values ({len(frame)} observations)")
        except DataInputError as exc:
            QMessageBox.warning(self, "Input validation", str(exc))

    def _load_grid(self):
        headers = [edit.text().strip() or f"Column_{i+1}" for i, edit in enumerate(self.grid_names)]
        rows = []
        for row in range(self.input_grid.rowCount()):
            rows.append([self.input_grid.item(row, col).text() if self.input_grid.item(row, col) else "" for col in range(self.input_grid.columnCount())])
        try:
            frame = dataframe_from_grid(headers, rows)
            self._set_dataset(frame, f"Editable grid ({len(frame)} rows)")
        except DataInputError as exc:
            QMessageBox.warning(self, "Grid validation", str(exc))

    def _load_excel(self):
        path, _ = QFileDialog.getOpenFileName(self, "Select Excel workbook", str(Path.home()), "Excel workbooks (*.xlsx)")
        if not path:
            return
        try:
            from pandas import ExcelFile
            sheets = ExcelFile(path, engine="openpyxl").sheet_names
            sheet, accepted = QInputDialog.getItem(self, "Select worksheet", "Worksheet", sheets, 0, False)
            if not accepted:
                return
            _, frame = load_excel_sheet(path, sheet)
            self.excel_path_label.setText(f"{Path(path).name}  |  {sheet}")
            self._set_dataset(frame, f"{Path(path).name} / {sheet}")
        except Exception as exc:
            QMessageBox.critical(self, "Excel import failed", str(exc))

    def _set_dataset(self, frame: pd.DataFrame, source: str):
        self.raw_df = frame.copy(deep=True)
        try:
            self.df, messages = validate_and_prepare(self.raw_df)
        except DataInputError as exc:
            QMessageBox.warning(self, "Data validation", str(exc))
            return
        self.source_label = source
        self.dataset_badge.setText(f"{len(self.df):,} rows × {len(self.df.columns)} columns")
        self._show_preview()
        self.validation_text.setPlainText("Source: " + source + "\n\n" + "\n".join("• " + item for item in messages) + "\n\nOriginal source values are preserved in memory. Analysis uses a separate prepared copy.")
        self._refresh_variable_selectors()
        self.statusBar().showMessage(f"Loaded {source}")

    def _show_preview(self):
        if self.df is None:
            return
        frame = self.df.head(30)
        self.preview_table.clear()
        self.preview_table.setRowCount(len(frame))
        self.preview_table.setColumnCount(len(frame.columns))
        self.preview_table.setHorizontalHeaderLabels([str(c) for c in frame.columns])
        for r in range(len(frame)):
            for c in range(len(frame.columns)):
                value = frame.iloc[r, c]
                self.preview_table.setItem(r, c, QTableWidgetItem("" if pd.isna(value) else str(value)))
        self.preview_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)

    def _refresh_variable_selectors(self):
        columns = list(self.df.columns) if self.df is not None else []
        current_y = self.reg_y.currentText() if hasattr(self, "reg_y") else ""
        self.reg_y.clear()
        self.reg_y.addItems([str(column) for column in columns])
        if current_y in columns:
            self.reg_y.setCurrentText(current_y)
        if hasattr(self, "reg_predictors"):
            self.reg_predictors.clear()
            for column in columns:
                item = QListWidgetItem(str(column))
                item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
                item.setCheckState(Qt.Unchecked)
                self.reg_predictors.addItem(item)

    # ------------------------------------------------------------------
    # Regression workflow
    # ------------------------------------------------------------------
    def _update_regression_help(self, *_args):
        if self.reg_model.currentIndex() == 0:
            self.reg_help.setText("OLS estimates one numeric dependent variable from one or more numeric predictors. Coefficients describe association, not proof of causation.")
        else:
            self.reg_help.setText("Binary logistic regression requires exactly two outcome classes. The lower sorted category is encoded 0 and the higher category 1; odds ratios are shown.")

    def _run_regression(self):
        if self.df is None:
            QMessageBox.information(self, "Dataset required", "Load a dataset in the Data input tab first.")
            return
        dependent = self.reg_y.currentText()
        predictors = [self.reg_predictors.item(i).text() for i in range(self.reg_predictors.count()) if self.reg_predictors.item(i).checkState() == Qt.Checked]
        try:
            if not predictors:
                raise RegressionError("Select at least one independent variable.")
            selected = self.df[[dependent, *predictors]].copy()
            if self.reg_model.currentIndex() == 0:
                numeric = selected.apply(pd.to_numeric, errors="coerce")
                incomplete = int(numeric.isna().any(axis=1).sum())
            else:
                predictors_numeric = selected[predictors].apply(pd.to_numeric, errors="coerce")
                incomplete = int((selected[dependent].isna() | predictors_numeric.isna().any(axis=1)).sum())
            if incomplete:
                answer = QMessageBox.question(
                    self, "Incomplete observations",
                    f"{incomplete} row(s) have missing or non-numeric values in the selected model variables.\n\nExclude these rows from this model only? The original dataset will remain unchanged.",
                    QMessageBox.Yes | QMessageBox.No, QMessageBox.No,
                )
                if answer != QMessageBox.Yes:
                    return
            if self.reg_model.currentIndex() == 0:
                result = fit_linear_regression(self.df, dependent, predictors, self.reg_intercept.isChecked())
            else:
                result = fit_logistic_regression(self.df, dependent, predictors, self.reg_intercept.isChecked())
            self._display_regression_result(result)
        except RegressionError as exc:
            QMessageBox.warning(self, "Regression could not be completed", str(exc))

    def _display_regression_result(self, result):
        lines = [
            f"MODEL: {result.model_type}", f"Dependent variable: {result.dependent}",
            f"Predictor(s): {', '.join(result.predictors)}", f"Complete observations used: {result.nobs}", "",
            "COEFFICIENTS", result.coefficients.to_string(float_format=lambda value: f"{value: .6f}"), "",
            "MODEL METRICS",
        ]
        for name, value in result.metrics.items():
            lines.append(f"{name}: {value:.6f}" if np.isfinite(value) else f"{name}: not available")
        lines += ["", "INTERPRETATION"]
        if result.model_type == "OLS":
            lines.append("Each slope coefficient estimates the change in the dependent variable associated with a one-unit increase in that predictor, holding other selected predictors constant.")
            lines.append("R-squared is the proportion of observed variation explained by the fitted model in this sample. It does not establish causation.")
        else:
            lines.append("A coefficient is a change in log-odds. The odds ratio is exp(coefficient); values above 1 increase the estimated odds, while values below 1 decrease them, holding other predictors constant.")
            lines.append(f"Outcome class encoding: {result.encoded_labels[0]} = 0; {result.encoded_labels[1]} = 1.")
        if result.warnings:
            lines += ["", "WARNINGS / NOTES"] + ["• " + warning for warning in result.warnings]
        lines += ["", "FULL STATISTICAL SUMMARY", result.summary_text]
        self.reg_results.setPlainText("\n".join(lines))
        self.reg_chart.plot_regression(result)
        self.last_regression_prompt = (
            f"Model: {result.model_type}. Dependent variable: {result.dependent}. Predictors: {', '.join(result.predictors)}. "
            f"Observations: {result.nobs}. Coefficients: {result.coefficients.to_dict()}. Metrics: {result.metrics}. "
            f"Warnings: {result.warnings or []}. Explain the result to a junior-college learner without changing any numbers."
        )
        self.explain_reg_btn.setEnabled(True)
        self.statusBar().showMessage(f"{result.model_type} completed")

    # ------------------------------------------------------------------
    # Probability distributions
    # ------------------------------------------------------------------
    def _update_distribution_fields(self, *_args):
        if not hasattr(self, "dist_fields"):
            return
        distribution = self.dist_name.currentText().lower()
        operation = self.dist_operation.currentText().lower()
        visible = set()
        if distribution == "normal": visible.update(["mu", "sigma"])
        elif distribution == "binomial": visible.update(["n", "p"])
        elif distribution == "poisson": visible.update(["lam"])
        elif distribution == "uniform": visible.update(["a", "b"])
        if "interval" in operation:
            visible.update(["lower", "upper"])
        elif distribution in ("binomial", "poisson"):
            visible.add("k")
        else:
            visible.add("x")
        # Hide both editor and its label widget, retaining a compact form layout.
        for key, edit in self.dist_fields.items():
            edit.setVisible(key in visible)
            label_widget = self._find_form_label(edit)
            if label_widget is not None:
                label_widget.setVisible(key in visible)

    @staticmethod
    def _find_form_label(widget):
        parent = widget.parentWidget()
        if parent and parent.layout() and hasattr(parent.layout(), "labelForField"):
            return parent.layout().labelForField(widget)
        return None

    def _field_float(self, name: str, required: bool = False):
        text = self.dist_fields[name].text().strip()
        if not text and not required:
            return None
        try:
            value = float(text)
            if not np.isfinite(value): raise ValueError
            return value
        except ValueError as exc:
            raise DistributionError(f"Enter a valid numeric value for {name}.") from exc

    def _field_int(self, name: str, required: bool = False):
        value = self._field_float(name, required)
        if value is None:
            return None
        if int(value) != value:
            raise DistributionError(f"{name} must be an integer.")
        return int(value)

    def _run_distribution(self):
        try:
            name = self.dist_name.currentText().lower()
            operation = self.dist_operation.currentText()
            kwargs = {}
            for field in ["mu", "sigma", "p", "lam", "a", "b", "x", "lower", "upper"]:
                kwargs[field] = self._field_float(field, field in {"mu", "sigma", "p", "lam", "a", "b", "x", "lower", "upper"} and ((field in {"mu", "sigma"} and name == "normal") or (field in {"p"} and name == "binomial") or (field == "lam" and name == "poisson") or (field in {"a", "b"} and name == "uniform") or (field == "x" and name in {"normal", "uniform"} and "interval" not in operation.lower()) or (field in {"lower", "upper"} and "interval" in operation.lower())))
            kwargs["n"] = self._field_int("n", name == "binomial")
            kwargs["k"] = self._field_int("k", name in {"binomial", "poisson"} and "interval" not in operation.lower())
            result = calculate_distribution(name, operation, **kwargs)
            self._display_distribution_result(result)
        except DistributionError as exc:
            QMessageBox.warning(self, "Probability calculation", str(exc))

    def _display_distribution_result(self, result):
        self.dist_results.setPlainText(
            f"DISTRIBUTION: {result.distribution}\n"
            f"CALCULATION: {result.operation}\n\n"
            f"RESULT: {result.probability:.10f} ({result.probability:.4%})\n\n"
            f"FORMULA\n{result.formula}\n\n"
            f"EXPLANATION\n{result.explanation}\n\n"
            "NOTES\n"
            "• Continuous PDF values are densities; probabilities are areas over intervals.\n"
            "• Discrete PMF values are probabilities at individual integer outcomes.\n"
        )
        self.dist_chart.plot_distribution(result)
        self.last_distribution_prompt = (
            f"Distribution: {result.distribution}. Calculation: {result.operation}. "
            f"Computed probability/density result: {result.probability:.10f}. Formula: {result.formula}. "
            f"Explain the method and interpretation to a junior-college learner. Do not change the numeric result."
        )
        self.explain_dist_btn.setEnabled(True)
        self.statusBar().showMessage(f"{result.distribution} distribution calculation completed")

    # ------------------------------------------------------------------
    # Conversational routing and Ollama connection
    # ------------------------------------------------------------------
    def _client(self) -> OllamaClient:
        return OllamaClient(self.ollama_url.text().strip() or "http://localhost:11434", self.ollama_model.text().strip() or "llama3.2:1b")

    def _check_ollama(self):
        try:
            available, message = self._client().is_available()
        except ValueError as exc:
            QMessageBox.warning(self, "Ollama configuration", str(exc))
            return
        if available:
            QMessageBox.information(self, "Ollama status", message)
        else:
            QMessageBox.warning(self, "Ollama status", message + "\n\nThe statistical GUI remains usable without Ollama.")

    def _start_explanation(self, prompt: str, label: str):
        try:
            client = self._client()
        except ValueError as exc:
            QMessageBox.warning(self, "Ollama configuration", str(exc))
            return
        self._append_chat("Assistant", f"Requesting a local-model explanation for the {label} result…")
        self.tabs.setCurrentWidget(self.chat_tab)
        self.explanation_worker = ExplanationWorker(client, prompt)
        self.explanation_worker.completed.connect(lambda explanation: self._append_chat("Ollama explanation", explanation))
        self.explanation_worker.start()

    def _explain_regression(self):
        if self.last_regression_prompt:
            self._start_explanation(self.last_regression_prompt, "regression")

    def _explain_distribution(self):
        if self.last_distribution_prompt:
            self._start_explanation(self.last_distribution_prompt, "probability distribution")

    def _send_chat(self):
        message = self.chat_input.text().strip()
        if not message:
            return
        self.chat_input.clear()
        self._append_chat("You", message)
        columns = list(self.df.columns) if self.df is not None else []
        if self.use_ollama.isChecked():
            try:
                client = self._client()
            except ValueError as exc:
                self._append_chat("Assistant", str(exc) + " Using rule-based routing instead.")
                self._handle_intent(route_intent(message), message)
                return
            self._append_chat("Assistant", "Interpreting the request using the configured local model. No calculation is delegated to the model…")
            self.intent_worker = IntentWorker(client, message, columns)
            self.intent_worker.completed.connect(lambda intent: self._handle_intent(intent, message))
            self.intent_worker.start()
        else:
            self._handle_intent(route_intent(message), message)

    def _append_chat(self, speaker: str, message: str):
        color = "#1d4ed8" if speaker == "You" else "#0f766e"
        from PySide6.QtGui import QTextCursor
        cursor = self.chat_history.textCursor()
        cursor.movePosition(QTextCursor.End)
        cursor.insertHtml(f"<p><b style='color:{color}'>{speaker}:</b> {message.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;').replace(chr(10), '<br>')}</p>")
        self.chat_history.setTextCursor(cursor)
        self.chat_history.verticalScrollBar().setValue(self.chat_history.verticalScrollBar().maximum())

    def _handle_intent(self, intent: dict[str, str], original_message: str):
        destination = intent.get("intent", "unknown")
        confidence = intent.get("confidence", "unknown")
        if destination == "regression":
            self.tabs.setCurrentWidget(self.regression_tab)
            if self.df is None:
                response = "Regression intent identified. First load a multi-column dataset in Data input. Then explicitly select the dependent variable (Y) and one or more independent variables (X)."
            else:
                response = "Regression intent identified. Select the model type, dependent variable (Y), and predictor(s) (X) in this tab, then choose Fit regression model. I will not infer the variable roles from the column names."
        elif destination == "probability":
            self.tabs.setCurrentWidget(self.probability_tab)
            response = "Probability-distribution intent identified. Choose Normal, Binomial, Poisson or Uniform, enter the required parameters, select the calculation and choose Calculate and plot. The calculation will be performed by the statistical engine."
        else:
            response = "The pilot currently supports regression and Normal, Binomial, Poisson and Uniform probability distributions. Try: ‘Run a logistic regression’ or ‘Calculate a normal distribution probability’. For a calculation, use the relevant tab so the parameters are explicit."
        self._append_chat("Assistant", response + f" <span style='color:#94a3b8'>(route: {confidence})</span>")
        self.statusBar().showMessage(f"Chat intent route: {destination} ({confidence})")
