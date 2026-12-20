# charts.py
"""Matplotlib canvas helpers for charts embedded in the desktop GUI."""

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
import numpy as np


class ChartCanvas(FigureCanvasQTAgg):
    def __init__(self, parent=None):
        self.figure = Figure(figsize=(6.2, 4.0), tight_layout=True)
        self.axes = self.figure.add_subplot(111)
        super().__init__(self.figure)
        self.setParent(parent)

    def clear_message(self, message: str = "A chart will appear here after an analysis."):
        self.axes.clear()
        self.axes.text(0.5, 0.5, message, ha="center", va="center", transform=self.axes.transAxes, wrap=True)
        self.axes.set_axis_off()
        self.draw_idle()

    def plot_regression(self, result):
        ax = self.axes
        ax.clear()
        if result.model_type == "OLS" and result.chart_x is not None:
            order = np.argsort(result.chart_x)
            ax.scatter(result.chart_x, result.actual, label="Observed", alpha=0.8)
            ax.plot(result.chart_x[order], result.chart_y[order], label="Fitted line", linewidth=2)
            ax.set_xlabel(result.predictors[0])
            ax.set_ylabel(result.dependent)
            ax.set_title("Observed values and fitted regression line")
        elif result.model_type == "OLS":
            ax.scatter(result.fitted, result.actual, alpha=0.8)
            low = min(float(np.min(result.fitted)), float(np.min(result.actual)))
            high = max(float(np.max(result.fitted)), float(np.max(result.actual)))
            ax.plot([low, high], [low, high], linestyle="--", label="Perfect fit")
            ax.set_xlabel("Fitted values")
            ax.set_ylabel("Observed values")
            ax.set_title("Observed versus fitted values")
        else:
            indexes = np.arange(1, len(result.fitted) + 1)
            ax.scatter(indexes, result.fitted, c=result.actual, cmap="coolwarm", edgecolors="black", alpha=0.8)
            ax.axhline(0.5, linestyle="--", label="Classification threshold = 0.50")
            ax.set_ylim(-0.05, 1.05)
            ax.set_xlabel("Observation")
            ax.set_ylabel("Predicted probability of encoded class 1")
            ax.set_title("Predicted probabilities (colour indicates actual class)")
        ax.grid(True, alpha=0.25)
        ax.legend(loc="best")
        self.draw_idle()

    def plot_distribution(self, result):
        ax = self.axes
        ax.clear()
        if result.chart_kind == "discrete":
            ax.bar(result.x_values, result.y_values, width=0.8, alpha=0.8, edgecolor="black", linewidth=0.4)
            ax.set_xlabel("Number of occurrences / successes")
            ax.set_ylabel("Probability")
        else:
            ax.plot(result.x_values, result.y_values, linewidth=2)
            ax.fill_between(result.x_values, result.y_values, alpha=0.15)
            ax.set_xlabel("x")
            ax.set_ylabel("Probability density")
        ax.set_title(f"{result.distribution} distribution")
        ax.grid(True, alpha=0.25)
        self.draw_idle()
