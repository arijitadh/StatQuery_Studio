# distributions.py
"""Deterministic probability distribution calculations for the pilot."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from scipy import stats


class DistributionError(ValueError):
    """Raised when distribution parameters or probability requests are invalid."""


@dataclass
class DistributionResult:
    distribution: str
    operation: str
    probability: float
    formula: str
    explanation: str
    x_values: np.ndarray
    y_values: np.ndarray
    chart_kind: str
    warnings: list[str]


def calculate_distribution(
    distribution: str,
    operation: str,
    *,
    mu: float | None = None,
    sigma: float | None = None,
    n: int | None = None,
    p: float | None = None,
    lam: float | None = None,
    a: float | None = None,
    b: float | None = None,
    x: float | None = None,
    k: int | None = None,
    lower: float | None = None,
    upper: float | None = None,
) -> DistributionResult:
    """Calculate a PDF/PMF, CDF, or interval/range probability."""
    name = distribution.strip().lower()
    op = operation.strip().lower()
    warnings: list[str] = []

    if name == "normal":
        if mu is None or sigma is None or sigma <= 0:
            raise DistributionError("Normal distribution requires a mean and a standard deviation greater than zero.")
        dist = stats.norm(loc=mu, scale=sigma)
        if op == "density/pmf at x":
            if x is None: raise DistributionError("Enter x.")
            value = float(dist.pdf(x)); formula = "f(x) = [1 / (σ√(2π))] exp(−(x−μ)² / (2σ²))"
            detail = f"The density at x = {x:g} is {value:.8g}. A density is a height, not the probability of one exact continuous value."
        elif op == "cumulative probability p(x ≤ target)":
            if x is None: raise DistributionError("Enter x.")
            value = float(dist.cdf(x)); formula = "P(X ≤ x) = Φ((x−μ) / σ)"
            detail = f"The probability that X is at most {x:g} is {value:.8g} ({value:.4%})."
        elif op == "interval probability":
            if lower is None or upper is None or lower >= upper: raise DistributionError("Enter bounds with lower < upper.")
            value = float(dist.cdf(upper) - dist.cdf(lower)); formula = "P(L < X < U) = Φ((U−μ)/σ) − Φ((L−μ)/σ)"
            detail = f"The probability between {lower:g} and {upper:g} is {value:.8g} ({value:.4%})."
        else: raise DistributionError("Unsupported operation for the normal distribution.")
        grid = np.linspace(mu - 4 * sigma, mu + 4 * sigma, 400)
        return DistributionResult("Normal", operation, value, formula, detail, grid, dist.pdf(grid), "continuous", warnings)

    if name == "binomial":
        if n is None or n < 0 or int(n) != n or p is None or not 0 <= p <= 1:
            raise DistributionError("Binomial distribution requires integer n ≥ 0 and p between 0 and 1.")
        n = int(n); dist = stats.binom(n=n, p=p)
        if op == "density/pmf at x":
            if k is None or int(k) != k or not 0 <= k <= n: raise DistributionError("Enter an integer k between 0 and n.")
            value = float(dist.pmf(k)); formula = "P(X = k) = C(n,k) pᵏ (1−p)ⁿ⁻ᵏ"
            detail = f"The probability of exactly {k} successes in {n} independent trials is {value:.8g} ({value:.4%})."
        elif op == "cumulative probability p(x ≤ target)":
            if k is None or int(k) != k: raise DistributionError("Enter an integer k.")
            value = float(dist.cdf(k)); formula = "P(X ≤ k) = Σᵢ₌₀ᵏ C(n,i) pⁱ (1−p)ⁿ⁻ⁱ"
            detail = f"The probability of at most {k} successes is {value:.8g} ({value:.4%})."
        elif op == "interval probability":
            if lower is None or upper is None or int(lower) != lower or int(upper) != upper or lower > upper:
                raise DistributionError("Enter integer bounds with lower ≤ upper.")
            value = float(dist.cdf(int(upper)) - dist.cdf(int(lower) - 1)); formula = "P(L ≤ X ≤ U) = F(U) − F(L−1)"
            detail = f"The probability of between {int(lower)} and {int(upper)} successes, inclusive, is {value:.8g} ({value:.4%})."
        else: raise DistributionError("Unsupported operation for the binomial distribution.")
        grid = np.arange(0, n + 1)
        return DistributionResult("Binomial", operation, value, formula, detail, grid, dist.pmf(grid), "discrete", warnings)

    if name == "poisson":
        if lam is None or lam < 0:
            raise DistributionError("Poisson distribution requires λ greater than or equal to zero.")
        dist = stats.poisson(mu=lam)
        if op == "density/pmf at x":
            if k is None or int(k) != k or k < 0: raise DistributionError("Enter a non-negative integer k.")
            value = float(dist.pmf(k)); formula = "P(X = k) = e⁻λ λᵏ / k!"
            detail = f"The probability of exactly {k} events is {value:.8g} ({value:.4%})."
        elif op == "cumulative probability p(x ≤ target)":
            if k is None or int(k) != k or k < 0: raise DistributionError("Enter a non-negative integer k.")
            value = float(dist.cdf(k)); formula = "P(X ≤ k) = Σᵢ₌₀ᵏ e⁻λ λⁱ / i!"
            detail = f"The probability of at most {k} events is {value:.8g} ({value:.4%})."
        elif op == "interval probability":
            if lower is None or upper is None or int(lower) != lower or int(upper) != upper or lower < 0 or lower > upper:
                raise DistributionError("Enter non-negative integer bounds with lower ≤ upper.")
            value = float(dist.cdf(int(upper)) - dist.cdf(int(lower) - 1)); formula = "P(L ≤ X ≤ U) = F(U) − F(L−1)"
            detail = f"The probability of between {int(lower)} and {int(upper)} events, inclusive, is {value:.8g} ({value:.4%})."
        else: raise DistributionError("Unsupported operation for the Poisson distribution.")
        xmax = max(10, int(stats.poisson.ppf(0.999, mu=lam)))
        grid = np.arange(0, xmax + 1)
        return DistributionResult("Poisson", operation, value, formula, detail, grid, dist.pmf(grid), "discrete", warnings)

    if name == "uniform":
        if a is None or b is None or a >= b:
            raise DistributionError("Uniform distribution requires lower bound a < upper bound b.")
        dist = stats.uniform(loc=a, scale=b - a)
        if op == "density/pmf at x":
            if x is None: raise DistributionError("Enter x.")
            value = float(dist.pdf(x)); formula = "f(x) = 1 / (b−a), for a ≤ x ≤ b; otherwise 0"
            detail = f"The density at x = {x:g} is {value:.8g}. A density is not the probability of one exact continuous value."
        elif op == "cumulative probability p(x ≤ target)":
            if x is None: raise DistributionError("Enter x.")
            value = float(dist.cdf(x)); formula = "F(x) = 0 (x<a), (x−a)/(b−a) (a≤x≤b), 1 (x>b)"
            detail = f"The probability that X is at most {x:g} is {value:.8g} ({value:.4%})."
        elif op == "interval probability":
            if lower is None or upper is None or lower >= upper: raise DistributionError("Enter bounds with lower < upper.")
            value = float(dist.cdf(upper) - dist.cdf(lower)); formula = "P(L < X < U) = F(U) − F(L)"
            detail = f"The probability between {lower:g} and {upper:g} is {value:.8g} ({value:.4%})."
        else: raise DistributionError("Unsupported operation for the uniform distribution.")
        grid = np.linspace(a - (b - a) * 0.1, b + (b - a) * 0.1, 400)
        return DistributionResult("Uniform", operation, value, formula, detail, grid, dist.pdf(grid), "continuous", warnings)

    raise DistributionError("Select Normal, Binomial, Poisson or Uniform.")
