# test_distributions.py
import pytest

from stat_workbench.engines.distributions import DistributionError, calculate_distribution


def test_standard_normal_cdf_at_zero():
    result = calculate_distribution("normal", "Cumulative probability P(X ≤ target)", mu=0, sigma=1, x=0)
    assert result.probability == pytest.approx(0.5, abs=1e-12)


def test_standard_normal_interval_minus_one_to_one():
    result = calculate_distribution("normal", "Interval probability", mu=0, sigma=1, lower=-1, upper=1)
    assert result.probability == pytest.approx(0.6826894921370859, abs=1e-12)


def test_binomial_pmf():
    result = calculate_distribution("binomial", "Density/PMF at x", n=10, p=0.5, k=5)
    assert result.probability == pytest.approx(0.24609375, abs=1e-12)


def test_binomial_inclusive_range():
    result = calculate_distribution("binomial", "Interval probability", n=10, p=0.5, lower=4, upper=6)
    assert result.probability == pytest.approx(0.65625, abs=1e-12)


def test_poisson_pmf():
    result = calculate_distribution("poisson", "Density/PMF at x", lam=3, k=2)
    assert result.probability == pytest.approx(0.22404180765538775, abs=1e-12)


def test_poisson_cdf():
    result = calculate_distribution("poisson", "Cumulative probability P(X ≤ target)", lam=3, k=2)
    assert result.probability == pytest.approx(0.42319008112684364, abs=1e-12)


def test_uniform_interval_probability():
    result = calculate_distribution("uniform", "Interval probability", a=0, b=10, lower=2, upper=8)
    assert result.probability == pytest.approx(0.6, abs=1e-12)


def test_invalid_normal_standard_deviation_is_rejected():
    with pytest.raises(DistributionError, match="greater than zero"):
        calculate_distribution("normal", "Cumulative probability P(X ≤ target)", mu=0, sigma=0, x=1)


def test_invalid_binomial_probability_is_rejected():
    with pytest.raises(DistributionError, match="between 0 and 1"):
        calculate_distribution("binomial", "Density/PMF at x", n=10, p=1.2, k=2)
