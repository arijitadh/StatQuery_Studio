# Pilot calculation test results

**Build date:** 20 December 2026

## Automated tests

- Result: **22 passed**.
- Test command: `python -m pytest -q`.
- Runtime in the build environment: approximately 1.5 seconds.
- Coverage: data input/validation, OLS simple and multiple regression, binary logistic regression, probability reference calculations, and intent routing/local endpoint guard.

## Example workbook smoke test

The packaged synthetic workbook was loaded and run through the calculation engines:

| Test | Result |
|---|---:|
| OLS multiple regression observations | 120 |
| OLS multiple regression R-squared | 0.953942 |
| Logistic regression observations | 600 |
| Logistic regression accuracy at threshold 0.50 | 0.793333 |
| Standard normal CDF at x = 0 | 0.500000 |
| Binomial PMF, n=10, p=0.5, k=5 | 0.246094 |
| Poisson PMF, λ=3, k=2 | 0.224042 |
| Uniform interval probability, a=0, b=10, L=2, U=8 | 0.600000 |

These workbook results are reproducible from the included fixed random seed, but they are synthetic examples and are not acceptance thresholds for arbitrary datasets.

## Environment limitation

The build environment did not have PySide6 installed, so the desktop window was not launched here. The GUI must be installed and exercised on the target Windows 10/11 machine using the supplied setup script. Ollama integration likewise needs to be checked against the model installed on that machine.
