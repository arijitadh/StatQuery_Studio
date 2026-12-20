# intent_router.py
"""Conservative local intent classification for the pilot chat interface."""

from __future__ import annotations


def route_intent(message: str) -> dict[str, str]:
    """Classify only the high-level pilot destination; never choose model variables."""
    text = (message or "").lower()
    regression_terms = ("regression", "predictor", "dependent variable", "independent variable", "odds ratio", "logistic")
    distribution_terms = ("probability distribution", "normal distribution", "binomial", "poisson", "uniform distribution", "probability of")
    if any(term in text for term in regression_terms):
        return {"intent": "regression", "confidence": "rule-based"}
    if any(term in text for term in distribution_terms):
        return {"intent": "probability", "confidence": "rule-based"}
    return {"intent": "unknown", "confidence": "rule-based"}
