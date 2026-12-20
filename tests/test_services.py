# test_services.py
import pytest

from stat_workbench.services.intent_router import route_intent
from stat_workbench.services.ollama_client import OllamaClient


def test_regression_intent_route():
    assert route_intent("Please run a logistic regression") ["intent"] == "regression"


def test_probability_intent_route():
    assert route_intent("Calculate a normal distribution probability") ["intent"] == "probability"


def test_unknown_intent_route():
    assert route_intent("Tell me a story") ["intent"] == "unknown"


def test_ollama_client_rejects_remote_endpoint():
    with pytest.raises(ValueError, match="loopback"):
        OllamaClient("https://example.com", "model")
