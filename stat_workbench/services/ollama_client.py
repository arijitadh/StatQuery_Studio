# ollama_client.py
"""Optional local-only Ollama integration. No cloud fallback is implemented."""

from __future__ import annotations

import json
from urllib.parse import urlparse
import requests

from stat_workbench.services.intent_router import route_intent


class OllamaClient:
    def __init__(self, base_url: str = "http://localhost:11434", model: str = "llama3.2:1b", timeout: int = 20):
        parsed = urlparse(base_url)
        if parsed.scheme not in {"http", "https"} or parsed.hostname not in {"localhost", "127.0.0.1", "::1"}:
            raise ValueError("Ollama must use an HTTP(S) loopback address (localhost, 127.0.0.1 or ::1). Remote endpoints are disabled.")
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout

    def is_available(self) -> tuple[bool, str]:
        try:
            response = requests.get(f"{self.base_url}/api/tags", timeout=3)
            response.raise_for_status()
            names = [item.get("name", "") for item in response.json().get("models", [])]
            if self.model not in names and not any(name.startswith(self.model.split(":")[0] + ":") for name in names):
                return False, f"Ollama is running, but model '{self.model}' was not found. Available models: {', '.join(names) or 'none'}"
            return True, f"Ollama available. Model: {self.model}"
        except requests.RequestException as exc:
            return False, f"Ollama is not reachable at {self.base_url}: {exc}"
        except (ValueError, KeyError) as exc:
            return False, f"Unexpected Ollama response: {exc}"

    def interpret_intent(self, message: str, columns: list[str] | None = None) -> dict[str, str]:
        """Ask the local model for a constrained intent label; fall back to rules."""
        allowed = ["regression", "probability", "unknown"]
        system = (
            "You are an intent router for a local statistical desktop application. "
            "Classify the user's request as exactly one of: regression, probability, unknown. "
            "Return JSON only in the form {\"intent\":\"...\"}. "
            "Do not calculate, choose dependent/independent variables, invent data, or execute code. "
            "If uncertain, choose unknown."
        )
        user = f"Available dataset columns: {columns or []}\nUser request: {message}"
        try:
            response = requests.post(
                f"{self.base_url}/api/chat",
                json={"model": self.model, "stream": False, "format": "json", "messages": [
                    {"role": "system", "content": system}, {"role": "user", "content": user}
                ], "options": {"temperature": 0}},
                timeout=self.timeout,
            )
            response.raise_for_status()
            content = response.json().get("message", {}).get("content", "")
            parsed = json.loads(content)
            intent = parsed.get("intent")
            if intent in allowed and intent != "unknown":
                return {"intent": intent, "confidence": "ollama"}
        except (requests.RequestException, ValueError, TypeError, KeyError, json.JSONDecodeError):
            pass
        return route_intent(message)

    def explain(self, prompt: str) -> str:
        """Generate optional plain-language text; numerical results must be supplied by the engine."""
        system = (
            "Explain the supplied statistical result for a high-school or junior-college learner. "
            "Do not change, recalculate, or invent numerical results. State limitations and avoid causal claims. "
            "Use concise plain English."
        )
        try:
            response = requests.post(
                f"{self.base_url}/api/chat",
                json={"model": self.model, "stream": False, "messages": [
                    {"role": "system", "content": system}, {"role": "user", "content": prompt}
                ], "options": {"temperature": 0.2}},
                timeout=self.timeout,
            )
            response.raise_for_status()
            return response.json().get("message", {}).get("content", "").strip()
        except (requests.RequestException, ValueError, TypeError, KeyError, AttributeError) as exc:
            return f"Local model explanation unavailable: {exc}"
