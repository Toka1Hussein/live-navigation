"""Local Ollama adapter for the existing structured LLM stages."""

from __future__ import annotations

import requests

from agent import config
from agent.llm import LLMError, _TimedClient


class OllamaLLMClient(_TimedClient):
    def __init__(self, *, model: str = config.OLLAMA_MODEL,
                 client: requests.Session | None = None) -> None:
        self.model = model
        self._client = client if client is not None else requests.Session()
        if client is None:
            self._client.trust_env = False
        self.calls = 0
        self.retries = 0
        self.retry_wait_s = 0.0
        self.api_seconds = 0.0

    def complete(self, prompt, *, system=None, schema=None) -> str:
        messages = [{"role": "system", "content": system}] if system else []
        messages.append({"role": "user", "content": prompt})
        request = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": 0, "num_ctx": config.OLLAMA_CONTEXT, "num_predict": 1536},
        }
        if self.model.split(":")[0].split("/")[-1] in {"qwen3", "qwen3.5"}:
            request["think"] = False
        if schema is not None:
            request["format"] = schema
        self.calls += 1
        try:
            response = self._timed(lambda: self._client.post(
                f"{config.OLLAMA_URL}/api/chat", json=request, timeout=(3, config.OLLAMA_TIMEOUT),
                allow_redirects=False,
            ))
        except requests.RequestException as exc:
            raise LLMError("Local Ollama did not respond. Check that Ollama is running.") from exc

        if response.status_code == 404:
            raise LLMError(f"Ollama model {self.model!r} is unavailable. Run ollama pull {self.model}.", status=404)
        if response.status_code != 200:
            try:
                reason = str(response.json().get("error") or "").strip()[:300]
            except (ValueError, AttributeError):
                reason = ""
            raise LLMError(f"Ollama returned HTTP {response.status_code}. {reason}".strip(),
                           status=response.status_code)
        try:
            text = response.json()["message"]["content"]
        except (KeyError, ValueError, TypeError) as exc:
            raise LLMError("Ollama returned an unreadable chat response.") from exc
        if not isinstance(text, str) or not text.strip():
            raise LLMError("Ollama returned no answer text.")
        return text

    def available(self) -> bool:
        try:
            response = self._client.get(f"{config.OLLAMA_URL}/api/tags", timeout=1, allow_redirects=False)
            if response.status_code != 200:
                return False
            model = self.model if ":" in self.model else f"{self.model}:latest"
            return any(entry.get("name") == model for entry in response.json().get("models", []))
        except (requests.RequestException, ValueError, AttributeError):
            return False
