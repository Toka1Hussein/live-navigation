from __future__ import annotations

"""OpenAI-compatible LLM client (OpenRouter/Together) with Arabic support."""

import os
import time
from typing import Any, Callable

from agent import config
from agent.llm import LLMClient, LLMError, _TimedClient, resolve_api_key, retry_api_call


class OpenAILLMClient(_TimedClient):
    def __init__(self, *, model=None, max_tokens=None, base_url=None, api_key_env=None,
                 max_attempts=None, sleep=None):
        self.model = model or config.OPENAI_MODEL
        self.max_tokens = max_tokens or config.OPENAI_MAX_TOKENS
        self.base_url = base_url or config.OPENAI_BASE_URL
        self.api_key_env = api_key_env or config.OPENAI_API_KEY_ENV
        self.max_attempts = max_attempts or config.LLM_MAX_ATTEMPTS
        self._sleep = sleep
        self._client = None
        self.retries = 0
        self.retry_wait_s = 0.0
        self.api_seconds = 0.0
        self.calls = 0

    def _ensure_client(self):
        if self._client is None:
            try:
                from openai import OpenAI
            except ImportError:
                raise LLMError("openai package not installed") from None
            key = resolve_api_key(self.api_key_env, "OpenAI")
            self._client = OpenAI(api_key=key, base_url=self.base_url)
        return self._client

    def complete(self, prompt, *, system=None, schema=None):
        client = self._ensure_client()
        self.calls += 1
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        request = {"model": self.model, "messages": messages, "max_tokens": self.max_tokens}
        if schema is not None:
            request["response_format"] = {"type": "json_object"}

        response = self._timed(lambda: retry_api_call(
            lambda: client.chat.completions.create(**request),
            provider="OpenAI", attempts=self.max_attempts, sleep=self._sleep,
            on_retry=self._record_retry,
        ))
        text = response.choices[0].message.content
        if not text or not text.strip():
            raise LLMError("OpenAI returned no text")
        return text


def make_openai_client(**overrides):
    return OpenAILLMClient(**overrides)
