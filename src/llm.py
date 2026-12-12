"""Groq client wrapper: bounded retries, clear error mapping, no key leakage."""
from __future__ import annotations

import time
from typing import Any, Callable, Optional

from src.exceptions import (InvalidAPIKeyError, LLMConnectionError, LLMError, MissingAPIKeyError,
                            ModelUnavailableError, RateLimitedError)
from src.utils import get_logger

log = get_logger(__name__)


class GroqLLM:
    """Thin wrapper around the official Groq SDK.

    `client` can be injected (tests pass a fake). The API key is kept in memory only.
    """

    def __init__(self, api_key: str, model: str, temperature: float = 0.0, max_tokens: int = 1200,
                 timeout: float = 30.0, max_retries: int = 2, client: Any = None,
                 sleep: Callable[[float], None] = time.sleep) -> None:
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.max_retries = max_retries
        self._sleep = sleep
        if client is not None:
            self._client = client
        else:
            if not api_key or not api_key.strip():
                raise MissingAPIKeyError("No Groq API key configured. Add GROQ_API_KEY to your .env file "
                                         "or enter it in the sidebar.")
            from groq import Groq
            self._client = Groq(api_key=api_key.strip(), timeout=timeout, max_retries=0)  # we do our own retries

    def _create(self, messages: list[dict], json_mode: bool):
        kwargs: dict[str, Any] = dict(model=self.model, messages=messages, temperature=self.temperature,
                                      max_completion_tokens=self.max_tokens)
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        if self.model.startswith("openai/gpt-oss"):
            kwargs["extra_body"] = {"reasoning_effort": "low"}  # keeps reasoning tokens (and latency) small
        return self._client.chat.completions.create(**kwargs)

    def complete(self, messages: list[dict], json_mode: bool = True) -> str:
        """Return the model's text. Raises an LLMError subclass on failure."""
        from groq import (APIConnectionError, APIStatusError, AuthenticationError, BadRequestError,
                          NotFoundError, PermissionDeniedError, RateLimitError)
        attempt = 0
        while True:
            try:
                try:
                    resp = self._create(messages, json_mode)
                except BadRequestError as exc:
                    if json_mode and "response_format" in str(exc).lower():
                        resp = self._create(messages, False)  # model lacks JSON mode: parse safely instead
                    else:
                        raise
                content = (resp.choices[0].message.content or "").strip()
                if not content:
                    raise LLMError("The model returned an empty response.")
                return content
            except AuthenticationError as exc:
                raise InvalidAPIKeyError("Groq rejected the API key. Please check GROQ_API_KEY.") from exc
            except PermissionDeniedError as exc:
                raise InvalidAPIKeyError("Groq denied access for this API key or model.") from exc
            except NotFoundError as exc:
                raise ModelUnavailableError(f"The Groq model '{self.model}' is unavailable or has been retired. "
                                            "Set GROQ_MODEL to a supported model.") from exc
            except BadRequestError as exc:
                if "model" in str(exc).lower():
                    raise ModelUnavailableError(f"Groq rejected the model '{self.model}'. "
                                                "Set GROQ_MODEL to a supported model.") from exc
                raise LLMError("Groq rejected the request.") from exc
            except (RateLimitError, APIConnectionError, APIStatusError) as exc:
                transient = isinstance(exc, (RateLimitError, APIConnectionError)) or \
                    getattr(exc, "status_code", 0) >= 500
                if not transient:
                    raise LLMError(f"Groq returned an error (HTTP {getattr(exc, 'status_code', '?')}).") from exc
                if attempt >= self.max_retries:
                    if isinstance(exc, RateLimitError):
                        raise RateLimitedError("Groq rate limit reached. Please wait a moment and try again.") from exc
                    raise LLMConnectionError("Could not reach Groq (network error, timeout or server error). "
                                             "Please try again.") from exc
                delay = 1.5 * (2 ** attempt)
                log.warning("Transient Groq error (%s); retry %d/%d in %.1fs", type(exc).__name__,
                            attempt + 1, self.max_retries, delay)
                self._sleep(delay)
                attempt += 1
