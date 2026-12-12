import os
from types import SimpleNamespace

import groq
import httpx
import pytest

from src.exceptions import (InvalidAPIKeyError, LLMConnectionError, LLMError, MissingAPIKeyError,
                            ModelUnavailableError, RateLimitedError)
from src.llm import GroqLLM

REQ = httpx.Request("POST", "https://api.groq.com/x")


def status_error(cls, code):
    return cls("boom", response=httpx.Response(code, request=REQ), body=None)


class FakeClient:
    def __init__(self, *outcomes):
        self.outcomes, self.calls = list(outcomes), 0
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kw):
        self.calls += 1
        out = self.outcomes.pop(0)
        if isinstance(out, Exception):
            raise out
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=out))])


def llm(client, retries=2):
    return GroqLLM("k", "openai/gpt-oss-120b", client=client, max_retries=retries, sleep=lambda s: None)


def test_missing_key_raises_clear_error():
    with pytest.raises(MissingAPIKeyError):
        GroqLLM("", "m")


def test_success_and_empty_response():
    assert llm(FakeClient(" hi ")).complete([]) == "hi"
    with pytest.raises(LLMError, match="empty"):
        llm(FakeClient("")).complete([])


def test_invalid_key_and_model_unavailable_not_retried():
    c = FakeClient(status_error(groq.AuthenticationError, 401))
    with pytest.raises(InvalidAPIKeyError):
        llm(c).complete([])
    assert c.calls == 1
    with pytest.raises(ModelUnavailableError):
        llm(FakeClient(status_error(groq.NotFoundError, 404))).complete([])


def test_rate_limit_retries_then_raises():
    c = FakeClient(*[status_error(groq.RateLimitError, 429)] * 3)
    with pytest.raises(RateLimitedError):
        llm(c, retries=2).complete([])
    assert c.calls == 3  # 1 try + 2 bounded retries


def test_transient_failure_recovers():
    c = FakeClient(groq.APIConnectionError(request=REQ), "ok")
    assert llm(c).complete([]) == "ok" and c.calls == 2


def test_timeout_and_server_error_become_connection_error():
    with pytest.raises(LLMConnectionError):
        llm(FakeClient(*[groq.APITimeoutError(request=REQ)] * 3)).complete([])
    with pytest.raises(LLMConnectionError):
        llm(FakeClient(*[status_error(groq.InternalServerError, 500)] * 3)).complete([])


def test_json_mode_fallback_when_unsupported():
    c = FakeClient(status_error(groq.BadRequestError, 400), "text")
    c.outcomes[0] = groq.BadRequestError("response_format not supported", response=httpx.Response(400, request=REQ), body=None)
    assert llm(c).complete([]) == "text"


@pytest.mark.live_groq
@pytest.mark.skipif(not os.getenv("GROQ_API_KEY"), reason="GROQ_API_KEY not set")
def test_live_groq_smoke():
    from src.config import Settings
    s = Settings.from_env()
    out = GroqLLM(s.groq_api_key, s.groq_model, max_tokens=300).complete(
        [{"role": "user", "content": 'Reply with JSON {"ok": true}'}])
    assert "ok" in out
