import io
import json
import urllib.error

import pytest

from pinrl import llm
from pinrl.engine.base import EngineError
from pinrl.llm import EngineLLM, LLMConfigError, LLMError, make_llm

DEEPSEEK = {
    "provider": "openai_compat",
    "base_url": "https://api.deepseek.com",
    "model": "deepseek-flash",
    "api_key_env": "TEST_LLM_KEY",
    "extra_body": {"thinking": {"type": "disabled"}},
}


def test_openai_compat_sends_extra_body_and_key(monkeypatch):
    monkeypatch.setenv("TEST_LLM_KEY", "k")
    sent = {}

    def fake_urlopen(req, timeout):
        sent["url"] = req.full_url
        sent["auth"] = req.get_header("Authorization")
        sent["body"] = json.loads(req.data)
        reply = {"choices": [{"message": {"content": " DONE "}}]}
        return io.BytesIO(b"\n\n" + json.dumps(reply).encode())  # DeepSeek may send keep-alive blank lines

    monkeypatch.setattr(llm.urllib.request, "urlopen", fake_urlopen)
    text = make_llm(DEEPSEEK).complete([{"role": "user", "content": "hi"}], system="be brief", max_tokens=50)

    assert text == "DONE"
    assert sent["url"] == "https://api.deepseek.com/chat/completions"
    assert sent["auth"] == "Bearer k"
    assert sent["body"]["thinking"] == {"type": "disabled"}
    assert sent["body"]["model"] == "deepseek-flash" and sent["body"]["max_tokens"] == 50
    assert sent["body"]["messages"][0] == {"role": "system", "content": "be brief"}


def test_missing_api_key_stops_the_run(monkeypatch):
    monkeypatch.delenv("TEST_LLM_KEY", raising=False)
    with pytest.raises(LLMConfigError, match="TEST_LLM_KEY"):
        make_llm(DEEPSEEK)


@pytest.mark.parametrize(
    "status,error,calls",
    [
        (400, LLMError, 1),  # one bad request (e.g. too long): drop that sample, don't retry
        (401, LLMConfigError, 1),  # bad key: every request would fail, stop the run
        (404, LLMConfigError, 1),  # unknown model or URL
        (503, LLMError, 4),  # transient: retried, then dropped
    ],
)
def test_http_errors_are_classified(monkeypatch, status, error, calls):
    monkeypatch.setenv("TEST_LLM_KEY", "k")
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)
    seen = []

    def fake_urlopen(req, timeout):
        seen.append(req)
        raise urllib.error.HTTPError(req.full_url, status, "error", {}, io.BytesIO(b"details"))

    monkeypatch.setattr(llm.urllib.request, "urlopen", fake_urlopen)
    with pytest.raises(error, match=f"HTTP {status}"):
        make_llm(DEEPSEEK).complete([{"role": "user", "content": "hi"}])
    assert len(seen) == calls


class BrokenEngine:
    def __init__(self, exc):
        self.exc = exc

    def generate(self, messages, adapter, prefix=None):
        raise self.exc


def test_engine_llm_drops_engine_failures_but_not_bugs():
    with pytest.raises(LLMError):
        EngineLLM(BrokenEngine(EngineError("HTTP 503"))).complete([{"role": "user", "content": "hi"}])
    with pytest.raises(TypeError):
        EngineLLM(BrokenEngine(TypeError("a bug"))).complete([{"role": "user", "content": "hi"}])
