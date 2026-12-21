"""One text-in/text-out interface for every LLM role: simulated users, RM, evaluator (engineering-plan §2.3).

A transient failure raises LLMError: callers drop the sample and count it, and a failed call never turns into
a reward of 0. A configuration error (bad key, unknown model) raises LLMConfigError and stops the run.
"""

from __future__ import annotations

import json
import os
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from typing import Protocol, TypeVar

from pinrl.engine.base import Engine, EngineError

T = TypeVar("T")
R = TypeVar("R")


class LLMError(Exception):
    """Transient failure (timeout, rate limit, overload, refusal, empty output): drop the sample and count it."""


class LLMConfigError(RuntimeError):
    """Not transient (bad key, no credit, unknown model or URL): the run must stop instead of dropping."""


CONFIG_STATUS = {401, 402, 403, 404}  # every request would fail the same way: stop the run
RETRY_STATUS = {408, 409, 429}  # and every 5xx; any other 4xx (e.g. 400 for one over-long request) is dropped


class LLM(Protocol):
    def complete(self, messages: list[dict], system: str | None = None, max_tokens: int = 1024) -> str: ...


class AnthropicLLM:
    """Claude via the official SDK. No temperature/top_p/top_k: current models reject them."""

    def __init__(self, model: str, max_retries: int = 3, timeout: float = 120.0):
        import anthropic

        self._anthropic = anthropic
        self.client = anthropic.Anthropic(max_retries=max_retries, timeout=timeout)
        self.model = model

    def complete(self, messages: list[dict], system: str | None = None, max_tokens: int = 1024) -> str:
        kwargs = {"model": self.model, "max_tokens": max_tokens, "messages": messages}
        if system:
            kwargs["system"] = system
        a = self._anthropic
        try:
            resp = self.client.messages.create(**kwargs)
        except (a.AuthenticationError, a.PermissionDeniedError, a.NotFoundError) as e:
            raise LLMConfigError(f"{type(e).__name__}: {e}") from e
        except a.APIError as e:  # includes BadRequestError: one bad request is dropped, not fatal
            raise LLMError(f"{type(e).__name__}: {e}") from e
        if resp.stop_reason == "refusal":
            raise LLMError("refusal")
        text = "".join(b.text for b in resp.content if b.type == "text").strip()
        if not text:
            raise LLMError(f"empty output (stop_reason={resp.stop_reason})")
        return text


class EngineLLM:
    """A self-hosted model through the engine with the adapter off (the frozen base, e.g. the default RM)."""

    def __init__(self, engine: Engine):
        self.engine = engine
        self._lock = threading.Lock()  # ponytail: HFEngine is single-stream; vLLM could drop this lock

    def complete(self, messages: list[dict], system: str | None = None, max_tokens: int = 1024) -> str:
        msgs = ([{"role": "system", "content": system}] if system else []) + messages
        try:
            with self._lock:
                text = self.engine.generate(msgs, adapter=None).text.strip()
        except EngineError as e:  # an infrastructure failure, same as an API error; bugs still propagate
            raise LLMError(str(e)) from e
        if not text:
            raise LLMError("empty output")
        return text


class OpenAICompatLLM:
    """Any OpenAI-compatible chat endpoint: DeepSeek, a vLLM server (self-hosted RM), or another vendor (the
    evaluator must come from a different vendor than the simulated user and the RM, exp1 §2.3). Stdlib HTTP only.

    extra_body is merged into every request, for vendor switches such as DeepSeek's
    {"thinking": {"type": "disabled"}}: with thinking on, reasoning eats max_tokens and the reply comes back empty.
    """

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key_env: str | None = None,
        timeout: float = 120.0,
        max_retries: int = 3,
        extra_body: dict | None = None,
    ):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model = model
        self.api_key = os.environ.get(api_key_env, "") if api_key_env else ""
        if api_key_env and not self.api_key:
            raise LLMConfigError(f"environment variable {api_key_env} is not set")
        self.timeout = timeout
        self.max_retries = max_retries
        self.extra_body = extra_body or {}

    def complete(self, messages: list[dict], system: str | None = None, max_tokens: int = 1024) -> str:
        msgs = ([{"role": "system", "content": system}] if system else []) + messages
        body = json.dumps(
            {**self.extra_body, "model": self.model, "messages": msgs, "max_tokens": max_tokens}
        ).encode()
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        for attempt in range(self.max_retries + 1):
            try:
                req = urllib.request.Request(self.url, data=body, headers=headers)
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    text = (json.loads(resp.read())["choices"][0]["message"]["content"] or "").strip()
                if not text:
                    raise LLMError("empty output")
                return text
            except urllib.error.HTTPError as e:
                error = f"HTTP {e.code}: {e.read()[:200]!r}"
                if e.code in CONFIG_STATUS:
                    raise LLMConfigError(error) from e
                if (e.code < 500 and e.code not in RETRY_STATUS) or attempt == self.max_retries:
                    raise LLMError(error) from e
            except (urllib.error.URLError, TimeoutError, KeyError, json.JSONDecodeError) as e:
                if attempt == self.max_retries:
                    raise LLMError(f"{type(e).__name__}: {e}") from e
            time.sleep(2**attempt)
        raise AssertionError("unreachable")


def make_llm(spec: dict, engine: Engine | None = None) -> LLM:
    """spec from config: {provider: anthropic, model} | {provider: openai_compat, base_url, model,
    api_key_env, extra_body} | {provider: engine} (the frozen base through the policy engine)."""
    provider = spec["provider"]
    if provider == "anthropic":
        return AnthropicLLM(spec["model"])
    if provider == "openai_compat":
        return OpenAICompatLLM(
            spec["base_url"], spec["model"], spec.get("api_key_env"), extra_body=spec.get("extra_body")
        )
    if provider == "engine":
        if engine is None:
            raise ValueError("provider 'engine' needs an engine")
        return EngineLLM(engine)
    raise ValueError(f"unknown LLM provider {provider!r}")


def parallel_map(fn: Callable[[T], R], items: Iterable[T], workers: int = 8) -> list[R | Exception]:
    """Like map, in threads; a failed item yields its exception instead of raising.

    workers=1 runs inline in the calling thread (the local HFEngine is single-stream)."""

    def safe(x: T) -> R | Exception:
        try:
            return fn(x)
        except Exception as e:  # noqa: BLE001 - the point of this helper: hand every failure to the caller
            return e

    if workers <= 1:
        return [safe(x) for x in items]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(safe, items))
