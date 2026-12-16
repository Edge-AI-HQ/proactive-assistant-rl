"""Multi-vote LLM judging runtime: parallel votes, parsing, abstention, raw-output logging. No prompts here."""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import TypeVar

from pinrl.llm import LLM, LLMError, parallel_map
from pinrl.obs import RunLog

T = TypeVar("T")

_BOXED = re.compile(r"\\boxed\{([^{}]*)\}")
_HINT = re.compile(r"\[HINT\](.*?)\[/HINT\]", re.DOTALL)


def last_boxed(text: str) -> str | None:
    found = _BOXED.findall(text)
    return found[-1].strip() if found else None


def hint_text(text: str) -> str | None:
    found = _HINT.findall(text)
    return found[-1].strip() if found else None


def vote(
    llm: LLM,
    prompt: str,
    m: int,
    parse: Callable[[str], T | None],
    log: RunLog | None = None,
    tag: str = "",
    system: str | None = None,
    max_tokens: int = 1024,
) -> list[T | None]:
    """m independent judgments in parallel.

    A vote that cannot be parsed abstains (None). If any call itself fails, raise LLMError: the caller drops
    the whole sample (exp1 §4.3), because a failure is not a judgment.
    """
    outs = parallel_map(
        lambda _: llm.complete([{"role": "user", "content": prompt}], system=system, max_tokens=max_tokens),
        range(m),
        workers=m,
    )
    errors = [o for o in outs if isinstance(o, Exception)]
    if log:
        log.write("judge_raw", {"tag": tag, "prompt": prompt, "outputs": [str(o) for o in outs]})
    fatal = [e for e in errors if not isinstance(e, LLMError)]
    if fatal:
        raise fatal[0]  # a config error or a bug: stop, don't drop
    if errors:
        raise LLMError(f"{len(errors)}/{m} judge calls failed: {errors[0]}")
    return [parse(o) for o in outs]
