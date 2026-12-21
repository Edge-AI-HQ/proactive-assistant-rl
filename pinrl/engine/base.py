"""Inference engine contract: two primitives, no knowledge of experiments (engineering-plan §2.3)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

POLICY = "policy"  # adapter name of the policy being trained; adapter=None means the frozen base


def chat_prompt_ids(tokenizer, messages: list[dict]) -> list[int]:
    """The prompt token ids every engine and the trainer use: one tokenization path, never re-tokenized."""
    # enable_thinking is read by Qwen3-style templates and ignored by the rest. return_dict=False: transformers 5
    # returns a BatchEncoding by default, 4.x a list; both return the plain id list with it.
    return tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=True, return_dict=False, enable_thinking=False
    )


class EngineError(Exception):
    """The inference server failed after retries: infrastructure, not a judgment and not a code bug."""


@dataclass
class Generation:
    prompt_ids: list[int]
    response_ids: list[int]
    logprobs: list[float]  # per response token
    text: str  # decoded response


class Engine(Protocol):
    version: int  # policy version currently served; bumped by load_adapter

    def generate(self, messages: list[dict], adapter: str | None) -> Generation: ...

    def load_adapter(self, path: str, name: str) -> None: ...
