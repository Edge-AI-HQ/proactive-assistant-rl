"""Cloud engine: a client for a vLLM OpenAI-compatible server on GPU 0 (exp1 §6.2). Stdlib HTTP only.

The server serves the frozen base (model = base name) and the policy LoRA, hot-loaded under a new name every
step (needs VLLM_ALLOW_RUNTIME_LORA_UPDATING=True; see scripts/serve_vllm.sh).

Not yet run (no vLLM on the Mac). On the first cloud run, check `logp_gap` in metrics.jsonl after step 1: it
should be close to 0. If it is not, the server and the trainer disagree (weights, sampling, or logprob mode).
"""

from __future__ import annotations

import json
import logging
import time
import urllib.error
import urllib.request

from pinrl.engine.base import EngineError, Generation, chat_prompt_ids

log = logging.getLogger(__name__)
RETRY_STATUS = {408, 429, 500, 502, 503, 504}


class VLLMEngine:
    def __init__(
        self,
        url: str,
        base_model: str,
        tokenizer,
        max_new_tokens: int = 512,
        timeout: float = 600.0,
        retries: int = 4,
        backoff: float = 2.0,
    ):
        self.url = url.rstrip("/")
        self.base_model = base_model
        self.tokenizer = tokenizer
        self.max_new_tokens = max_new_tokens
        self.timeout = timeout
        self.retries = retries  # a transient server error is retried (backoff, 2x backoff, ...), not fatal
        self.backoff = backoff
        self.version = 0
        self.adapter_name: str | None = (
            None  # None until the first update: the zero-init LoRA equals the base
        )

    def _post(self, path: str, body: dict):
        req = urllib.request.Request(
            self.url + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
        )
        for attempt in range(self.retries + 1):
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    raw = resp.read()
                break
            except urllib.error.HTTPError as e:  # before URLError, its parent class
                error = f"{path}: HTTP {e.code}: {e.read()[:200]!r}"
                if e.code not in RETRY_STATUS or attempt == self.retries:
                    raise EngineError(error) from e
            except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
                error = f"{path}: {type(e).__name__}: {e}"
                if attempt == self.retries:
                    raise EngineError(error) from e
            log.warning(
                "vLLM request failed (attempt %d of %d), retrying: %s", attempt + 1, self.retries + 1, error
            )
            time.sleep(self.backoff * 2**attempt)
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return raw.decode()  # the LoRA endpoints answer in plain text

    def _model(self, adapter: str | None) -> str:
        return self.adapter_name if adapter and self.adapter_name else self.base_model

    def generate(self, messages: list[dict], adapter: str | None, prefix: str | None = None) -> Generation:
        prompt_ids = chat_prompt_ids(self.tokenizer, messages)
        prefix_ids = self.tokenizer.encode(prefix, add_special_tokens=False) if prefix else []
        prefix_logp = self._continuation_logprobs(prompt_ids, prefix_ids, adapter) if prefix_ids else []
        out = self._post(
            "/v1/completions",
            {
                "model": self._model(adapter),
                "prompt": prompt_ids + prefix_ids,
                "max_tokens": self.max_new_tokens,
                # plain sampling, so behavior logprobs match the trainer's raw distribution. Every knob is
                # set explicitly: vLLM fills unset ones from the checkpoint's generation_config
                "temperature": 1.0,
                "top_p": 1.0,
                "top_k": 0,
                "min_p": 0.0,
                "repetition_penalty": 1.0,
                "presence_penalty": 0.0,
                "frequency_penalty": 0.0,
                "logprobs": 0,  # the sampled token's logprob is always returned
                "return_tokens_as_token_ids": True,  # tokens come back as "token_id:<id>"
            },
        )
        lp = out["choices"][0]["logprobs"]
        new_ids = [int(t.split(":", 1)[1]) for t in lp["tokens"]]
        response_ids = prefix_ids + new_ids
        return Generation(
            prompt_ids=prompt_ids,
            response_ids=response_ids,
            logprobs=prefix_logp + [float(x) for x in lp["token_logprobs"]],
            text=self.tokenizer.decode(response_ids, skip_special_tokens=True),
        )

    def score(self, messages: list[dict], continuations: list[str], adapter: str | None) -> list[list[float]]:
        prompt_ids = chat_prompt_ids(self.tokenizer, messages)
        return [
            self._continuation_logprobs(
                prompt_ids, self.tokenizer.encode(c, add_special_tokens=False), adapter
            )
            for c in continuations
        ]

    def _continuation_logprobs(
        self, prompt_ids: list[int], cont_ids: list[int], adapter: str | None
    ) -> list[float]:
        out = self._post(
            "/v1/completions",
            {
                "model": self._model(adapter),
                "prompt": prompt_ids + cont_ids,
                "max_tokens": 1,
                "prompt_logprobs": 0,
            },
        )
        per_token = out["choices"][0]["prompt_logprobs"]  # one entry per prompt token; the first is null
        if len(per_token) != len(prompt_ids) + len(cont_ids):
            raise RuntimeError(f"unexpected prompt_logprobs length {len(per_token)}; check the vLLM version")
        return [float(per_token[len(prompt_ids) + i][str(tid)]["logprob"]) for i, tid in enumerate(cont_ids)]

    def load_adapter(self, path: str, name: str) -> None:
        self.version += 1
        new_name = f"{name}-v{self.version}"  # a fresh name forces a reload from disk
        self._post("/v1/load_lora_adapter", {"lora_name": new_name, "lora_path": path})
        old, self.adapter_name = self.adapter_name, new_name
        if old:
            self._post("/v1/unload_lora_adapter", {"lora_name": old})
