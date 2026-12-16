"""Local engine: generates with the trainer's own PEFT model, so no weight sync is needed."""

from __future__ import annotations

import contextlib

import torch
from transformers import GenerationConfig

from pinrl.engine.base import Generation, chat_prompt_ids


class HFEngine:
    def __init__(self, model, tokenizer, max_new_tokens: int = 512):
        self.model = model  # a peft.PeftModel; adapter=None runs with the adapter disabled
        self.tokenizer = tokenizer
        self.version = 0
        # Plain sampling at temperature 1 with no top-k/top-p/penalties, so the behavior logprobs equal
        # the raw model distribution the trainer computes. generate() is called with use_model_defaults=False:
        # otherwise transformers >= 4.50 replaces every field left at its library default (temperature 1,
        # top_p 1, no repetition penalty) with the checkpoint's generation_config, e.g. 0.6 / 0.95 / 1.1.
        self.gen_config = GenerationConfig(
            do_sample=True,
            temperature=1.0,
            top_k=0,
            top_p=1.0,
            max_new_tokens=max_new_tokens,
            pad_token_id=tokenizer.eos_token_id if tokenizer.pad_token_id is None else tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    def _adapter(self, adapter: str | None):
        return contextlib.nullcontext() if adapter else self.model.disable_adapter()

    @torch.no_grad()
    def generate(self, messages: list[dict], adapter: str | None, prefix: str | None = None) -> Generation:
        prompt_ids = chat_prompt_ids(self.tokenizer, messages)
        prefix_ids = self.tokenizer.encode(prefix, add_special_tokens=False) if prefix else []
        prefix_logp = self._token_logprobs(prompt_ids, prefix_ids, adapter) if prefix_ids else []
        device = self.model.device
        input_ids = torch.tensor([prompt_ids + prefix_ids], device=device)
        with self._adapter(adapter):
            out = self.model.generate(
                input_ids=input_ids,
                attention_mask=torch.ones_like(input_ids),
                generation_config=self.gen_config,
                use_model_defaults=False,
                output_logits=True,
                return_dict_in_generate=True,
            )
        new_ids = out.sequences[0, input_ids.shape[1] :].tolist()
        logits = torch.stack(out.logits, dim=1)[0].float()  # [T, V], raw (pre-sampling) logits
        logp = torch.log_softmax(logits, -1).gather(1, torch.tensor(new_ids, device=device)[:, None])
        response_ids = prefix_ids + new_ids  # batch size 1: no padding; a final EOS stays and is trained on
        return Generation(
            prompt_ids=prompt_ids,
            response_ids=response_ids,
            logprobs=prefix_logp + logp.squeeze(1).tolist(),
            text=self.tokenizer.decode(response_ids, skip_special_tokens=True),
        )

    @torch.no_grad()
    def score(self, messages: list[dict], continuations: list[str], adapter: str | None) -> list[list[float]]:
        prompt_ids = chat_prompt_ids(self.tokenizer, messages)
        return [
            self._token_logprobs(prompt_ids, self.tokenizer.encode(c, add_special_tokens=False), adapter)
            for c in continuations
        ]

    def _token_logprobs(self, prompt_ids: list[int], cont_ids: list[int], adapter: str | None) -> list[float]:
        ids = torch.tensor([prompt_ids + cont_ids], device=self.model.device)
        with self._adapter(adapter):
            # only the positions that predict the continuation: no full-vocab logits over the prompt
            logits = self.model(input_ids=ids, logits_to_keep=len(cont_ids) + 1).logits[0, :-1].float()
        target = torch.tensor(cont_ids, device=ids.device)[:, None]
        return torch.log_softmax(logits, -1).gather(1, target).squeeze(1).tolist()

    def load_adapter(self, path: str, name: str) -> None:
        self.version += 1  # weights are shared with the trainer: nothing to load
