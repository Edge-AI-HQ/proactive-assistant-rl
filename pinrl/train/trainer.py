"""LoRA trainer: student/teacher forward passes, hint selection, one update per batch (exp1 §3)."""

from __future__ import annotations

import contextlib
import logging
import time
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from pinrl.config import Config
from pinrl.core.advantage import token_advantages
from pinrl.core.hint_select import topk_overlap
from pinrl.core.loss import policy_loss, truncated_is_weight
from pinrl.core.types import Sample
from pinrl.engine.base import chat_prompt_ids

logger = logging.getLogger("pinrl")

HINT_TEMPLATE = "{content}\n\n[Hint] {hint}"  # the teacher sees the context with the hint appended


def pick_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def wrap_lora(base_model, cfg: Config):
    model = get_peft_model(
        base_model,
        LoraConfig(
            r=cfg.lora_r,
            lora_alpha=cfg.lora_alpha,
            target_modules=cfg.lora_targets,
            lora_dropout=0.0,
            task_type="CAUSAL_LM",
        ),
    )
    trainable, total = model.get_nb_trainable_parameters()
    # exp1 §6.0: a target list that misses layers does not raise, so always check this number
    logger.info(
        "LoRA trainable params: %s of %s (%.3f%%)", f"{trainable:,}", f"{total:,}", 100 * trainable / total
    )
    return model


def load_policy(cfg: Config):
    tokenizer = AutoTokenizer.from_pretrained(cfg.model)
    base = AutoModelForCausalLM.from_pretrained(cfg.model, torch_dtype=getattr(torch, cfg.dtype))
    return wrap_lora(base.to(pick_device(cfg.device)), cfg), tokenizer


def with_hint(messages: list[dict], hint: str) -> list[dict]:
    last = messages[-1]
    return [*messages[:-1], {**last, "content": HINT_TEMPLATE.format(content=last["content"], hint=hint)}]


class Trainer:
    def __init__(self, model, tokenizer, cfg: Config):
        self.model = model
        self.tokenizer = tokenizer
        self.cfg = cfg
        self.params = [p for p in model.parameters() if p.requires_grad]
        self.opt = torch.optim.AdamW(self.params, lr=cfg.lr)

    def _forward(self, prompt_ids: list[int], response_ids: list[int], adapter: bool, k: int):
        """log pi(y_t | x, y_<t) for every response token, plus the top-k token ids at each position."""
        ids = torch.tensor([prompt_ids + response_ids], device=self.model.device)
        ctx = contextlib.nullcontext() if adapter else self.model.disable_adapter()
        with ctx:
            # only the positions that predict the continuation: no full-vocab logits over the prompt
            logits = self.model(input_ids=ids, logits_to_keep=len(response_ids) + 1).logits[0, :-1].float()
        target = torch.tensor(response_ids, device=ids.device)[:, None]
        logp = torch.log_softmax(logits, -1).gather(1, target).squeeze(1)
        topk = logits.topk(k, dim=-1).indices.detach() if k else None
        return logp, topk

    @torch.no_grad()
    def _teacher_logp(self, s: Sample, student_topk: torch.Tensor | None) -> torch.Tensor:
        """Per span: pick the candidate hint with the largest top-k overlap (exp1 §3.2); fill its logprobs."""
        teacher = torch.zeros(len(s.response_ids), device=self.model.device)
        cache: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}  # one forward per distinct hint
        for span in s.spans:
            candidates = [span.hint] if span.hint else span.hints
            if not candidates:
                continue
            best = None
            for h in candidates:
                if h not in cache:
                    prompt = chat_prompt_ids(self.tokenizer, with_hint(s.messages, h))
                    cache[h] = self._forward(
                        prompt, s.response_ids, adapter=self.cfg.teacher == "policy", k=self.cfg.hint_topk
                    )
                _, t_topk = cache[h]
                o = topk_overlap(student_topk[span.start : span.end], t_topk[span.start : span.end])
                if best is None or o > best[0]:
                    best = (o, h)
            span.hint = best[1]
            teacher[span.start : span.end] = cache[best[1]][0][span.start : span.end]
        return teacher

    def step(self, samples: list[Sample]) -> dict[str, float]:
        cfg = self.cfg
        self.model.eval()  # no dropout anywhere: trainer logprobs must match the engine's
        n = len(samples)
        loss_sum = adv_sum = logp_gap = is_sum = tokens = hinted = 0.0
        gap_tokens = 0
        t_teacher = 0.0
        for s in samples:
            needs_teacher = cfg.w_opd != 0 and any(sp.hints or sp.hint for sp in s.spans)
            new_logp, s_topk = self._forward(
                s.prompt_ids, s.response_ids, adapter=True, k=cfg.hint_topk if needs_teacher else 0
            )
            old_logp = new_logp.detach()  # one update per batch: pi_old is the current weights
            teacher = None
            if needs_teacher:
                t0 = time.perf_counter()
                teacher = self._teacher_logp(s, s_topk)
                t_teacher += time.perf_counter() - t0
                hinted += 1
            adv = token_advantages(s, old_logp, teacher, cfg.w_rl, cfg.w_opd, cfg.clip_c)
            # Sampled tokens only: decision markers (exp2) carry the masked, floored choice probability by
            # design, not the model's logprob, so they get no importance weight and no agreement check.
            behavior = torch.tensor(s.behavior_logprobs, device=old_logp.device)
            sampled = torch.ones_like(old_logp, dtype=torch.bool)
            for sp in s.spans:
                if sp.kind == "decision":
                    sampled[sp.start : sp.end] = False
            is_weight = torch.where(sampled, truncated_is_weight(old_logp, behavior, cfg.tis_cap), 1.0)
            spans = [(sp.start, sp.end) for sp in s.spans]
            loss = policy_loss(new_logp, old_logp, adv, spans, cfg.eps_lo, cfg.eps_hi, is_weight) / n
            loss.backward()
            loss_sum += loss.item()
            adv_sum += adv.mean().item()
            logp_gap += (old_logp - behavior).abs()[sampled].sum().item()
            is_sum += is_weight[sampled].sum().item()
            gap_tokens += int(sampled.sum())
            tokens += len(s.response_ids)
        grad_norm = torch.nn.utils.clip_grad_norm_(self.params, cfg.grad_clip).item()
        self.opt.step()
        self.opt.zero_grad(set_to_none=True)
        return {
            "loss": loss_sum,
            "adv_mean": adv_sum / n,
            "grad_norm": grad_norm,
            # engine vs trainer: should stay near 0, else the two loaded different weights (exp1 §3.4)
            "logp_gap": logp_gap / max(gap_tokens, 1),
            # mean truncated importance weight on sampled tokens: 1 when the samples are on-policy
            "is_weight": is_sum / max(gap_tokens, 1),
            "hinted_frac": hinted / n,
            "tokens_per_sample": tokens / n,
            "time_teacher": t_teacher,
        }

    def export(self, path: Path) -> str:
        """Saves the LoRA; returns an absolute path, since the vLLM server resolves it from its own cwd."""
        self.model.save_pretrained(str(path))
        return str(Path(path).resolve())
