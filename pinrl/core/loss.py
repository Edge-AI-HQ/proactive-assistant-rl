"""Clipped policy-gradient loss with truncated importance sampling (exp1 §3.4)."""

from __future__ import annotations

import torch


def policy_loss(
    new_logp: torch.Tensor,
    old_logp: torch.Tensor,
    adv: torch.Tensor,
    spans: list[tuple[int, int]],
    eps_lo: float = 0.2,
    eps_hi: float = 0.28,
    is_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    """Loss for ONE sample: -sum over spans of mean_{t in span} w_t * min(rho * A, clip(rho) * A).

    Each span is averaged over its own tokens and spans are added, so a short span (exp2's decision marker)
    counts as much as a long one whatever else the sample holds; exp1's single span is the plain token mean.
    Tokens outside every span are ignored. The caller averages over samples.
    is_weight: detached truncated importance weights min(pi_old / pi_behavior, cap); None means 1.
    With one update per batch, old_logp = new_logp.detach(), rho == 1 and this is -sum_span mean(w * A * log pi).
    """
    ratio = torch.exp(new_logp - old_logp)
    surrogate = torch.minimum(ratio * adv, ratio.clamp(1 - eps_lo, 1 + eps_hi) * adv)
    if is_weight is not None:
        surrogate = surrogate * is_weight
    return -sum((surrogate[a:b].mean() for a, b in spans if b > a), new_logp.new_zeros(()))


def truncated_is_weight(old_logp: torch.Tensor, behavior_logp: torch.Tensor, cap: float) -> torch.Tensor:
    """min(pi_old / pi_behavior, cap) per token: corrects for samples drawn by a slightly different policy
    (a stale version carried over a step, a replayed sample, or bf16 numerics in the inference engine)."""
    return torch.exp(old_logp - behavior_logp).clamp(max=cap).detach()
