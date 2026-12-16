"""Majority vote and the per-token mixed advantage, split by span (exp1 §3.3, exp2 §4.2)."""

from __future__ import annotations

from collections import Counter

import torch

from pinrl.core.types import Sample


def majority_vote(votes: list[int | None]) -> int | None:
    """Most common vote; a tie at the top counts as 0. None = every vote abstained (caller drops the sample)."""
    valid = [v for v in votes if v is not None]
    if not valid:
        return None
    ranked = Counter(valid).most_common()
    if len(ranked) > 1 and ranked[0][1] == ranked[1][1]:
        return 0
    return ranked[0][0]


def token_advantages(
    sample: Sample,
    old_logp: torch.Tensor,
    teacher_logp: torch.Tensor | None,
    w_rl: float,
    w_opd: float,
    clip_c: float,
) -> torch.Tensor:
    """A_t = w_rl * r_span(t) + w_opd * clip(log pi_T - log pi_old, -C, C) * 1[span(t) has a hint].

    old_logp, teacher_logp: shape [T], detached. teacher_logp[t] must come from the teacher prompted with
    the hint of the span that contains t. Tokens outside every span get advantage 0.
    """
    adv = torch.zeros_like(old_logp)
    for s in sample.spans:
        if s.reward is not None:
            adv[s.start : s.end] += w_rl * s.reward
        if s.hint is not None and w_opd != 0:
            if teacher_logp is None:
                raise ValueError("span has a hint but no teacher logprobs were given")
            d = (teacher_logp[s.start : s.end] - old_logp[s.start : s.end]).clamp(-clip_c, clip_c)
            adv[s.start : s.end] += w_opd * d
    return adv.detach()
