"""exp2 decision sampling: mask forbidden options, keep a probability floor, sample (exp2 §4.1, §6.2)."""

from __future__ import annotations

import math
import random


def sample_choice(
    logps: dict[str, float], allowed: set[str], p_min: float, rng: random.Random
) -> tuple[str, dict[str, float]]:
    """Returns (chosen option, probability of every option at sampling time).

    Model probabilities are renormalized over the allowed options, then mixed with a uniform floor:
    p = (1 - k * p_min) * p_model + p_min, so every allowed option keeps at least p_min and the total is 1.
    Forbidden options get exactly 0. These probabilities are what the logs must record.
    """
    options = [o for o in logps if o in allowed]
    if not options:
        raise ValueError("no allowed option to choose from")
    if len(options) * p_min > 1:
        raise ValueError(f"p_min={p_min} is too large for {len(options)} options")
    top = max(logps[o] for o in options)
    weights = {o: math.exp(logps[o] - top) for o in options}
    total = sum(weights.values())
    k = len(options)
    probs = {o: ((1 - k * p_min) * weights[o] / total + p_min) if o in weights else 0.0 for o in logps}
    chosen = rng.choices(options, weights=[probs[o] for o in options])[0]
    return chosen, probs
