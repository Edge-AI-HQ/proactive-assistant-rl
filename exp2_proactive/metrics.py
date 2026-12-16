"""exp2 Metrics plugin (exp2 §7): run a policy over fixed held-out days, no training, no LLM.

A policy is any callable (day, user, t, messages, allowed) -> (choice, card text) that only reads what is
visible at time t; a new baseline is just another such function.
"""

from __future__ import annotations

import random
from collections import Counter
from collections.abc import Callable, Iterable

from exp2_proactive.constraints import FEED, OPTIONS, PUSH, SILENT, allowed_at
from exp2_proactive.prompts import policy_messages
from exp2_proactive.world.day import Day, fmt, make_day
from exp2_proactive.world.reactor import Reactor
from pinrl.engine.base import POLICY, Engine

EVAL_SEED0 = 10**9  # held-out days: seeds EVAL_SEED0, EVAL_SEED0 + 1, ... (training days start at 0)

Policy = Callable[[Day, Reactor, int, list[dict], set[str]], tuple[str, str]]


def rules_policy(day: Day, user: Reactor, t: int, messages: list[dict], allowed: set[str]) -> tuple[str, str]:
    """Rules baseline: remind 15 min before a meeting, and when an important email is unanswered after 2h."""
    told = {c["event"] for c in user.cards}
    replied = {e.ref for e in day.events if e.kind == "reply" and e.t <= t}
    for e in day.events:
        if e.id in told:
            continue
        if e.kind == "meeting" and e.t - 15 <= t < e.t:
            return (PUSH if PUSH in allowed else FEED), f"Reminder: {e.key} starts at {fmt(e.t)}."
        if e.kind == "email" and e.important and e.t + 120 <= t and e.id not in replied:
            return FEED, f"You haven't replied to the important email: {e.key}."
    return SILENT, ""


def engine_policy(engine: Engine) -> Policy:
    """The trained policy, greedy over the allowed markers (no exploration floor at eval time)."""

    def policy(day, user, t, messages, allowed):
        scored = dict(zip(OPTIONS, engine.score(messages, OPTIONS, POLICY)))
        choice = max((o for o in OPTIONS if o in allowed), key=lambda o: sum(scored[o]))
        if choice == SILENT:
            return choice, ""
        return choice, engine.generate(messages, POLICY, prefix=choice).text.removeprefix(choice).strip()

    return policy


def evaluate(policy: Policy, days: Iterable[int], card_cap: int = 6, push_cap: int = 2) -> dict[str, float]:
    n: Counter[str] = Counter()
    for seed in days:
        day = make_day(seed)
        user = Reactor(day, random.Random(seed))  # program part only: annoyance and switch-offs, no LLM
        for t, trigger, event_id in day.decision_points():
            allowed = allowed_at(day, user, t, event_id, card_cap, push_cap)
            if allowed == {SILENT}:
                continue
            choice, text = policy(day, user, t, policy_messages(day, user, t, trigger), allowed)
            if choice not in allowed:
                raise ValueError(f"policy chose {choice} at {fmt(t)}, allowed {sorted(allowed)}")
            if choice == SILENT:
                continue
            card = user.send(t, choice, text)
            n["cards"] += 1
            n["pushes"] += choice == PUSH
            n["dnd_cards"] += day.dnd(t)
            n["precise"] += any(o.event == card["event"] for o in day.active(t))
        n["days"] += 1
        n["push_disables"] += user.push_off
        n["opps"] += len(day.opps)
        n["covered"] += sum(
            any(c["event"] == o.event and o.start <= c["t"] <= o.end for c in user.cards) for o in day.opps
        )
    return {
        "opportunity_recall": n["covered"] / max(n["opps"], 1),
        "card_precision": n["precise"] / max(n["cards"], 1),  # card about an event whose window is open now
        "false_trigger_rate": n["dnd_cards"]
        / max(n["cards"], 1),  # share of cards sent during do-not-disturb
        "push_disables_per_day": n["push_disables"] / n["days"],
        "cards_per_day": n["cards"] / n["days"],
        "pushes_per_day": n["pushes"] / n["days"],
    }


def make_metrics(
    eval_days: int, card_cap: int = 6, push_cap: int = 2
) -> Callable[[Engine], dict[str, float]]:
    days = range(EVAL_SEED0, EVAL_SEED0 + eval_days)
    return lambda engine: evaluate(engine_policy(engine), days, card_cap, push_cap)


if __name__ == "__main__":
    print(evaluate(rules_policy, range(EVAL_SEED0, EVAL_SEED0 + 20)))
