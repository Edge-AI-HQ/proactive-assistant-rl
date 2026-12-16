"""exp2 Source plugin: walk simulated days with the policy and hand over samples whose feedback window closed.

Each decision: score the three markers, sample among the allowed ones with a probability floor (exp2 §6.2),
and if a card was chosen, let the policy write it after the forced marker. Spans: the marker tokens are the
decision span, the card text the content span (exp2 §4.2).
"""

from __future__ import annotations

import math
import random

from exp2_proactive.constraints import OPTIONS, SILENT, allowed_at
from exp2_proactive.prompts import policy_messages
from exp2_proactive.world.day import Opp, make_day
from exp2_proactive.world.reactor import Reactor
from pinrl.core.choice import sample_choice
from pinrl.core.types import Sample, Span
from pinrl.engine.base import POLICY, Engine, chat_prompt_ids
from pinrl.llm import LLM, LLMError
from pinrl.obs import RunLog

MAX_DAYS_PER_COLLECT = 10  # bounded, so a source whose samples all fail cannot spin forever


class SimWorldSource:
    def __init__(
        self,
        tokenizer,
        user_llm: LLM,
        log: RunLog,
        seed: int = 0,
        p_min: float = 0.05,
        card_cap: int = 6,
        push_cap: int = 2,
        feedback_window: int = 180,
        p_complain: float = 0.3,
    ):
        self.tokenizer, self.user_llm, self.log = tokenizer, user_llm, log
        self.rng = random.Random(seed)
        self.next_day = seed * 100_000  # training days; held-out eval days start at metrics.EVAL_SEED0
        self.p_min, self.card_cap, self.push_cap = p_min, card_cap, push_cap
        self.window, self.p_complain = feedback_window, p_complain

    def collect(self, engine: Engine, n: int) -> list[Sample]:
        out: list[Sample] = []
        for _ in range(MAX_DAYS_PER_COLLECT):
            out += self.run_day(engine, self.next_day)
            self.next_day += 1
            if len(out) >= n:
                break
        return out

    def run_day(self, engine: Engine, seed: int) -> list[Sample]:
        day = make_day(seed)
        user = Reactor(day, random.Random(seed), self.user_llm)
        out, silent = [], []
        for t, trigger, event_id in day.decision_points():
            allowed = allowed_at(day, user, t, event_id, self.card_cap, self.push_cap)
            if allowed == {SILENT}:  # nothing to decide; not a sample
                self.log.count("forced_silent")
                continue
            messages = policy_messages(day, user, t, trigger)
            s = self.decide(engine, messages, allowed)
            s.sample_id, s.episode_id = f"day{seed}-{t:04d}", f"day{seed}"
            s.meta.update(
                t=t, trigger=trigger, record_24h=[{"t": c["t"], "channel": c["channel"]} for c in user.cards]
            )
            self.log.count(f"choice/{s.meta['choice']}")
            self.log.count("masked", len(allowed) < len(OPTIONS))
            if s.meta["choice"] == SILENT:
                silent.append((s, day.active(t)))
                continue
            card = user.send(t, s.meta["choice"], s.meta["card"])
            try:
                user.react(card, self.window)
            except LLMError:
                self.log.count("dropped_user_llm")
                continue
            s.feedback = card["feedback"]
            out.append(s)
        # ponytail: reactions are resolved at send time, so running the whole day closes every feedback window
        # before anything is released; an event queue would release samples mid-day
        for s, opps in silent:
            s.feedback = [self.backfill(s.meta["t"], opps, user.cards)]
        return out + [s for s, _ in silent]

    def decide(self, engine: Engine, messages: list[dict], allowed: set[str]) -> Sample:
        scored = dict(zip(OPTIONS, engine.score(messages, OPTIONS, POLICY)))
        logps = {o: sum(lp) for o, lp in scored.items()}  # a marker split into tokens: chain rule
        choice, probs = sample_choice(logps, allowed, self.p_min, self.rng)
        n = len(scored[choice])
        # behavior logprobs record what was actually sampled: the masked, floored probability on the first
        # marker token, 0 on the rest of the marker (the marker is one decision)
        decision_lp = [math.log(probs[choice])] + [0.0] * (n - 1)
        if choice == SILENT:
            prompt_ids = chat_prompt_ids(self.tokenizer, messages)
            response_ids = self.tokenizer.encode(SILENT, add_special_tokens=False)
            behavior, spans, text = decision_lp, [Span(0, n, "decision")], ""
        else:
            g = engine.generate(messages, POLICY, prefix=choice)
            prompt_ids, response_ids = g.prompt_ids, g.response_ids
            behavior = decision_lp + g.logprobs[n:]
            spans = [Span(0, n, "decision"), Span(n, len(response_ids), "content")]
            text = g.text.removeprefix(choice).strip()
        return Sample(
            sample_id="",
            episode_id="",
            policy_version=engine.version,
            prompt_ids=prompt_ids,
            response_ids=response_ids,
            behavior_logprobs=behavior,
            messages=messages,
            spans=spans,
            choice_probs=probs,
            meta={"choice": choice, "card": text, "option_logps": logps},
        )

    def backfill(self, t: int, opps: list[Opp], cards: list[dict]) -> dict:
        """A silent decision inside an opportunity window, and no card about it before the window closed: a
        missed opportunity (#15, sometimes with a complaint, #16). Otherwise nothing happened (#14, no
        training signal)."""
        for o in opps:
            if not any(c["event"] == o.event and c["t"] <= o.end for c in cards):
                complain = self.rng.random() < self.p_complain
                text = f"Why didn't you remind me? ({o.why})" if complain else None
                row = 16 if complain else 15
                return {
                    "t": o.end,
                    "type": "missed",
                    "row": row,
                    "event": o.event,
                    "why": o.why,
                    "text": text,
                }
        return {"t": t, "type": "nothing", "row": 14}
