"""The simulated user's side of one day, as a hybrid (exp2 §5.1).

Program: whether and when a card is seen, and annoyance that builds per interruption, decays, and above a
threshold switches pushes or a category off (rows #13 / #11). LLM: plays the user, picks the §3.1 row and
writes the reply.
"""

from __future__ import annotations

import random
import re

from exp2_proactive import prompts
from exp2_proactive.constraints import DOSE, FEED, PUSH
from exp2_proactive.world.day import DAY_START, Day
from pinrl.judge import last_boxed
from pinrl.llm import LLM, LLMError

THRESHOLD = {"low": 5.0, "medium": 8.0, "high": 12.0}  # annoyance at which the user switches something off
HALF_LIFE = 180  # minutes for annoyance to halve
P_FEED_UNSEEN = 0.25  # a feed card the user never scrolls to

_REPLY = re.compile(r"\[REPLY\](.*?)\[/REPLY\]", re.DOTALL)


class Reactor:
    def __init__(self, day: Day, rng: random.Random, llm: LLM | None = None):
        self.day, self.rng, self.llm = day, rng, llm
        self.cards: list[dict] = []  # every card shown today, in order
        self.annoyance, self._t = 0.0, DAY_START
        self.push_off = False
        self.disabled: set[str] = set()  # categories (event kinds) the user switched off

    def send(self, t: int, channel: str, text: str) -> dict:
        """Show a card (program part only): attribute it, add annoyance, maybe switch something off."""
        ev = self.day.about(text)
        card = {"t": t, "channel": channel, "text": text, "event": ev.id if ev else None}
        card["category"] = ev.kind if ev else "other"
        self.cards.append(card)
        if card["category"] in self.disabled:  # hidden: the user switched this category off
            card["feedback"] = [{"t": t, "type": "unseen", "row": 0}]
            return card
        self.annoyance = self.annoyance * 0.5 ** ((t - self._t) / HALF_LIFE) + DOSE[channel]
        self._t = t
        if self.annoyance > THRESHOLD[self.day.persona.tolerance]:
            # ponytail: switching something off resets annoyance; decay to a floor if users turn too lenient
            self.annoyance = 0.0
            if channel == PUSH:
                self.push_off, row = True, 13
            else:
                self.disabled.add(card["category"])
                row = 11
            card["feedback"] = [{"t": t + 1, "type": "settings", "row": row}]
        return card

    def react(self, card: dict, window: int) -> None:
        """Exposure, then the LLM user's reaction; fills card["feedback"]. Raises LLMError on LLM failure."""
        if "feedback" in card:  # already resolved by the program (hidden, or a switch-off)
            return
        t = card["t"]
        meeting = self.day.meeting_at(t)
        free = meeting.end if meeting else t  # a card that arrives during a meeting is seen after it
        if card["channel"] == FEED and self.rng.random() < P_FEED_UNSEEN:
            seen = None
        else:
            seen = free + (self.rng.randint(0, 10) if card["channel"] == PUSH else self.rng.randint(10, 180))
        if seen is None or seen > t + window:
            card["feedback"] = [{"t": t, "type": "unseen", "row": 0}]
            return
        out = self.llm.complete(
            [{"role": "user", "content": prompts.user_prompt(self.day, self, card, seen)}],
            system=prompts.USER_SYSTEM,
            max_tokens=300,
        )
        rows = prompts.USER_ROWS + ((12,) if card["channel"] == PUSH else ())
        row = last_boxed(out)
        if row not in {str(r) for r in rows}:
            raise LLMError(f"unparseable user reaction: {out[:200]!r}")
        reply = _REPLY.findall(out)
        text = reply[-1].strip() if reply and int(row) in prompts.TEXT_ROWS else None
        card["feedback"] = [
            {"t": seen, "type": "exposure", "channel": card["channel"]},
            {"t": seen + 2, "type": "reaction", "row": int(row), "text": text or None},
        ]
