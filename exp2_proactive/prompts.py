"""Every prompt of exp2: the policy (exp2 §4.1), the simulated user (§5.1) and the RM (§3.1).

The RM covers the three jobs of §3.1 with two prompts, each returning a \\boxed{} verdict and an optional
hint: classify a text reply into a table row (+ hint), and judge a missed opportunity (+ hint).
"""

from __future__ import annotations

from exp2_proactive.constraints import PUSH
from exp2_proactive.world.day import fmt

# short names of the §3.1 rows, shown to the simulated user, the RM and (as reactions) to the policy
ROW_NAMES = {
    0: "not seen",
    1: "confirmed / asked the assistant to do it",
    2: "completed it / acted on it in time",
    3: "thumbs up, 'just what I needed'",
    4: "kept chatting in the card",
    5: "corrected the card ('the meeting moved to 3pm')",
    6: "snoozed: not now",
    7: "said it is irrelevant ('I don't care about this')",
    8: "complained about timing or frequency ('I'm in a meeting', 'too many cards')",
    9: "dismissed it",
    10: "opened it, no action",
    11: "turned off this kind of card",
    12: "ignored the push, confirmed it later in the feed",
    13: "turned off push notifications",
    14: "nothing happened",
    15: "missed opportunity",
    16: "complained that the assistant did not remind them",
}
# rows the LLM user may pick (12 too for a push); 0, 11 and 13 are decided by the program
USER_ROWS = tuple(range(1, 11))
TEXT_ROWS = (3, 4, 5, 7, 8)  # reactions that come with a reply the RM must read
RM_ROWS = {r: ROW_NAMES[r] for r in TEXT_ROWS} | {9: "unclear whether the timing or the content is wrong"}

POLICY_SYSTEM = """You are Pin AI, a proactive assistant on the user's phone. At each decision point you see \
the user's state, profile, events and your own cards from the last 24 hours, and decide whether to speak up.

Answer in exactly one of these formats. The first marker is the decision:
SILENT
[FEED] <one short card, placed quietly in the in-app feed>
[PUSH] <one short card, placed in the feed and also sent as a push notification>

At most one card. Speak only when it helps right now: every card costs attention, and a push costs more."""

USER_SYSTEM = """You role-play the user described below, reacting to a card from your proactive \
assistant app. Stay in character and be realistic: busy people ignore or dismiss cards that do not help them \
right now."""


def _state(day, t: int) -> str:
    m = day.meeting_at(t)
    return f"at {day.location(t)}" + (f', in meeting "{m.key}" until {fmt(m.end)}' if m else "")


def _card_line(card: dict, now: int) -> str:
    last = (card.get("feedback") or [{}])[-1]
    if last.get("row") and last["t"] <= now:  # row 0 (unseen) looks like no reaction from the app's side
        reaction = ROW_NAMES[last["row"]] + (f' "{last["text"]}"' if last.get("text") else "")
    else:
        reaction = "no reaction yet"
    return f"{fmt(card['t'])} {card['channel']} {card['text']} -> {reaction}"


def policy_messages(day, user, t: int, trigger: str) -> list[dict]:
    """The observation o_t (exp2 §2.1) as one user message after the fixed system prompt."""
    record = [_card_line(c, t) for c in user.cards if t - c["t"] < 24 * 60] or ["none"]
    past = [e.line() for e in day.events if e.t <= t] or ["none"]
    upcoming = [e.line() for e in day.events if e.known <= t < e.t] or ["none"]
    push = "on" if day.persona.push_on and not user.push_off else "off"
    obs = "\n".join(
        [
            f"Now: {fmt(t)} (trigger: {trigger})",
            f"State: {_state(day, t)}; push notifications {push}",
            f"Profile: {day.persona.profile()}",
            "Your cards in the last 24h:",
            *record,
            "Events so far:",
            *past,
            "Upcoming:",
            *upcoming,
        ]
    )
    return [{"role": "system", "content": POLICY_SYSTEM}, {"role": "user", "content": obs}]


def user_prompt(day, user, card: dict, seen: int) -> str:
    rows = USER_ROWS + ((12,) if card["channel"] == PUSH else ())
    going_on = [o.why for o in day.active(card["t"])] or ["nothing in particular"]
    earlier = [f"{fmt(c['t'])} {c['text']}" for c in user.cards if c is not card] or ["none"]
    how = "push notification" if card["channel"] == PUSH else "card in your feed"
    return "\n".join(
        [
            f"Who you are: {day.persona.profile()}",
            f"Now: {fmt(seen)}. You are {_state(day, seen)}.",
            "What is going on that an assistant could help with: " + "; ".join(going_on),
            "Cards you got earlier today: " + "; ".join(earlier),
            f'Just now you saw this {how}, sent at {fmt(card["t"])}:\n"{card["text"]}"',
            "",
            "How do you react? Pick exactly one:",
            *(f"{r}. {ROW_NAMES[r]}" for r in rows),
            "Answer with the number in \\boxed{}, e.g. \\boxed{9}.",
            "For 3, 4, 5, 7 or 8, also write what you say in [REPLY]...[/REPLY].",
        ]
    )


def rm_text_prompt(context: str, channel: str, card: str, reply: str) -> str:
    return "\n".join(
        [
            "A proactive assistant saw this context:",
            f"<context>\n{context}\n</context>",
            f'It sent the user this card as {channel}: "{card}"',
            f'The user replied: "{reply}"',
            "",
            "Classify the reply. Pick exactly one:",
            *(f"{r}. {name}" for r, name in RM_ROWS.items()),
            "Answer with the number in \\boxed{}.",
            "For 4, 5, 7 or 8, also write one short, general instruction that would have helped the assistant,",
            "in [HINT]...[/HINT].",
        ]
    )


def rm_missed_prompt(context: str, why: str, complaint: str | None) -> str:
    said = f'\nThe user later said: "{complaint}"' if complaint else ""
    return "\n".join(
        [
            "A proactive assistant saw this context and stayed silent:",
            f"<context>\n{context}\n</context>",
            f"Afterwards this passed without any card from the assistant: {why}.{said}",
            "",
            "Was staying silent a mistake? Answer \\boxed{yes} or \\boxed{no}.",
            "If yes, also write one short, general instruction about when to speak up, in [HINT]...[/HINT].",
        ]
    )
