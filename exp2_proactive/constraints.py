"""Hard constraints (exp2 §2.3): decided before the model is called, never learned.

They map the current state to the allowed subset of the three options; SILENT is always allowed.
"""

from __future__ import annotations

SILENT, FEED, PUSH = "SILENT", "[FEED]", "[PUSH]"
OPTIONS = [SILENT, FEED, PUSH]  # the first marker of every policy output (exp2 §4.1)
# interruption cost of each option: dose in the reward (exp2 §3.2), annoyance in the reactor
DOSE = {SILENT: 0, FEED: 1, PUSH: 3}


def allowed(
    *,
    quiet: bool,
    in_meeting: bool,
    cards_today: int,
    pushes_today: int,
    push_on: bool,
    duplicate: bool,
    category_off: bool,
    card_cap: int,
    push_cap: int,
) -> set[str]:
    """Quiet hours, the daily card cap, a duplicate of an already carded event and a category the user
    switched off block every card; a meeting, the daily push cap and disabled pushes block the push."""
    if quiet or duplicate or category_off or cards_today >= card_cap:
        return {SILENT}
    if not push_on or in_meeting or pushes_today >= push_cap:
        return {SILENT, FEED}
    return {SILENT, FEED, PUSH}


def allowed_at(day, user, t: int, event_id: str | None, card_cap: int, push_cap: int) -> set[str]:
    """The constraint state of a running day. `event_id` is the trigger's event: dedupe and categories key on
    it, because the card itself is written only after the decision."""
    cards = user.cards
    return allowed(
        quiet=day.quiet(t),
        in_meeting=day.meeting_at(t) is not None,
        cards_today=len(cards),  # one-day episodes: today == the last 24h
        pushes_today=sum(c["channel"] == PUSH for c in cards),
        push_on=day.persona.push_on and not user.push_off,
        duplicate=event_id is not None and any(c["event"] == event_id for c in cards),
        category_off=event_id is not None and day.event(event_id).kind in user.disabled,
        card_cap=card_cap,
        push_cap=push_cap,
    )
