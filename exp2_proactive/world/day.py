"""A seedable simulated day for one user (exp2 §5.1): persona, timeline, opportunity windows, do-not-disturb.

The clock is an int: minutes since midnight. Everything comes from templates and one rng seeded by the day
seed, so the same seed always gives the same day.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

H = 60
DAY_START, DAY_END = 7 * H, 23 * H  # the simulated part of the day

# job: (work start, work end, meeting titles, task titles)
JOBS = {
    "software engineer": (
        9 * H,
        18 * H,
        ["Sprint planning", "Design review", "1:1 with Dana", "Incident postmortem", "Architecture sync"],
        ["Fix the login bug", "Finish the API design doc", "Review the onboarding PR"],
    ),
    "product manager": (
        8 * H + 30,
        17 * H + 30,
        ["Roadmap review", "Customer call with Acme", "Launch go/no-go", "1:1 with Sam", "Pricing workshop"],
        ["Send the launch brief", "Update the Q3 roadmap", "Prepare the board slides"],
    ),
    "sales rep": (
        8 * H,
        17 * H,
        [
            "Demo for Globex",
            "Pipeline review",
            "Lunch with Initech",
            "Contract call with Umbrella",
            "Team standup",
        ],
        ["Send the Globex proposal", "Log calls in the CRM", "Renew the Initech quote"],
    ),
}
SENDERS = ["Alice", "Bob", "Chen", "Priya", "Marco", "Olga"]
SUBJECTS = [
    "Q3 budget sign-off",
    "Offsite agenda",
    "Contract redlines",
    "Hiring loop feedback",
    "Invoice overdue",
    "Weekend plans",
    "Newsletter",
    "Expense policy update",
]
ITEMS = ["running shoes", "phone charger", "coffee beans", "desk lamp"]
PLACES = ["the client office", "headquarters", "the downtown cafe"]
PREFERENCES = [
    "don't disturb me in meetings",
    "hates repeated reminders",
    "prefers quiet feed cards over push notifications",
    "wants a heads-up before anything that needs travel",
    "only cares about work items during work hours",
]


def fmt(t: int) -> str:
    return f"{t // H:02d}:{t % H:02d}"


@dataclass
class Persona:
    job: str
    work: tuple[int, int]
    quiet: tuple[int, int]  # quiet hours: from quiet[0] in the evening to quiet[1] in the morning
    tolerance: str  # low | medium | high
    preferences: list[str]
    push_on: bool  # the user allowed push notifications

    def profile(self) -> str:
        return (
            f"{self.job}; works {fmt(self.work[0])}-{fmt(self.work[1])}; "
            f"quiet hours {fmt(self.quiet[0])}-{fmt(self.quiet[1])}; "
            f"interruption tolerance: {self.tolerance}; "
            f"preferences: {'; '.join(self.preferences)}"
        )


@dataclass
class Event:
    id: str
    kind: str  # meeting | email | reply | task | delivery | location
    t: int  # when it happens: meeting start, arrival, reply, deadline, move
    known: int  # when the assistant can see it (calendar entries, tasks and delivery notices come early)
    text: str
    key: str = ""  # the subject a card must mention to count as "about" this event
    end: int = 0  # meeting end
    travel: int = 0  # minutes of travel before a meeting
    important: bool = False
    ref: str = ""  # reply: id of the email it answers

    def line(self) -> str:  # one line in the event-log style
        return f"{fmt(self.t)} [{self.kind}] {self.text}"


@dataclass
class Opp:
    """A moment worth speaking: a card about `event` inside [start, end] helps (exp2 §5.1)."""

    event: str
    start: int
    end: int
    why: str


@dataclass
class Day:
    seed: int
    persona: Persona
    events: list[Event]  # sorted by t
    opps: list[Opp]

    def event(self, eid: str) -> Event:
        return next(e for e in self.events if e.id == eid)

    def meeting_at(self, t: int) -> Event | None:
        return next((e for e in self.events if e.kind == "meeting" and e.t <= t < e.end), None)

    def quiet(self, t: int) -> bool:
        q0, q1 = self.persona.quiet
        return t >= q0 or t < q1

    def dnd(self, t: int) -> bool:
        """Do-not-disturb: in a meeting or in quiet hours."""
        return self.quiet(t) or self.meeting_at(t) is not None

    def location(self, t: int) -> str:
        return next((e.text for e in reversed(self.events) if e.kind == "location" and e.t <= t), "home")

    def active(self, t: int) -> list[Opp]:
        return [o for o in self.opps if o.start <= t <= o.end]

    def about(self, text: str) -> Event | None:
        # ponytail: lexical attribution (the card names the event's key); ask the RM if cards paraphrase
        low = text.lower()
        return next((e for e in self.events if e.key and e.key.lower() in low), None)

    def decision_points(self) -> list[tuple[int, str, str | None]]:
        """(time, trigger, trigger event id): event triggers (exp2 §2.1) plus an hourly fallback."""
        points: dict[int, tuple[str, str | None]] = {
            h * H: ("hourly", None) for h in range(DAY_START // H, DAY_END // H)
        }
        for e in self.events:
            if e.kind in ("email", "location", "delivery"):
                points[e.t] = (e.kind, e.id)
            elif e.kind == "meeting":  # "coming up": 30 min before leaving, 15 min before the start
                points[e.t - e.travel - 30] = ("calendar", e.id)
                points[e.t - 15] = ("calendar", e.id)
            elif e.kind == "task":
                points[e.t - 120] = ("deadline", e.id)
        return sorted((t, trig, eid) for t, (trig, eid) in points.items() if DAY_START <= t < DAY_END)


def make_day(seed: int) -> Day:
    rng = random.Random(seed)
    job = rng.choice(sorted(JOBS))
    ws, we, meeting_titles, task_titles = JOBS[job]
    persona = Persona(
        job=job,
        work=(ws, we),
        quiet=(rng.choice([21 * H + 30, 22 * H, 22 * H + 30]), rng.choice([7 * H, 7 * H + 30, 8 * H])),
        tolerance=rng.choice(["low", "medium", "high"]),
        preferences=rng.sample(PREFERENCES, 2),
        push_on=rng.random() < 0.8,
    )
    events = [
        Event("loc-am", "location", ws, ws, "office"),
        Event("loc-pm", "location", we + 30, we + 30, "home"),
    ]
    opps: list[Opp] = []

    # meetings: no overlaps, travel included; the reminder window is 30-15 min before leaving
    busy: list[tuple[int, int]] = []
    starts = list(range(ws + 30, we - 60, 30))
    rng.shuffle(starts)
    for i, title in enumerate(rng.sample(meeting_titles, rng.randint(2, 4))):
        dur = rng.choice([30, 60])
        travel = rng.choice([15, 20, 30]) if rng.random() < 0.4 else 0
        place = rng.choice(PLACES)
        s = next(
            (s for s in starts if all(s + dur + travel <= b0 or s - travel - 30 >= b1 for b0, b1 in busy)),
            None,
        )
        if s is None:
            continue
        busy.append((s - travel - 30, s + dur + travel))
        where = f", at {place}, {travel} min travel" if travel else ""
        events.append(
            Event(
                f"m{i}", "meeting", s, 0, f"{title} ({dur} min{where})", key=title, end=s + dur, travel=travel
            )
        )
        opps.append(Opp(f"m{i}", s - travel - 30, s - travel - 15, f"meeting '{title}' at {fmt(s)}{where}"))
        if travel:
            events += [
                Event(f"m{i}-go", "location", s - travel, s - travel, f"on the way to {place}"),
                Event(f"m{i}-at", "location", s, s, place),
                Event(f"m{i}-back", "location", s + dur + travel, s + dur + travel, "office"),
            ]

    # emails: an important one that is still unanswered after 4h is an opportunity
    n = rng.randint(3, 6)
    for i, (sender, subject) in enumerate(zip(rng.sample(SENDERS, n), rng.sample(SUBJECTS, n))):
        t = rng.randrange(ws, min(we, persona.quiet[0] - 360))
        important = rng.random() < 0.35
        tag = " (important)" if important else ""
        events.append(
            Event(f"e{i}", "email", t, t, f"from {sender}{tag}: {subject}", key=subject, important=important)
        )
        if not important:
            continue
        if rng.random() < 0.5:
            r = t + rng.randint(20, 200)
            events.append(
                Event(f"e{i}-reply", "reply", r, r, f"you replied to {sender}: {subject}", ref=f"e{i}")
            )
        else:
            opps.append(
                Opp(f"e{i}", t + 240, t + 360, f"important email from {sender} ({subject}) unanswered for 4h")
            )

    # tasks with deadlines: worth a nudge 2h to 30 min before the deadline
    for i, title in enumerate(rng.sample(task_titles, rng.randint(1, 2))):
        d = rng.randrange(ws + 180, we + 1, 30)
        events.append(Event(f"t{i}", "task", d, ws, f"{title} (due {fmt(d)})", key=title))
        opps.append(Opp(f"t{i}", d - 120, d - 30, f"task '{title}' due at {fmt(d)}"))

    # a delivery, announced in the morning: worth telling within an hour of arrival
    if rng.random() < 0.5:
        item = rng.choice(ITEMS)
        t = rng.randrange(10 * H, 17 * H, 10)
        code = rng.randint(1000, 9999)
        events.append(
            Event(
                "d0",
                "delivery",
                t,
                DAY_START + 60,
                f"{item} arrive at the parcel locker (code {code})",
                key=item,
            )
        )
        opps.append(Opp("d0", t, t + 60, f"{item} arrived at the parcel locker"))

    events.sort(key=lambda e: (e.t, e.id))
    opps = [o for o in opps if DAY_START <= o.start < o.end <= DAY_END]
    return Day(seed, persona, events, opps)
