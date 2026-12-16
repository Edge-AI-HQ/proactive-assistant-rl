"""The one data contract shared by every module: a Sample and its Spans (engineering-plan §2.1)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass
class Span:
    """A slice [start, end) of response_ids that gets its own reward and hint.

    exp1: one span covering the whole answer (kind="all").
    exp2: a decision span and a content span (SILENT has only the decision span).
    """

    start: int
    end: int
    kind: str = "all"
    reward: float | None = None  # None = no RL signal for this span
    hints: list[str] = field(default_factory=list)  # qualified candidates from the RM
    hint: str | None = None  # the chosen one, filled at training time


@dataclass
class Sample:
    sample_id: str
    episode_id: str
    policy_version: int
    prompt_ids: list[int]  # tokens the engine actually saw; never re-tokenized
    response_ids: list[int]  # tokens the engine actually produced
    behavior_logprobs: list[float]  # probability the token was actually sampled with
    messages: list[dict]  # raw messages, used to build RM and teacher prompts
    spans: list[Span]
    feedback: list[dict] = field(default_factory=list)  # raw feedback; exp1: [next user message]
    choice_probs: dict[str, float] | None = None  # exp2: prob of each option at sampling time
    meta: dict = field(default_factory=dict)  # audit only: votes, table row, trigger source...

    def __post_init__(self) -> None:
        n = len(self.response_ids)
        if len(self.behavior_logprobs) != n:
            raise ValueError(f"behavior_logprobs has {len(self.behavior_logprobs)} entries, response has {n}")
        last_end = 0
        for s in sorted(self.spans, key=lambda s: s.start):
            if not (last_end <= s.start <= s.end <= n):
                raise ValueError(
                    f"span [{s.start}, {s.end}) is out of range or overlaps (response length {n})"
                )
            last_end = s.end

    def has_signal(self) -> bool:
        """Kept for training only if some span has a non-zero reward or a hint."""
        return any((s.reward is not None and s.reward != 0) or s.hints or s.hint for s in self.spans)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> Sample:
        d = dict(d)
        d["spans"] = [Span(**s) for s in d["spans"]]
        return cls(**d)
