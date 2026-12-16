"""RM (reward model): majority-vote score + candidate hints, read off the user's next message (exp1 §1, §4.3)."""

from __future__ import annotations

from exp1_preference import prompts
from pinrl.core.advantage import majority_vote
from pinrl.core.types import Sample
from pinrl.judge import hint_text, last_boxed, vote
from pinrl.llm import LLM, LLMError, parallel_map
from pinrl.obs import RunLog

MIN_HINT_CHARS = 10


def parse_score(text: str) -> int | None:
    v = last_boxed(text)
    return int(v) if v in {"1", "-1", "0"} else None


def parse_hint(text: str) -> str | None:
    h = hint_text(text) if last_boxed(text) == "1" else None
    return h if h and len(h) > MIN_HINT_CHARS else None


class RM:
    def __init__(
        self, llm: LLM, log: RunLog, votes: int = 3, score: bool = True, hints: bool = True, workers: int = 8
    ):
        self.llm = llm
        self.log = log
        self.votes = votes
        self.score = score  # off for OPD-only (w_rl = 0)
        self.hints = hints  # off for RL-only (w_opd = 0): saves half the RM calls
        self.workers = workers

    def __call__(self, samples: list[Sample]) -> list[Sample]:
        results = parallel_map(self._judge, samples, self.workers)
        kept = []
        for s, r in zip(samples, results):
            if isinstance(r, LLMError):
                self.log.count("dropped_rm_failure")  # a failure is not a judgment: never r = 0
            elif isinstance(r, Exception):
                raise r  # a bug, not an infrastructure failure
            else:
                kept.append(s)
        return kept

    def _judge(self, s: Sample) -> Sample:
        fields = {"response": s.meta["response_text"], "next_state": s.feedback[0]["content"]}
        span = s.spans[0]
        if self.score:
            votes = vote(
                self.llm, prompts.RM_SCORE.format(**fields), self.votes, parse_score, self.log, "score"
            )
            r = majority_vote(votes)
            if r is None:
                raise LLMError("every score vote abstained")
            span.reward = float(r)
            s.meta["votes"] = votes
        if self.hints:
            found = vote(self.llm, prompts.RM_HINT.format(**fields), self.votes, parse_hint, self.log, "hint")
            span.hints = list(dict.fromkeys(h for h in found if h))
        return s
