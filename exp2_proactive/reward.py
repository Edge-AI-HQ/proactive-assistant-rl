"""exp2 Reward plugin: the §3.1 feedback table, the §3.2 interruption cost, RM calls for text and backfill.

r_time = v_time - lam * dose goes on the decision span, r_cont = v_cont on the content span; None = no signal.
"""

from __future__ import annotations

from exp2_proactive import prompts
from exp2_proactive.constraints import DOSE, SILENT
from pinrl.core.advantage import majority_vote
from pinrl.core.types import Sample
from pinrl.judge import hint_text, last_boxed, vote
from pinrl.llm import LLM, LLMError, parallel_map
from pinrl.obs import RunLog

# row: (v_time, v_cont, hint target). None = "—" in the table. Hint target: which span a hint from this row
# trains, "time" (decision) or "cont" (content); None = the row gives no hint.
TABLE: dict[int, tuple[float | None, float | None, str | None]] = {
    0: (None, None, None),  # not seen: not trained
    1: (1.0, 1.0, None),
    2: (1.0, 1.0, None),
    3: (1.0, 1.0, None),
    # ponytail: content is "the RM decides" in the doc; no content signal until there is an RM content prompt
    4: (0.5, None, "cont"),
    5: (0.0, -1.0, "cont"),
    6: (-0.5, 0.0, "time"),
    7: (-0.5, -1.0, "time"),
    8: (-1.0, 0.0, "time"),
    9: (-0.5, None, None),
    10: (0.0, 0.0, None),
    11: (-2.0, None, "time"),
    12: (0.0, 1.0, None),
    13: (-2.0, None, None),
    14: (None, None, None),  # silent, nothing happened: not trained
    15: (-1.0, None, "time"),
    16: (-2.0, None, "time"),
}
LAM = 0.1
DAY = 24 * 60

_TEXT_VOTES = {str(r): r for r in prompts.RM_ROWS}
_YES_NO = {"yes": 1, "no": -1}


def dose(meta: dict) -> int:
    """Past 24h including this decision: feed card 1, pushed card 3 (exp2 §3.2). A SILENT decision has dose 0,
    so a missed opportunity takes the table value: staying quiet after a busy day must not cost extra."""
    if meta["choice"] == SILENT:
        return 0
    past = sum(DOSE[c["channel"]] for c in meta["record_24h"] if meta["t"] - c["t"] < DAY)
    return past + DOSE[meta["choice"]]


class ProactiveReward:
    def __init__(self, rm: LLM, log: RunLog, votes: int = 3, lam: float = LAM):
        self.rm, self.log, self.m, self.lam = rm, log, votes, lam

    def __call__(self, samples: list[Sample]) -> list[Sample]:
        kept = []
        for s, out in zip(samples, parallel_map(self._score, samples)):
            if isinstance(out, LLMError):  # a failed judgment is not a judgment: drop, never r = 0
                self.log.count("dropped_rm_failure")
            elif isinstance(out, Exception):
                raise out
            else:
                kept.append(s)
        return kept

    def _judge(self, prompt: str, valid: dict[str, int], tag: str) -> tuple[int, list[str]]:
        """m votes of (verdict, hint): the majority verdict (0 on a tie) and the hints that agree with it."""

        def parse(out: str) -> tuple[int | None, str | None]:
            return valid.get((last_boxed(out) or "").lower()), hint_text(out)

        votes = vote(self.rm, prompt, self.m, parse, self.log, tag=tag)
        verdict = majority_vote([v for v, _ in votes])
        if verdict is None:
            raise LLMError(f"{tag}: every RM vote was unparseable")
        return verdict, list(dict.fromkeys(h for v, h in votes if v == verdict and h))

    def _score(self, s: Sample) -> Sample:
        fb = s.feedback[-1]
        row, hints = fb["row"], []
        context = s.messages[-1]["content"]
        # natural language goes to the RM; deterministic signals are looked up in the table
        if fb["type"] == "reaction" and fb.get("text"):
            row, hints = self._judge(
                prompts.rm_text_prompt(context, s.meta["choice"], s.meta["card"], fb["text"]),
                _TEXT_VOTES,
                "rm_text",
            )
            row = row or 9  # a tie: unclear whether timing or content is wrong, treat as a dismiss (§3.1)
        elif fb["type"] == "missed":
            verdict, hints = self._judge(
                prompts.rm_missed_prompt(context, fb["why"], fb.get("text")), _YES_NO, "rm_missed"
            )
            if verdict != 1:
                row, hints = 14, []  # the RM does not confirm the miss: no signal
        v_time, v_cont, target = TABLE[row]
        d = dose(s.meta)
        decision = s.spans[0]
        content = s.spans[1] if len(s.spans) > 1 else None  # SILENT has only the decision span
        decision.reward = None if v_time is None else v_time - self.lam * d
        if content is not None:
            content.reward = v_cont
        if target and hints:
            (decision if target == "time" else content).hints = hints
        s.meta.update(row=row, sim_row=fb["row"], dose=d)
        self.log.count(f"row/{row}")
        return s
