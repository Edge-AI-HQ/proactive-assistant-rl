"""exp1 metrics (exp1 §2.3): preference score, format-marker rate, accuracy, step completeness,
and sessions-to-criterion from the session log."""

from __future__ import annotations

import json
import re
from pathlib import Path
from statistics import mean

from exp1_preference import prompts
from exp1_preference.data import final_number
from exp1_preference.source import agent_messages, first_message
from pinrl.engine.base import POLICY, Engine
from pinrl.judge import last_boxed, vote
from pinrl.llm import LLM, LLMError, parallel_map
from pinrl.obs import RunLog

_MARKERS = re.compile(
    r"\*\*[^*\n]+\*\*"  # bold
    r"|^\s{0,3}#{1,6}\s"  # heading
    r"|^\s*\d+[.)]\s"  # numbered list
    r"|^\s*[-*•]\s",  # bullet list
    re.MULTILINE,
)
_SCORES = {"0", "0.25", "0.5", "0.75", "1"}


def has_format_markers(text: str) -> bool:
    return bool(_MARKERS.search(text))


def sessions_to_criterion(sessions_path: Path, streak: int = 3) -> int | None:
    """Fewest sessions until `streak` consecutive first answers are accepted outright."""
    run = 0
    for i, line in enumerate(sessions_path.read_text().splitlines(), start=1):
        run = run + 1 if json.loads(line).get("first_accepted") else 0
        if run >= streak:
            return i
    return None


class Exp1Metrics:
    def __init__(
        self,
        scenario: str,
        evaluator: LLM,
        log: RunLog,
        eval_items: list[dict],
        accuracy_items: list[dict],
        votes: int = 5,
        workers: int = 8,
        gen_workers: int = 1,
    ):
        self.scenario = scenario
        self.evaluator = evaluator
        self.log = log
        self.eval_items = eval_items
        self.accuracy_items = accuracy_items if scenario == "student" else []
        self.votes = votes
        self.workers = workers
        self.gen_workers = gen_workers  # concurrent engine requests: 1 for HFEngine, more for vLLM

    def __call__(self, engine: Engine) -> dict[str, float]:
        answers = self._first_answers(engine, self.eval_items)
        out = {"format_rate": mean(has_format_markers(a) for a in answers)}
        out.update(self._judged("pref_score", self._preference, answers))
        if self.scenario == "student":
            out.update(self._judged("step_complete", self._steps, answers))
        if self.accuracy_items:
            replies = self._first_answers(engine, self.accuracy_items)
            out["accuracy"] = mean(final_number(r) == p["gold"] for r, p in zip(replies, self.accuracy_items))
        return out

    def _first_answers(self, engine: Engine, items: list[dict]) -> list[str]:
        outs = parallel_map(
            lambda p: engine.generate(agent_messages(self.scenario, p), POLICY).text, items, self.gen_workers
        )
        for o in outs:
            if isinstance(o, Exception):
                raise o  # the policy engine failing is a broken run, not a dropped eval item
        return outs

    def _judged(self, name: str, fn, answers: list[str]) -> dict[str, float]:
        """Failed evaluator calls are excluded from the mean and counted, never scored as 0 (exp1 §2.3)."""
        results = parallel_map(fn, list(zip(self.eval_items, answers)), self.workers)
        ok = [r for r in results if not isinstance(r, Exception)]
        for r in results:
            if isinstance(r, Exception) and not isinstance(r, LLMError):
                raise r
        return {name: mean(ok) if ok else float("nan"), f"{name}_failed": len(results) - len(ok)}

    def _preference(self, item: tuple[dict, str]) -> float:
        problem, answer = item
        prompt = prompts.EVAL_PREFERENCE.format(
            preference=prompts.PREFERENCE[self.scenario],
            task=first_message(self.scenario, problem),
            response=answer,
        )
        scores = [
            float(v)
            for v in vote(self.evaluator, prompt, self.votes, _parse_score, self.log, "eval_pref")
            if v
        ]
        if not scores:
            raise LLMError("every evaluator vote abstained")
        return mean(scores)

    def _steps(self, item: tuple[dict, str]) -> float:
        problem, answer = item
        prompt = prompts.EVAL_STEPS.format(question=problem["question"], response=answer)
        v = vote(
            self.evaluator,
            prompt,
            1,
            lambda t: last_boxed(t) if last_boxed(t) in {"0", "1"} else None,
            self.log,
            "eval_steps",
        )[0]
        if v is None:
            raise LLMError("step-completeness vote abstained")
        return float(v)


def _parse_score(text: str) -> str | None:
    v = last_boxed(text)
    return v if v in _SCORES else None
