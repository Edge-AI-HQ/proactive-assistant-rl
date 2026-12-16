"""SimUserSource: multi-turn sessions with a simulated user who holds a hidden preference (exp1 §2.2)."""

from __future__ import annotations

import random
import uuid

from exp1_preference import prompts
from pinrl.core.types import Sample, Span
from pinrl.engine.base import POLICY, Engine
from pinrl.llm import LLM, LLMError, parallel_map
from pinrl.obs import RunLog


def is_done(reply: str) -> bool:
    return reply.strip().strip(".!").upper() == "DONE"


def first_message(scenario: str, problem: dict) -> str:
    if scenario == "student":
        return problem["question"]
    return prompts.GRADING_REQUEST.format(
        question=problem["question"], answer=problem["answer"], student=problem["student"]
    )


def agent_messages(scenario: str, problem: dict) -> list[dict]:
    return [
        {"role": "system", "content": prompts.AGENT_SYSTEM},
        {"role": "user", "content": first_message(scenario, problem)},
    ]


class SimUser:
    def __init__(self, llm: LLM, scenario: str):
        self.llm = llm
        self.scenario = scenario

    def reply(self, dialog: list[dict]) -> str:
        """dialog: the user/assistant turns so far, ending with the assistant's latest message."""
        role = prompts.USER_ROLE[self.scenario]
        transcript = "\n\n".join(
            f"{role if m['role'] == 'user' else 'Assistant'}: {m['content']}" for m in dialog
        )
        turn = prompts.SIM_USER_TURN.format(transcript=transcript, role=role)
        return self.llm.complete(
            [{"role": "user", "content": turn}], system=prompts.SIM_USER_SYSTEM[self.scenario], max_tokens=300
        )


class SimUserSource:
    def __init__(
        self,
        user: SimUser,
        problems: list[dict],
        log: RunLog,
        max_turns: int = 6,
        seed: int = 0,
        workers: int = 1,
    ):
        self.user = user
        self.problems = problems
        self.log = log
        self.max_turns = max_turns
        self.rng = random.Random(seed)
        self.workers = workers  # sessions run at once: 1 for HFEngine (single-stream), more for vLLM

    def collect(self, engine: Engine, n: int) -> list[Sample]:
        out: list[Sample] = []
        for _ in range(n):  # at most n rounds per call; the loop's max_collect_rounds bounds the rest
            problems = [self.rng.choice(self.problems) for _ in range(self.workers)]
            for result in parallel_map(lambda p: self._session(engine, p), problems, self.workers):
                if isinstance(result, Exception):
                    raise result  # engine failure or bug; simulator failures are handled inside _session
                out += result
            if len(out) >= n:
                break
        return out

    def _session(self, engine: Engine, problem: dict) -> list[Sample]:
        session_id = uuid.uuid4().hex[:12]
        messages = agent_messages(self.user.scenario, problem)
        samples: list[Sample] = []
        first_accepted = None
        for turn in range(self.max_turns):
            g = engine.generate(messages, POLICY)
            try:
                reply = self.user.reply(messages[1:] + [{"role": "assistant", "content": g.text}])
            except LLMError:
                self.log.count("dropped_sim_failure")  # no next state: this turn is dropped, session ends
                break
            samples.append(
                Sample(
                    sample_id=f"{session_id}-{turn}",
                    episode_id=session_id,
                    policy_version=engine.version,
                    prompt_ids=g.prompt_ids,
                    response_ids=g.response_ids,
                    behavior_logprobs=g.logprobs,
                    messages=list(messages),
                    spans=[Span(0, len(g.response_ids))],
                    feedback=[{"role": "user", "content": reply}],
                    meta={"turn": turn, "problem_idx": problem["idx"], "response_text": g.text},
                )
            )
            if turn == 0:
                first_accepted = is_done(reply)
            messages += [{"role": "assistant", "content": g.text}, {"role": "user", "content": reply}]
            if is_done(reply):
                break
        self.log.write(
            "sessions",
            {
                "session_id": session_id,
                "policy_version": engine.version,
                "problem_idx": problem["idx"],
                "turns": len(samples),
                "first_accepted": first_accepted,
            },
        )
        return samples
