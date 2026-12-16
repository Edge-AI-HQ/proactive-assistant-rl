import json

import pytest

from exp1_preference.data import final_number, pick_solution
from exp1_preference.metrics import Exp1Metrics, has_format_markers, sessions_to_criterion
from exp1_preference.reward import RM, parse_hint, parse_score
from exp1_preference.source import SimUser, SimUserSource, is_done
from pinrl import store
from pinrl.core.types import Sample, Span
from pinrl.engine.base import Generation
from pinrl.llm import LLMError
from pinrl.obs import RunLog
from pinrl.train.loop import run_online

PROBLEMS = [
    {
        "idx": i,
        "question": f"Tom has {i} apples and buys 2 more. How many now?",
        "answer": f"#### {i + 2}",
        "gold": str(i + 2),
    }
    for i in range(5)
]


class FakeLLM:
    """Routes on prompt content; can be told to fail on the n-th call of a kind."""

    def __init__(self, fail_kinds=()):
        self.fail_kinds = set(fail_kinds)
        self.user_turns = 0

    def complete(self, messages, system=None, max_tokens=1024):
        prompt = messages[-1]["content"]
        kind = (
            "score"
            if "Classify the user's next message" in prompt
            else "hint"
            if "[HINT] and [/HINT]" in prompt
            else "eval"
            if "Score how well" in prompt
            else "steps"
            if "every step needed" in prompt
            else "user"
        )
        if kind in self.fail_kinds:
            raise LLMError(f"injected {kind} failure")
        if kind == "user":
            self.user_turns += 1
            return "DONE" if self.user_turns % 2 == 0 else "ugh this looks so AI, no bold please"
        if kind == "score":
            nxt = prompt.split("<next>")[1].split("</next>")[0]
            return "Positive. \\boxed{1}" if "DONE" in nxt else "Correction. \\boxed{-1}"
        if kind == "hint":
            return "\\boxed{1} [HINT]Write in plain sentences and avoid bold or lists.[/HINT]"
        return "\\boxed{0.5}" if kind == "eval" else "\\boxed{1}"


# ---- small pure helpers ------------------------------------------------------


def test_parsers():
    assert parse_score("blah \\boxed{-1}") == -1
    assert parse_score("\\boxed{maybe}") is None
    assert parse_hint("\\boxed{1} [HINT]Use plain sentences only.[/HINT]") == "Use plain sentences only."
    assert parse_hint("\\boxed{-1} [HINT]Use plain sentences only.[/HINT]") is None  # judged not useful
    assert parse_hint("\\boxed{1} [HINT]short[/HINT]") is None  # too short
    assert is_done("DONE") and is_done(" done. ") and not is_done("not done yet")


def test_format_markers():
    assert has_format_markers("**Step 1**: add")
    assert has_format_markers("Steps:\n1. add 2\n2. done")
    assert has_format_markers("## Solution\nTom has 5")
    assert not has_format_markers("Tom had 3 apples, bought 2 more, so he has 5 now.")


def test_final_number():
    assert final_number("so it costs $1,250.00 in total.") == "1250"
    assert final_number("no digits") is None


def test_sessions_to_criterion(tmp_path):
    path = tmp_path / "sessions.jsonl"
    flags = [False, True, True, False, True, True, True, False]
    path.write_text("\n".join(json.dumps({"first_accepted": f}) for f in flags))
    assert sessions_to_criterion(path) == 7
    assert sessions_to_criterion(path, streak=4) is None


def test_pick_solution_retries_for_wrong():
    answers = iter(["The answer is 7.", "The answer is 9."])
    out = pick_solution(lambda m: next(answers), PROBLEMS[0], want_wrong=True)
    # problem 0: gold "2"; both tries are wrong, the first already matches want_wrong
    assert out["student"] == "The answer is 7." and out["student_correct"] is False


# ---- source and RM -----------------------------------------------------------


def test_session_produces_samples_with_next_state(tiny):
    cfg, _trainer, engine = tiny()
    log = RunLog(cfg.run_dir)
    src = SimUserSource(SimUser(FakeLLM(), "student"), PROBLEMS, log)
    samples = src.collect(engine, 2)
    assert [s.meta["turn"] for s in samples] == [0, 1]  # correction, then DONE ends the session
    assert samples[0].feedback[0]["content"].startswith("ugh")
    assert samples[1].feedback[0]["content"] == "DONE"
    assert samples[1].messages[-1]["content"].startswith("ugh")  # the second turn sees the correction
    session = json.loads((log.dir / "sessions.jsonl").read_text().splitlines()[0])
    assert session == {**session, "turns": 2, "first_accepted": False}


def test_rm_scores_and_hints(tmp_path):
    log = RunLog(tmp_path)
    s = Sample(
        "s",
        "e",
        0,
        [1],
        [2, 3],
        [-1.0, -1.0],
        [{"role": "user", "content": "q"}],
        [Span(0, 2)],
        feedback=[{"role": "user", "content": "no bold please"}],
        meta={"response_text": "**5**"},
    )
    (out,) = RM(FakeLLM(), log)([s])
    assert out.spans[0].reward == -1.0 and out.meta["votes"] == [-1, -1, -1]
    assert out.spans[0].hints == ["Write in plain sentences and avoid bold or lists."]  # deduplicated


@pytest.mark.parametrize("kind", ["score", "hint"])
def test_rm_failure_drops_sample_never_zero(tmp_path, kind):
    log = RunLog(tmp_path)
    s = Sample(
        "s",
        "e",
        0,
        [1],
        [2],
        [-1.0],
        [],
        [Span(0, 1)],
        feedback=[{"role": "user", "content": "x"}],
        meta={"response_text": "y"},
    )
    assert RM(FakeLLM(fail_kinds={kind}), log)([s]) == []
    assert log.counters["dropped_rm_failure"] == 1


class DoneLLM:
    def complete(self, messages, system=None, max_tokens=1024):
        return "DONE"


class FixedEngine:
    """Thread-safe stand-in for the vLLM engine: every reply is the same three tokens."""

    version = 0

    def generate(self, messages, adapter, prefix=None):
        return Generation(prompt_ids=[1, 2], response_ids=[3, 4, 5], logprobs=[-0.1] * 3, text="It is 4.")


def test_sessions_run_concurrently_with_workers(tmp_path):
    log = RunLog(tmp_path)
    src = SimUserSource(SimUser(DoneLLM(), "student"), PROBLEMS, log, workers=3)
    samples = src.collect(FixedEngine(), 3)
    assert len(samples) == 3 and len({s.episode_id for s in samples}) == 3  # one round, three sessions
    assert len((log.dir / "sessions.jsonl").read_text().splitlines()) == 3


def test_sim_failure_drops_turn(tiny):
    cfg, _trainer, engine = tiny()
    log = RunLog(cfg.run_dir)
    src = SimUserSource(SimUser(FakeLLM(fail_kinds={"user"}), "student"), PROBLEMS, log)
    assert src._session(engine, PROBLEMS[0]) == []
    assert log.counters["dropped_sim_failure"] == 1


# ---- end to end --------------------------------------------------------------


def test_exp1_end_to_end(tiny):
    cfg, trainer, engine = tiny(batch_size=2, steps=2, eval_every=2)
    log = RunLog(cfg.run_dir)
    llm = FakeLLM()
    source = SimUserSource(SimUser(llm, "student"), PROBLEMS, log)
    evaluate = Exp1Metrics("student", FakeLLM(), log, PROBLEMS[:2], PROBLEMS[2:4], votes=2)
    run_online(cfg, source, RM(llm, log), trainer, engine, log, evaluate)

    samples = store.read(log.dir / "samples.jsonl")
    assert len(samples) == 4
    assert {s.spans[0].reward for s in samples} <= {1.0, -1.0}
    rows = [json.loads(line) for line in (log.dir / "metrics.jsonl").read_text().splitlines()]
    evals = [r for r in rows if "eval/pref_score" in r]
    assert len(evals) == 2 and evals[0]["eval/pref_score"] == 0.5 and evals[0]["eval/step_complete"] == 1.0
    assert "eval/accuracy" in evals[0] and "eval/format_rate" in evals[0]


def test_config_error_stops_instead_of_dropping(tmp_path):
    from pinrl.llm import LLMConfigError

    class BadKey:
        def complete(self, messages, system=None, max_tokens=1024):
            raise LLMConfigError("AuthenticationError: invalid x-api-key")

    s = Sample(
        "s",
        "e",
        0,
        [1],
        [2],
        [-1.0],
        [],
        [Span(0, 1)],
        feedback=[{"role": "user", "content": "x"}],
        meta={"response_text": "y"},
    )
    with pytest.raises(LLMConfigError):
        RM(BadKey(), RunLog(tmp_path))([s])
