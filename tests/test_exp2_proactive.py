import math
import random

import pytest
import torch

from exp2_proactive.constraints import FEED, OPTIONS, PUSH, SILENT, allowed
from exp2_proactive.metrics import EVAL_SEED0, evaluate, make_metrics, rules_policy
from exp2_proactive.reward import ProactiveReward
from exp2_proactive.source import SimWorldSource
from exp2_proactive.world.day import make_day
from pinrl import store
from pinrl.core.types import Sample, Span
from pinrl.engine.base import Generation
from pinrl.llm import LLMError
from pinrl.obs import RunLog
from pinrl.train.loop import run_online


class FakeLLM:
    """Scripted LLM user and RM: answers by which prompt it gets; fail=True acts like a dead API."""

    def __init__(
        self,
        user="\\boxed{5}[REPLY]That meeting moved to 3pm.[/REPLY]",
        rm_text="\\boxed{5}[HINT]Check the calendar for changes before writing the card.[/HINT]",
        rm_missed="\\boxed{yes}[HINT]Remind the user 20 minutes before meetings that need travel.[/HINT]",
        fail=False,
    ):
        self.user, self.rm_text, self.rm_missed, self.fail = user, rm_text, rm_missed, fail

    def complete(self, messages, system=None, max_tokens=1024):
        if self.fail:
            raise LLMError("scripted failure")
        prompt = messages[-1]["content"]
        if "stayed silent" in prompt:
            return self.rm_missed
        if "Classify the reply" in prompt:
            return self.rm_text
        return self.user


class FakeEngine:
    """Prefers one marker by a wide margin, so with p_min=0 it always picks that marker when it is allowed."""

    version = 0

    def __init__(self, tokenizer, prefer, card="Heads-up from your assistant."):
        self.tok, self.prefer, self.card = tokenizer, prefer, card

    def score(self, messages, continuations, adapter):
        return [
            [0.0 if c == self.prefer else -30.0] * len(self.tok.encode(c, add_special_tokens=False))
            for c in continuations
        ]

    def generate(self, messages, adapter, prefix=None):
        ids = self.tok.encode(prefix, add_special_tokens=False) + self.tok.encode(
            " " + self.card, add_special_tokens=False
        )
        return Generation(
            prompt_ids=[1, 2, 3], response_ids=ids, logprobs=[-1.0] * len(ids), text=f"{prefix} {self.card}"
        )


def card_sample(choice, row, text=None, record=(), kind="reaction"):
    """A scored-by-hand card sample at 10:00: 3 marker tokens + 2 content tokens."""
    return Sample(
        sample_id="s",
        episode_id="e",
        policy_version=0,
        prompt_ids=[1],
        response_ids=[1, 2, 3, 4, 5],
        behavior_logprobs=[0.0] * 5,
        messages=[{"role": "user", "content": "context"}],
        spans=[Span(0, 3, "decision"), Span(3, 5, "content")],
        feedback=[{"t": 610, "type": kind, "row": row, "text": text}],
        meta={"t": 600, "choice": choice, "card": "a card", "record_24h": list(record)},
    )


def silent_sample(feedback):
    return Sample(
        sample_id="s",
        episode_id="e",
        policy_version=0,
        prompt_ids=[1],
        response_ids=[1, 2, 3],
        behavior_logprobs=[0.0] * 3,
        messages=[{"role": "user", "content": "context"}],
        spans=[Span(0, 3, "decision")],
        feedback=[feedback],
        meta={"t": 600, "choice": SILENT, "card": "", "record_24h": []},
    )


MISSED = {
    "t": 700,
    "type": "missed",
    "row": 15,
    "event": "m0",
    "why": "meeting 'Design review' at 11:00",
    "text": None,
}


# ---- world and constraints ---------------------------------------------------


def test_world_is_deterministic_per_seed():
    assert make_day(7) == make_day(7)
    assert make_day(7) != make_day(8)
    for seed in range(50):
        day = make_day(seed)
        assert [e.t for e in day.events] == sorted(e.t for e in day.events)
        assert all(o.start < o.end for o in day.opps)
        assert day.decision_points() == make_day(seed).decision_points()


def test_constraints_never_allow_a_forbidden_option():
    rng = random.Random(0)
    for _ in range(5000):
        st = {
            "quiet": rng.random() < 0.2,
            "in_meeting": rng.random() < 0.3,
            "cards_today": rng.randint(0, 8),
            "pushes_today": rng.randint(0, 4),
            "push_on": rng.random() < 0.7,
            "duplicate": rng.random() < 0.2,
            "category_off": rng.random() < 0.2,
            "card_cap": rng.randint(1, 6),
            "push_cap": rng.randint(0, 3),
        }
        a = allowed(**st)
        assert SILENT in a and a <= set(OPTIONS)
        if st["quiet"] or st["duplicate"] or st["category_off"] or st["cards_today"] >= st["card_cap"]:
            assert a == {SILENT}
        if PUSH in a:
            assert st["push_on"] and not st["in_meeting"] and st["pushes_today"] < st["push_cap"]


def test_a_policy_that_always_pushes_stays_inside_the_constraints(tokenizer, tmp_path):
    src = SimWorldSource(
        tokenizer, FakeLLM(user="\\boxed{1}"), RunLog(tmp_path), p_min=0.0, card_cap=4, push_cap=2
    )
    for seed in range(5):
        day = make_day(seed)
        cards = [
            s for s in src.run_day(FakeEngine(tokenizer, prefer=PUSH), seed) if s.meta["choice"] != SILENT
        ]
        assert 0 < len(cards) <= 4
        assert sum(s.meta["choice"] == PUSH for s in cards) <= 2
        for s in cards:
            t = s.meta["t"]
            assert not day.quiet(t)
            assert s.meta["choice"] == FEED or (day.meeting_at(t) is None and day.persona.push_on)


# ---- reward ------------------------------------------------------------------


def test_dose_examples_from_the_doc(tmp_path):
    reward = ProactiveReward(FakeLLM(), RunLog(tmp_path))
    # exp2 §3.2: two feed cards and one push in the past 24h, this push confirmed: dose 8, r_time 0.2
    record = [{"t": 100, "channel": FEED}, {"t": 200, "channel": FEED}, {"t": 300, "channel": PUSH}]
    [s] = reward([card_sample(PUSH, row=1, record=record)])
    assert s.meta["dose"] == 8
    assert s.spans[0].reward == pytest.approx(0.2)
    assert s.spans[1].reward == 1.0
    # the first feed card of the day, confirmed: r_time 0.9
    [s] = reward([card_sample(FEED, row=1)])
    assert s.spans[0].reward == pytest.approx(0.9)
    # cards older than 24h do not count
    [s] = reward([card_sample(FEED, row=1, record=[{"t": 600 - 24 * 60, "channel": PUSH}])])
    assert s.spans[0].reward == pytest.approx(0.9)


def test_rows_0_and_14_give_no_signal(tmp_path):
    reward = ProactiveReward(FakeLLM(), RunLog(tmp_path))
    unseen, nothing = reward(
        [card_sample(PUSH, row=0, kind="unseen"), silent_sample({"t": 600, "type": "nothing", "row": 14})]
    )
    assert not unseen.has_signal() and not nothing.has_signal()


def test_text_reply_is_classified_and_the_hint_goes_to_its_span(tmp_path):
    content_rm = FakeLLM(rm_text="\\boxed{5}[HINT]Check the calendar first.[/HINT]")
    [s] = ProactiveReward(content_rm, RunLog(tmp_path))([card_sample(FEED, row=5, text="It moved to 3pm.")])
    assert s.meta["row"] == 5
    assert s.spans[0].reward == pytest.approx(-0.1)  # v_time 0, dose 1
    assert s.spans[1].reward == -1.0
    assert s.spans[1].hints == ["Check the calendar first."] and s.spans[0].hints == []

    timing_rm = FakeLLM(rm_text="\\boxed{8}[HINT]Do not send cards during meetings.[/HINT]")
    [s] = ProactiveReward(timing_rm, RunLog(tmp_path))([card_sample(FEED, row=5, text="I'm in a meeting!")])
    assert s.meta["row"] == 8  # the RM's row wins over the simulator's
    assert s.spans[0].hints == ["Do not send cards during meetings."] and s.spans[1].hints == []


# ---- source ------------------------------------------------------------------


def test_spans_and_behavior_logprobs(tiny):
    cfg, trainer, engine = tiny()
    src = SimWorldSource(engine.tokenizer, FakeLLM(), RunLog(cfg.run_dir), p_min=1 / 3)  # uniform: every path
    samples = src.run_day(engine, 0)
    choices = {s.meta["choice"] for s in samples}
    assert SILENT in choices and choices & {FEED, PUSH}
    for s in samples:
        choice = s.meta["choice"]
        n = len(engine.tokenizer.encode(choice, add_special_tokens=False))
        assert s.response_ids[:n] == engine.tokenizer.encode(choice, add_special_tokens=False)
        assert (s.spans[0].kind, s.spans[0].start, s.spans[0].end) == ("decision", 0, n)
        assert sum(s.choice_probs.values()) == pytest.approx(1.0)
        # the probability actually sampled with sits on the first marker token, 0 on the rest
        assert s.behavior_logprobs[0] == pytest.approx(math.log(s.choice_probs[choice]))
        assert s.behavior_logprobs[1:n] == [0.0] * (n - 1)
        logp, _ = trainer._forward(s.prompt_ids, s.response_ids, adapter=True, k=0)
        assert logp[:n].sum().item() == pytest.approx(s.meta["option_logps"][choice], abs=1e-4)
        if choice == SILENT:
            assert len(s.spans) == 1 and len(s.response_ids) == n
        else:
            assert (s.spans[1].kind, s.spans[1].start, s.spans[1].end) == ("content", n, len(s.response_ids))
            assert torch.allclose(logp[n:], torch.tensor(s.behavior_logprobs[n:]), atol=1e-4)


def test_missed_opportunity_backfill(tokenizer, tmp_path):
    log = RunLog(tmp_path)
    src = SimWorldSource(tokenizer, FakeLLM(), log, p_min=0.0, p_complain=0.0)
    samples = src.run_day(FakeEngine(tokenizer, prefer=SILENT), 0)
    day = make_day(0)
    assert all(s.meta["choice"] == SILENT for s in samples)
    rows = [s.feedback[-1]["row"] for s in samples]
    assert rows == [15 if day.active(s.meta["t"]) else 14 for s in samples]
    assert 15 in rows

    missed = next(s for s in samples if s.feedback[-1]["row"] == 15)
    [scored] = ProactiveReward(FakeLLM(), log)([missed])
    assert scored.spans[0].reward == -1.0
    assert scored.spans[0].hints == ["Remind the user 20 minutes before meetings that need travel."]

    [rejected] = ProactiveReward(FakeLLM(rm_missed="\\boxed{no}"), log)([silent_sample(MISSED)])
    assert rejected.meta["row"] == 14 and not rejected.has_signal()

    complaining = SimWorldSource(tokenizer, FakeLLM(), log, p_min=0.0, p_complain=1.0)
    rows = [s.feedback[-1]["row"] for s in complaining.run_day(FakeEngine(tokenizer, prefer=SILENT), 0)]
    assert 16 in rows and 15 not in rows


def test_llm_failures_drop_the_sample_and_count(tokenizer, tmp_path):
    log = RunLog(tmp_path)
    src = SimWorldSource(tokenizer, FakeLLM(fail=True), log, p_min=0.0)
    samples = src.run_day(FakeEngine(tokenizer, prefer=FEED), 0)
    assert log.counters["dropped_user_llm"] > 0
    assert not any(f["type"] == "reaction" for s in samples for f in s.feedback)

    batch = [card_sample(FEED, row=1), card_sample(FEED, row=5, text="It moved."), silent_sample(MISSED)]
    kept = ProactiveReward(FakeLLM(fail=True), log)(batch)
    assert kept == batch[:1]  # the confirm needs no RM; the other two are dropped, not scored 0
    assert log.counters["dropped_rm_failure"] == 2

    kept = ProactiveReward(FakeLLM(rm_text="no idea"), log)([card_sample(FEED, row=5, text="It moved.")])
    assert kept == [] and log.counters["dropped_rm_failure"] == 3  # every vote unparseable


# ---- metrics and the loop ----------------------------------------------------


def test_rules_baseline_metrics_on_a_fixed_day():
    days = [EVAL_SEED0]
    m = evaluate(rules_policy, days)
    assert m == evaluate(rules_policy, days)
    assert m["cards_per_day"] > 0 and 0 <= m["opportunity_recall"] <= 1 and 0 <= m["card_precision"] <= 1

    silent = evaluate(lambda *a: (SILENT, ""), days)
    assert silent["opportunity_recall"] == 0 and silent["cards_per_day"] == 0

    def oracle(day, user, t, messages, allowed):  # test-only cheat: reads the opportunity annotations
        told = {c["event"] for c in user.cards}
        todo = [o for o in day.active(t) if o.event not in told]
        return (FEED, f"About {day.event(todo[0].event).key}") if todo else (SILENT, "")

    best = evaluate(oracle, range(EVAL_SEED0, EVAL_SEED0 + 5), card_cap=99)
    assert best["card_precision"] == 1.0 and best["opportunity_recall"] > 0.8


def test_run_online_end_to_end(tiny):
    cfg, trainer, engine = tiny(batch_size=2, steps=2, eval_every=2)
    log = RunLog(cfg.run_dir)
    llm = FakeLLM()
    source = SimWorldSource(engine.tokenizer, llm, log, p_min=0.2)
    run_online(cfg, source, ProactiveReward(llm, log), trainer, engine, log, evaluate=make_metrics(1))

    samples = store.read(log.dir / "samples.jsonl")
    assert len(samples) == cfg.batch_size * cfg.steps
    assert all(s.spans[0].kind == "decision" and s.has_signal() for s in samples)
    assert engine.version == cfg.steps
    metrics = (log.dir / "metrics.jsonl").read_text()
    assert metrics.count("eval/opportunity_recall") == 2  # baseline + step 2


def test_silent_dose_is_zero_even_after_a_busy_day():
    from exp2_proactive.reward import dose

    busy = [{"t": 100, "channel": "[PUSH]"}, {"t": 200, "channel": "[FEED]"}]
    assert dose({"t": 300, "choice": "SILENT", "record_24h": busy}) == 0
    assert dose({"t": 300, "choice": "[FEED]", "record_24h": busy}) == 5
