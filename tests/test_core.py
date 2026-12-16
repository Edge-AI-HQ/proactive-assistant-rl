import math
import random

import pytest
import torch

from pinrl import store
from pinrl.core.advantage import majority_vote, token_advantages
from pinrl.core.choice import sample_choice
from pinrl.core.hint_select import topk_overlap
from pinrl.core.loss import policy_loss, truncated_is_weight
from pinrl.core.types import Sample, Span


def make_sample(n=6, spans=None, **kw):
    return Sample(
        sample_id="s0",
        episode_id="e0",
        policy_version=0,
        prompt_ids=[1, 2, 3],
        response_ids=list(range(10, 10 + n)),
        behavior_logprobs=[-1.0] * n,
        messages=[{"role": "user", "content": "hi"}],
        spans=spans if spans is not None else [Span(0, n)],
        **kw,
    )


# ---- types -----------------------------------------------------------------


def test_sample_rejects_length_mismatch():
    with pytest.raises(ValueError):
        Sample("s", "e", 0, [1], [1, 2], [-1.0], [], [Span(0, 2)])


def test_sample_rejects_bad_spans():
    with pytest.raises(ValueError):
        make_sample(4, spans=[Span(0, 5)])  # past the end
    with pytest.raises(ValueError):
        make_sample(4, spans=[Span(0, 3), Span(2, 4)])  # overlap


def test_has_signal():
    assert not make_sample(spans=[Span(0, 6, reward=0)]).has_signal()
    assert not make_sample(spans=[Span(0, 6)]).has_signal()
    assert make_sample(spans=[Span(0, 6, reward=-1)]).has_signal()
    assert make_sample(spans=[Span(0, 6, reward=0, hints=["be brief"])]).has_signal()


# ---- majority vote -----------------------------------------------------------


@pytest.mark.parametrize(
    "votes,expected",
    [
        ([1, 1, -1], 1),
        ([-1, -1, 1], -1),
        ([1, -1], 0),  # tie
        ([1, 1, 0, 0], 0),  # tie at the top
        ([1, None, None], 1),  # abstentions ignored
        ([None, None], None),  # all abstained -> caller drops
        ([0, 0, 1], 0),
    ],
)
def test_majority_vote(votes, expected):
    assert majority_vote(votes) == expected


# ---- advantages --------------------------------------------------------------


def test_single_span_matches_exp1_formula():
    s = make_sample(4, spans=[Span(0, 4, reward=-1, hint="h")])
    old = torch.tensor([-1.0, -2.0, -3.0, -0.5])
    teacher = torch.tensor([-0.5, -2.5, 0.0, -0.5])
    adv = token_advantages(s, old, teacher, w_rl=1.0, w_opd=1.0, clip_c=1.0)
    expected = -1 + (teacher - old).clamp(-1, 1)
    assert torch.allclose(adv, expected)


def test_teacher_prefers_token_gives_positive_advantage():
    s = make_sample(1, spans=[Span(0, 1, reward=None, hint="h")])
    adv = token_advantages(s, torch.tensor([-2.0]), torch.tensor([-1.0]), 1.0, 1.0, 1.0)
    assert adv.item() > 0


def test_spans_are_independent():
    # timing span negative, content span positive: content tokens must not see the timing penalty
    s = make_sample(5, spans=[Span(0, 1, "decision", reward=-1), Span(1, 5, "content", reward=1)])
    old = torch.zeros(5)
    adv = token_advantages(s, old, None, w_rl=1.0, w_opd=1.0, clip_c=1.0)
    assert adv.tolist() == [-1, 1, 1, 1, 1]


def test_tokens_outside_spans_get_zero():
    s = make_sample(4, spans=[Span(0, 2, reward=1)])
    adv = token_advantages(s, torch.zeros(4), None, 1.0, 1.0, 1.0)
    assert adv.tolist() == [1, 1, 0, 0]


def test_opd_off_ignores_hint_and_teacher():
    s = make_sample(2, spans=[Span(0, 2, reward=1, hint="h")])
    adv = token_advantages(s, torch.zeros(2), None, w_rl=1.0, w_opd=0.0, clip_c=1.0)
    assert adv.tolist() == [1, 1]


def test_hint_without_teacher_raises():
    s = make_sample(2, spans=[Span(0, 2, hint="h")])
    with pytest.raises(ValueError):
        token_advantages(s, torch.zeros(2), None, 1.0, 1.0, 1.0)


# ---- loss --------------------------------------------------------------------


def test_rho_one_gradient_is_minus_adv_grad_logp():
    logits = torch.randn(4, 7, requires_grad=True)
    ids = torch.tensor([1, 3, 5, 0])
    logp = torch.log_softmax(logits, -1).gather(1, ids[:, None]).squeeze(1)
    adv = torch.tensor([1.0, -0.5, 2.0, 0.0])
    policy_loss(logp, logp.detach(), adv, [(0, 4)]).backward()
    got = logits.grad.clone()

    logits.grad = None
    logp2 = torch.log_softmax(logits, -1).gather(1, ids[:, None]).squeeze(1)
    (-(adv * logp2).mean()).backward()
    assert torch.allclose(got, logits.grad, atol=1e-6)


def test_clipping_stops_gradient_outside_trust_region():
    new = torch.tensor([math.log(2.0)], requires_grad=True)  # rho = 2 > 1 + eps_hi
    policy_loss(new, torch.tensor([0.0]), torch.tensor([1.0]), [(0, 1)]).backward()
    assert new.grad.item() == 0.0  # positive advantage, ratio already clipped
    new.grad = None
    policy_loss(new, torch.tensor([0.0]), torch.tensor([-1.0]), [(0, 1)]).backward()
    assert new.grad.item() != 0.0  # negative advantage is never clipped from above


def test_each_span_is_averaged_on_its_own():
    """A 2-token decision span gets the same gradient whether or not an 8-token content span follows."""
    adv = torch.ones(10)
    with_content = torch.zeros(10, requires_grad=True)
    policy_loss(with_content, with_content.detach(), adv, [(0, 2), (2, 10)]).backward()
    alone = torch.zeros(2, requires_grad=True)
    policy_loss(alone, alone.detach(), adv[:2], [(0, 2)]).backward()
    assert torch.allclose(with_content.grad[:2], alone.grad)
    assert torch.allclose(with_content.grad[2:], torch.full((8,), -1 / 8))


def test_tokens_outside_spans_and_empty_spans_add_nothing():
    logp = torch.zeros(4, requires_grad=True)
    policy_loss(logp, logp.detach(), torch.ones(4), [(0, 2), (4, 4)]).backward()
    assert logp.grad.tolist() == [-0.5, -0.5, 0.0, 0.0]


def test_truncated_is_weight_and_its_effect():
    old = torch.zeros(4)
    behavior = torch.log(torch.tensor([1.0, 2.0, 0.5, 0.1]))  # pi_old / pi_b = 1, 0.5, 2, 10
    w = truncated_is_weight(old, behavior, cap=2.0)
    assert w.tolist() == pytest.approx([1.0, 0.5, 2.0, 2.0])
    logp = torch.zeros(4, requires_grad=True)
    policy_loss(logp, logp.detach(), torch.ones(4), [(0, 4)], is_weight=w).backward()
    assert logp.grad.tolist() == pytest.approx([-0.25, -0.125, -0.5, -0.5])


# ---- hint selection ----------------------------------------------------------


def test_topk_overlap():
    student = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]])
    assert topk_overlap(student, student) == 8
    teacher = torch.tensor([[4, 9, 9, 1], [0, 0, 0, 0]])
    assert topk_overlap(student, teacher) == 2


# ---- choice ------------------------------------------------------------------


def test_choice_masks_and_floors():
    logps = {"SILENT": 0.0, "[FEED]": -20.0, "[PUSH]": -1.0}
    _, probs = sample_choice(logps, allowed={"SILENT", "[FEED]"}, p_min=0.05, rng=random.Random(0))
    assert probs["[PUSH]"] == 0.0
    assert probs["[FEED]"] >= 0.05
    assert math.isclose(sum(probs.values()), 1.0)


def test_choice_samples_only_allowed():
    rng = random.Random(1)
    logps = {"SILENT": 0.0, "[FEED]": 0.0, "[PUSH]": 5.0}
    picks = {sample_choice(logps, {"SILENT", "[FEED]"}, 0.05, rng)[0] for _ in range(200)}
    assert picks == {"SILENT", "[FEED]"}


def test_choice_rejects_impossible_floor():
    with pytest.raises(ValueError):
        sample_choice({"a": 0.0, "b": 0.0, "c": 0.0}, {"a", "b", "c"}, 0.4, random.Random(0))


# ---- store -------------------------------------------------------------------


def test_jsonl_round_trip(tmp_path):
    s = make_sample(
        3,
        spans=[Span(0, 1, "decision", reward=-0.5, hints=["later"]), Span(1, 3, "content", reward=1.0)],
        feedback=[{"type": "snooze"}],
        choice_probs={"SILENT": 0.2, "[FEED]": 0.8},
        meta={"votes": [1, None]},
    )
    path = tmp_path / "samples.jsonl"
    store.append(path, [s, s])
    back = store.read(path)
    assert back == [s, s]
    src = store.JsonlSource(path)
    assert len(src.collect(None, 1)) == 1 and len(src.collect(None, 5)) == 1 and src.collect(None, 1) == []
