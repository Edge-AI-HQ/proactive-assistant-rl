import json
import math
import random

import pytest
import torch
from transformers import GenerationConfig

from pinrl import store
from pinrl.core.types import Sample, Span
from pinrl.engine.base import POLICY
from pinrl.obs import RunLog
from pinrl.train.loop import run_online

MSG = [{"role": "user", "content": "What is 2 + 3?"}]


def sample_from(engine, i=0, reward=1.0, hints=()):
    g = engine.generate(MSG, adapter=POLICY)
    return Sample(
        sample_id=f"s{i}",
        episode_id="e",
        policy_version=engine.version,
        prompt_ids=g.prompt_ids,
        response_ids=g.response_ids,
        behavior_logprobs=g.logprobs,
        messages=MSG,
        spans=[Span(0, len(g.response_ids), reward=reward, hints=list(hints))],
    )


# ---- engine ------------------------------------------------------------------


def test_generate_logprobs_match_trainer_forward(tiny):
    _cfg, trainer, engine = tiny()
    s = sample_from(engine)
    logp, _ = trainer._forward(s.prompt_ids, s.response_ids, adapter=True, k=0)
    assert torch.allclose(logp, torch.tensor(s.behavior_logprobs), atol=1e-4)


def test_generate_ignores_checkpoint_sampling_defaults(tiny):
    """transformers >= 4.50 swaps in the checkpoint's sampling defaults for fields left at the library
    default; the engine must still sample plainly, or behavior logprobs stop describing the sampler."""
    _cfg, _trainer, engine = tiny()
    base = engine.model.get_base_model()
    base.generation_config = GenerationConfig(temperature=0.6, top_p=0.95, repetition_penalty=1.1)
    base.generation_config.transformers_version = "4.51.3"
    seen = []
    prepare = base._prepare_generation_config

    def spy(*args, **kwargs):
        cfg, model_kwargs = prepare(*args, **kwargs)
        seen.append(cfg)
        return cfg, model_kwargs

    base._prepare_generation_config = spy
    engine.generate(MSG, adapter=POLICY)
    assert (seen[0].temperature, seen[0].top_p, seen[0].top_k) == (1.0, 1.0, 0)
    assert seen[0].repetition_penalty in (None, 1.0)


def test_prefix_is_part_of_response_and_matches_score(tiny):
    _cfg, _trainer, engine = tiny()
    prefix_ids = engine.tokenizer.encode("[FEED]", add_special_tokens=False)
    g = engine.generate(MSG, adapter=POLICY, prefix="[FEED]")
    assert g.response_ids[: len(prefix_ids)] == prefix_ids
    scored = engine.score(MSG, ["[FEED]"], adapter=POLICY)[0]
    assert scored == pytest.approx(g.logprobs[: len(prefix_ids)], abs=1e-5)


def test_adapter_none_uses_base_weights(tiny):
    _cfg, trainer, engine = tiny()
    with torch.no_grad():  # make the LoRA non-trivial so base and policy differ
        for p in trainer.params:
            p.add_(0.5)
    base = engine.score(MSG, ["hello"], adapter=None)[0]
    policy = engine.score(MSG, ["hello"], adapter=POLICY)[0]
    assert base != pytest.approx(policy, abs=1e-6)


# ---- trainer -----------------------------------------------------------------


@pytest.mark.parametrize("reward,direction", [(1.0, 1), (-1.0, -1)])
def test_step_moves_logprob_in_reward_direction(tiny, reward, direction):
    _cfg, trainer, engine = tiny(lr=5e-2, w_opd=0.0)
    s = sample_from(engine, reward=reward)
    before = trainer._forward(s.prompt_ids, s.response_ids, True, 0)[0].sum().item()
    trainer.step([s])
    after = trainer._forward(s.prompt_ids, s.response_ids, True, 0)[0].sum().item()
    assert (after - before) * direction > 0


def test_hint_selection_records_choice(tiny):
    _cfg, trainer, engine = tiny()
    s = sample_from(engine, reward=0, hints=["Answer in plain sentences.", "Avoid markdown and lists."])
    m = trainer.step([s])
    assert s.spans[0].hint in s.spans[0].hints
    assert m["hinted_frac"] == 1.0
    assert m["is_weight"] == pytest.approx(1.0, abs=1e-3)  # fresh samples are on-policy


def test_stale_sample_is_reweighted_and_capped(tiny):
    """A token the behavior policy sampled at 1/10 of the current probability gets weight tis_cap, not 10."""
    _cfg, trainer, engine = tiny(tis_cap=2.0)
    s = sample_from(engine)
    s.behavior_logprobs = [lp - math.log(10) for lp in s.behavior_logprobs]
    assert trainer.step([s])["is_weight"] == pytest.approx(2.0, abs=1e-3)


# ---- loop --------------------------------------------------------------------


class ScriptedSource:
    def __init__(self):
        self.i = 0

    def collect(self, engine, n):
        out = []
        for _ in range(n + 1):  # overshoot on purpose: extras must carry over
            out.append(sample_from(engine, self.i))
            self.i += 1
        return out


def scripted_reward(log):
    rng = random.Random(0)

    def reward(samples):
        kept = []
        for s in samples:
            if s.sample_id.endswith("3"):  # pretend the RM call failed: drop and count, never r = 0
                log.count("dropped_rm_failure")
                continue
            s.spans[0].reward = rng.choice([-1, 0, 1])
            s.spans[0].hints = ["Avoid markdown.", "Show every step in plain sentences."]
            kept.append(s)
        return kept

    return reward


def test_run_online_end_to_end(tiny):
    cfg, trainer, engine = tiny()
    log = RunLog(cfg.run_dir)
    run_online(
        cfg, ScriptedSource(), scripted_reward(log), trainer, engine, log, evaluate=lambda e: {"x": 1.0}
    )

    run = log.dir
    samples = store.read(run / "samples.jsonl")
    assert len(samples) == cfg.batch_size * cfg.steps
    assert all(s.spans[0].hint is not None for s in samples)  # chosen hint is recorded
    assert not any(s.sample_id.endswith("3") for s in samples)
    metrics = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
    train_rows = [m for m in metrics if "loss" in m]
    assert len(train_rows) == cfg.steps
    assert all(m["logp_gap"] < 1e-3 for m in train_rows)
    assert metrics[-1]["count/dropped_rm_failure"] >= 1
    assert sum("eval/x" in m for m in metrics) == cfg.steps + 1  # baseline + every step
    assert (run / "adapters" / "latest" / "adapter_config.json").exists()
    assert engine.version == cfg.steps
