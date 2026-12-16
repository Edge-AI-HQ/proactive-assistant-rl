"""The shared training loop. It never knows which experiment it runs (engineering-plan §2.2)."""

from __future__ import annotations

import dataclasses
import random
import time
from collections.abc import Callable
from pathlib import Path
from typing import Protocol

import torch
import yaml

from pinrl import store
from pinrl.config import Config
from pinrl.core.types import Sample
from pinrl.engine.base import POLICY, Engine
from pinrl.engine.hf import HFEngine
from pinrl.engine.vllm import VLLMEngine
from pinrl.obs import RunLog
from pinrl.train.trainer import Trainer, load_policy


class Source(Protocol):
    def collect(self, engine: Engine | None, n: int) -> list[Sample]:
        """About n samples whose feedback is complete and whose spans are cut; reward/hints still empty."""
        ...


class Reward(Protocol):
    def __call__(self, samples: list[Sample]) -> list[Sample]:
        """Fill span.reward and span.hints. Drop (and count) samples whose simulator/RM calls failed."""
        ...


Metrics = Callable[[Engine], dict[str, float]]


def setup(cfg: Config) -> tuple[RunLog, Trainer, Engine]:
    """What every experiment needs before plugging in its Source, Reward and Metrics: seeds, the run directory
    with a copy of the config, the policy with its LoRA and trainer, and the engine that serves it."""
    if cfg.engine not in ("hf", "vllm"):
        raise ValueError(f"unknown engine {cfg.engine!r}: hf | vllm")
    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    log = RunLog(cfg.run_dir)
    (log.dir / "config.yaml").write_text(yaml.safe_dump(dataclasses.asdict(cfg), sort_keys=False))
    model, tokenizer = load_policy(cfg)
    if cfg.engine == "hf":  # one process, no server (the tests): generates with the trainer's own weights
        engine = HFEngine(model, tokenizer, cfg.max_new_tokens)
    else:  # every training run: an HTTP client for the vLLM server on the other GPU
        engine = VLLMEngine(cfg.vllm_url, cfg.model, tokenizer, cfg.max_new_tokens)
    return log, Trainer(model, tokenizer, cfg), engine


def run_online(
    cfg: Config,
    source: Source,
    reward: Reward,
    trainer: Trainer,
    engine: Engine,
    log: RunLog,
    evaluate: Metrics | None = None,
) -> None:
    """Collect -> score -> update -> push the new LoRA to the engine; collection and update never overlap."""
    run_dir = Path(cfg.run_dir)
    if evaluate:
        log.log(0, **{f"eval/{k}": v for k, v in evaluate(engine).items()})
    carry: list[Sample] = []  # sessions can overshoot the batch; extras train next step (one version stale)
    for step in range(1, cfg.steps + 1):
        t_collect = t_reward = 0.0
        batch, carry = carry, []
        rounds = 0
        while len(batch) < cfg.batch_size:
            rounds += 1
            if rounds > cfg.max_collect_rounds:
                raise RuntimeError(
                    f"only {len(batch)} usable samples after {rounds - 1} rounds; see drop counters"
                )
            t0 = time.perf_counter()
            collected = source.collect(engine, cfg.batch_size - len(batch))
            t1 = time.perf_counter()
            scored = reward(collected)
            t_collect += t1 - t0
            t_reward += time.perf_counter() - t1
            kept = [s for s in scored if s.has_signal()]
            log.count("collected", len(collected))
            log.count("dropped_no_signal", len(scored) - len(kept))
            batch += kept
        batch, carry = batch[: cfg.batch_size], batch[cfg.batch_size :]

        t0 = time.perf_counter()
        metrics = trainer.step(batch)
        t_update = time.perf_counter() - t0
        store.append(run_dir / "samples.jsonl", batch)  # after the step, so the chosen hints are recorded
        engine.load_adapter(trainer.export(run_dir / "adapters" / "latest"), POLICY)
        rewards = [sp.reward for s in batch for sp in s.spans if sp.reward is not None]
        log.log(
            step,
            **metrics,
            reward_mean=sum(rewards) / max(len(rewards), 1),
            stale_frac=sum(s.policy_version < engine.version - 1 for s in batch) / len(batch),
            time_collect=t_collect,
            time_reward=t_reward,
            time_update=t_update,
        )
        if evaluate and step % cfg.eval_every == 0:
            trainer.export(run_dir / "adapters" / f"step_{step:04d}")
            log.log(step, **{f"eval/{k}": v for k, v in evaluate(engine).items()})
