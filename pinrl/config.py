"""Run config: one yaml per run = shared fields + an `exp:` section owned by the experiment."""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path

import yaml


@dataclass
class Config:
    model: str
    run_dir: str = "runs/dev"
    seed: int = 0
    # model and LoRA
    device: str = "auto"  # auto | cuda | mps | cpu
    dtype: str = "float32"
    lora_r: int = 32
    lora_alpha: int = 64
    lora_targets: list[str] = field(
        default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    )
    lr: float = 1e-5
    grad_clip: float = 1.0
    # engine
    engine: str = "hf"  # hf | vllm
    vllm_url: str = "http://localhost:8000"
    engine_workers: int = 1  # policy requests in flight at once: 1 for hf (single-stream), more for vllm
    max_new_tokens: int = 512
    # objective (exp1 §3)
    w_rl: float = 1.0
    w_opd: float = 1.0
    clip_c: float = 1.0
    eps_lo: float = 0.2
    eps_hi: float = 0.28
    tis_cap: float = 2.0  # truncated importance sampling: min(pi_old / pi_behavior, tis_cap)
    hint_topk: int = 4
    teacher: str = "base"  # base (frozen, adapter off) | policy
    # loop
    batch_size: int = 16
    steps: int = 50
    eval_every: int = 5
    max_collect_rounds: int = 50
    exp: dict = field(default_factory=dict)


def load(path: str | Path, overrides: list[str] = ()) -> Config:
    """overrides: "key=value" or "exp.key=value"; values are parsed as yaml (numbers, lists, bools)."""
    raw = yaml.safe_load(Path(path).read_text()) or {}
    raw.setdefault("exp", {})
    for item in overrides:
        key, _, value = item.partition("=")
        if key.startswith("exp."):
            raw["exp"][key[4:]] = yaml.safe_load(value)
        else:
            raw[key] = yaml.safe_load(value)
    known = {f.name for f in fields(Config)}
    unknown = set(raw) - known
    if unknown:
        raise ValueError(f"unknown config keys: {sorted(unknown)}")
    return Config(**raw)
