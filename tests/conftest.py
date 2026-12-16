import logging

import pytest
import torch
from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM

from pinrl.config import Config
from pinrl.engine.hf import HFEngine
from pinrl.train.trainer import Trainer, wrap_lora

TOKENIZER = "Qwen/Qwen2.5-1.5B-Instruct"  # only the tokenizer is used; the model below is tiny and random

logging.basicConfig(level=logging.INFO)


@pytest.fixture(scope="session")
def tokenizer():
    try:
        return AutoTokenizer.from_pretrained(TOKENIZER, local_files_only=True)
    except OSError:
        pytest.skip(f"tokenizer {TOKENIZER} is not in the local HF cache")


def tiny_cfg(tmp_path, **kw) -> Config:
    base = {
        "model": "tiny",
        "run_dir": str(tmp_path / "run"),
        "device": "cpu",
        "lora_r": 4,
        "lora_alpha": 8,
        "lora_targets": ["q_proj", "v_proj"],
        "lr": 1e-3,
        "max_new_tokens": 8,
        "batch_size": 2,
        "steps": 2,
        "eval_every": 1,
    }
    base.update(kw)
    return Config(**base)


@pytest.fixture
def tiny(tokenizer, tmp_path):
    """(cfg, trainer, engine) around a 1-layer random Qwen2 that runs on CPU in milliseconds."""

    def make(**kw):
        torch.manual_seed(0)
        cfg = tiny_cfg(tmp_path, **kw)
        base = Qwen2ForCausalLM(
            Qwen2Config(
                vocab_size=len(tokenizer),
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=1,
                num_attention_heads=2,
                num_key_value_heads=1,
                tie_word_embeddings=True,
            )
        )
        model = wrap_lora(base, cfg)
        return cfg, Trainer(model, tokenizer, cfg), HFEngine(model, tokenizer, cfg.max_new_tokens)

    return make
