from pathlib import Path

import pytest

from pinrl.config import load
from pinrl.llm import make_llm

CONFIGS = sorted(Path(__file__).parent.parent.glob("exp*/configs/*.yaml"))


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.parts[-3])
def test_config_loads_and_builds_its_llms(path, monkeypatch):
    """The configs only run on paid GPUs: catch a misspelt key or a broken LLM spec here."""
    monkeypatch.setenv("DEEPSEEK_API_KEY", "x")
    monkeypatch.setenv("OPENROUTER_API_KEY", "x")
    cfg = load(path)
    assert cfg.engine == "vllm" and cfg.run_dir.startswith("/runs/")
    specs = [v for v in cfg.exp.values() if isinstance(v, dict)]
    assert specs
    for spec in specs:
        make_llm(spec)
