"""exp2 entry point: python -m exp2_proactive.run exp2_proactive/configs/cloud.yaml [key=value ...]

scripts/modal_train.py --exp exp2_proactive runs this on the GPU container, next to the vLLM server."""

from __future__ import annotations

import argparse
import logging

from exp2_proactive.metrics import make_metrics
from exp2_proactive.reward import ProactiveReward
from exp2_proactive.source import SimWorldSource
from pinrl.config import load
from pinrl.llm import make_llm
from pinrl.train.loop import run_online, setup


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("overrides", nargs="*", help="key=value or exp.key=value")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    cfg = load(args.config, args.overrides)
    x = cfg.exp
    log, trainer, engine = setup(cfg)
    source = SimWorldSource(
        trainer.tokenizer,
        make_llm(x["user_llm"]),
        log,
        seed=cfg.seed,
        p_min=x["p_min"],
        card_cap=x["card_cap"],
        push_cap=x["push_cap"],
        feedback_window=x["feedback_window"],
        p_complain=x["p_complain"],
    )
    reward = ProactiveReward(make_llm(x["rm"]), log, votes=x["votes"], lam=x["lam"])
    metrics = make_metrics(x["eval_days"], x["card_cap"], x["push_cap"])
    run_online(cfg, source, reward, trainer, engine, log, evaluate=metrics)


if __name__ == "__main__":
    main()
