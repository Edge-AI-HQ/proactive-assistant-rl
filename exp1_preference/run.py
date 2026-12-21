"""exp1 entry point: wires the three exp1 plugins (Source, Reward, Metrics) into the shared loop.

scripts/modal_train.py runs this on the GPU container, next to the vLLM server:

python -m exp1_preference.run exp1_preference/configs/cloud.yaml --group combined --seed 0
python -m exp1_preference.run exp1_preference/configs/cloud.yaml --group rl_only --replay <run>/samples.jsonl
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from exp1_preference.data import eval_problems, load_split, student_solutions
from exp1_preference.metrics import Exp1Metrics
from exp1_preference.reward import RM
from exp1_preference.source import SimUser, SimUserSource
from pinrl import store
from pinrl.config import load
from pinrl.llm import make_llm
from pinrl.train.loop import run_online, setup

GROUPS = {  # exp1 §2.4; Rewrite-SFT comes with M4
    "base": ["steps=0"],
    "rl_only": ["w_opd=0"],
    "opd_only": ["w_rl=0"],
    "combined": [],
}

logger = logging.getLogger("pinrl")


def vendor(spec: dict) -> str:
    return spec.get("base_url") or spec["provider"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--group", choices=GROUPS, default="combined")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--set", action="append", default=[], help="override, e.g. steps=10 or exp.scenario=grading"
    )
    ap.add_argument(
        "--replay",
        type=Path,
        help="train on a recorded samples.jsonl instead of new sessions (no simulator, no RM): same data, "
        "another group's loss or other hyper-parameters",
    )
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    cfg = load(args.config, [*GROUPS[args.group], f"seed={args.seed}", *args.set])
    exp = cfg.exp
    scenario = exp["scenario"]
    name = f"{args.group}-seed{args.seed}" + ("-replay" if args.replay else "")
    cfg.run_dir = str(Path(cfg.run_dir) / scenario / name)
    if args.replay:
        replay = store.JsonlSource(args.replay)
        cfg.steps = len(replay) // cfg.batch_size
    log, trainer, engine = setup(cfg)

    # data (exp1 §2.1): 36 fixed eval problems, never trained on; accuracy on other test problems
    eval_items = eval_problems()
    eval_ids = {p["idx"] for p in eval_items}
    if scenario == "student":
        train_items = load_split("train")
    else:  # grading needs a fixed student solution per problem, generated offline
        train_items, eval_items = student_solutions("train"), student_solutions("eval")
    accuracy_items = [p for p in load_split("test") if p["idx"] not in eval_ids][: exp["accuracy_n"]]
    eval_items = eval_items[: exp.get("eval_n", len(eval_items))]  # smoke runs shrink the 36-problem set

    evaluator_spec = exp["evaluator"]
    if vendor(evaluator_spec) in {vendor(exp["sim_user"]), vendor(exp["rm"])}:
        logger.warning(
            "evaluator shares a vendor with the simulated user or RM: scores are provisional (exp1 §2.3)"
        )

    if args.replay:  # recorded samples already carry rewards, hints and the chosen hint
        source, reward = replay, lambda samples: samples
    else:
        # Source (exp1 §2.2): sessions with the simulated user; Reward (§1, §4.3): RM score + hints
        source = SimUserSource(
            SimUser(make_llm(exp["sim_user"]), scenario),
            train_items,
            log,
            exp.get("max_turns", 6),
            cfg.seed,
            workers=cfg.engine_workers,
        )
        reward = RM(
            make_llm(exp["rm"], engine),
            log,
            votes=exp.get("rm_votes", 3),
            score=cfg.w_rl != 0,
            hints=cfg.w_opd != 0,
        )
    # Metrics (exp1 §2.3)
    evaluate = Exp1Metrics(
        scenario,
        make_llm(evaluator_spec),
        log,
        eval_items,
        accuracy_items,
        votes=exp.get("eval_votes", 5),
        gen_workers=cfg.engine_workers,
    )
    run_online(cfg, source, reward, trainer, engine, log, evaluate)


if __name__ == "__main__":
    main()
