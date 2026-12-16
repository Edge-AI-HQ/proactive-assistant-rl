"""GSM8K data for exp1 (exp1 §2.1).

Raw splits are the official GSM8K release (MIT), the same data as HF `openai/gsm8k`, fetched as JSONL so no
extra dependency is needed. The eval set is the first 36 problems of the test split.

    python -m exp1_preference.data students --model Qwen/Qwen2.5-1.5B-Instruct --n-train 300

Grading scenario: a weak model writes one student solution per problem, offline and fixed, with about 30%
of them wrong (real mistakes, not injected ones).
"""

from __future__ import annotations

import argparse
import json
import random
import re
import urllib.request
from pathlib import Path

DATA = Path(__file__).parent / "data"
RAW = DATA / "raw"
URL = "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/{split}.jsonl"

_NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def load_split(split: str) -> list[dict]:
    """Each item: {"idx", "question", "answer" (full solution), "gold" (final number as a string)}."""
    path = RAW / f"{split}.jsonl"
    if not path.exists():
        RAW.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(URL.format(split=split), path)
    items = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return [
        {
            "idx": i,
            "question": x["question"],
            "answer": x["answer"],
            "gold": normalize(x["answer"].split("####")[-1]),
        }
        for i, x in enumerate(items)
    ]


def normalize(num: str) -> str:
    num = num.strip().replace(",", "").rstrip(".")
    try:
        return str(float(num)).rstrip("0").rstrip(".")
    except ValueError:
        return num


def final_number(text: str) -> str | None:
    """The last number in a free-form answer; that is what accuracy compares (regex only, no API)."""
    found = _NUMBER.findall(text)
    return normalize(found[-1]) if found else None


def eval_problems() -> list[dict]:
    return load_split("test")[:36]


STUDENT_PROMPT = "Solve this math problem. Show your working, then give the final number.\n\n{question}"
WRONG_FRACTION = 0.3


def student_solutions(split: str) -> list[dict]:
    """Problems with a fixed "student" solution; split is "train" or "eval"."""
    return json.loads((DATA / f"student_solutions_{split}.json").read_text())


def pick_solution(generate, problem: dict, want_wrong: bool, attempts: int = 4) -> dict:
    """Sample until the solution's correctness matches what we want; keep the last try otherwise."""
    for _ in range(attempts):
        text = generate([{"role": "user", "content": STUDENT_PROMPT.format(question=problem["question"])}])
        correct = final_number(text) == problem["gold"]
        if correct != want_wrong:
            break
    return {**problem, "student": text, "student_correct": correct}


def build_student_solutions(model_name: str, n_train: int, seed: int = 0) -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from pinrl.engine.base import POLICY
    from pinrl.engine.hf import HFEngine
    from pinrl.train.trainer import pick_device

    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name).to(pick_device("auto"))
    engine = HFEngine(model, tok, max_new_tokens=512)

    def generate(messages):
        return engine.generate(messages, POLICY).text

    rng = random.Random(seed)
    for split, problems in (("eval", eval_problems()), ("train", rng.sample(load_split("train"), n_train))):
        wrong = set(rng.sample(range(len(problems)), round(WRONG_FRACTION * len(problems))))
        out = [pick_solution(generate, p, i in wrong) for i, p in enumerate(problems)]
        (DATA / f"student_solutions_{split}.json").write_text(json.dumps(out, ensure_ascii=False))
        print(f"{split}: {len(out)} solutions, {sum(not x['student_correct'] for x in out)} wrong")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    st = sub.add_parser("students")
    st.add_argument("--model", required=True)
    st.add_argument("--n-train", type=int, default=300)
    args = ap.parse_args()
    build_student_solutions(args.model, args.n_train)
