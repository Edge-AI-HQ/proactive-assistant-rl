# AGENTS.md

Rules for coding agents and contributors working in this repository. The [README](README.md) explains what the
project is and how to run it; read it first.

## Map

- `pinrl/`: the shared base: sample contract, advantage, loss, hint selection, inference engines, LLM client,
  judge runtime, trainer and training loop.
- `exp1_preference/`: preference learning on GSM8K. An agent helps a simulated user with GSM8K problems; the
  user has a hidden style preference and asks for rewrites. Each (reply, next user message) pair gives a ±1 RM
  score for RL and a hint for on-policy self-distillation (OPD), where the model with the hint is the teacher.
  The two losses are added.
- `exp2_proactive/`: the same loop applied to "when to speak and what to say".
- `docs/`: the design docs, which are the spec: `exp1-preference-rl.md`, `exp2-pinai-proactive-rl.md`,
  `engineering-plan.md`. Code comments cite their sections as `exp1 §4.2`. If code and a doc disagree, ask
  before changing either.

## Language

Everything committed to the repo is in English: code, identifiers, comments, docstrings, log messages, prompts,
configs, tests, the design docs, README, this file and commit messages. This holds whatever language the
conversation with the maintainer is in. When you add or change a doc section, keep its section number stable
or update every `§` reference to it.

## Ground rules

- **Our own code.** Never copy code or prompts from other projects.
- **No RL framework** (slime, veRL, TRL, ...). PyTorch + PEFT for training, vLLM for generation. Training runs
  happen only in the cloud (Modal, `configs/cloud.yaml`); `HFEngine` is for the tests and offline data
  generation. Do a 2-step smoke run before a full one.
- **`pinrl/core/` is pure functions** depending only on PyTorch and the standard library, each with a unit test.
- **Dependency direction:** experiments import `pinrl`; `pinrl` never imports an experiment. Experiments plug
  into the loop through `Source`, `Reward` and `Metrics` (`pinrl/train/loop.py`).
- **`Sample` is the only data contract** between modules (`pinrl/core/types.py`). Keep it backward-compatible:
  `samples.jsonl` files are replayed.
- **Never re-tokenize.** Train on the `prompt_ids`, `response_ids` and `behavior_logprobs` the engine returned.
- **A failure is not a judgment.** A failed simulator, RM, evaluator or API call drops the sample (or eval item)
  and increments a counter; it is never scored as reward 0. Transient failures raise `LLMError`; configuration
  errors raise `LLMConfigError` and stop the run.
- **Plain sampling for the policy:** temperature 1, no top-k/top-p/min-p, no penalties, so behavior logprobs
  equal the trainer's distribution. Set every knob explicitly in each engine: checkpoints ship their own
  sampling defaults, and both transformers and vLLM apply them to anything left unset. `logp_gap` in
  `metrics.jsonl` must stay near 0.
- **Secrets** come from environment variables named in the config (`api_key_env`), kept in the git-ignored
  `.env` (template: `.env.example`) and loaded with `set -a && source .env && set +a`. Never put a key in a
  config, log or commit, and never print `.env`.
- Keep changes minimal; no abstraction without a current user (see the engineering plan, section 5).

## Public repository

The repo is meant to be open source. Everything committed must be fit to publish:

- No personal or private data: no local paths, user names, emails, tokens, run outputs (`runs/` is ignored) or
  real user conversations. Fixtures and examples are synthetic.
- No company-internal material: no internal URLs, private repository paths or contents, internal doc names,
  database tables, production model settings or unreleased product data. Describe a product setting in general
  terms, as `docs/exp2-pinai-proactive-rl.md` §1 does.
- Data and third-party material only under a license that allows redistribution. Record its source and
  license where it is used and in the README's Acknowledgements.
- When you add, move or remove a module, command or config field, update the README (run commands, keys) and the
  engineering plan (§2.3 modules, §2.4 layout) in the same change.

## Commands

```bash
pip install -e ".[dev,cloud]"
python3 -m pytest -q          # all tests; no GPU, API or network; needs the Qwen2.5-1.5B-Instruct tokenizer cached
ruff check . && ruff format --check .
set -a && source .env && set +a   # DEEPSEEK_API_KEY, OPENROUTER_API_KEY
modal run --detach scripts/modal_train.py --args "--group combined --seed 0"   # experiment 1, 2 x H100
modal run --detach scripts/modal_train.py --exp exp2_proactive                 # experiment 2 (to do, see the README)
```

Run the tests and both ruff checks before every commit.
