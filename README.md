# proactive-assistant-rl

Online reinforcement learning from conversational feedback: an assistant learns how a user wants to be helped,
and when to speak up, from the user's next message.

![One conversation goes to the reward model, which outputs a score and a hint; RL applies the score to every token of the reply, distillation uses the hint to change only some of them, and both update the agent](docs/learning-loop.svg)

*How one user reply becomes one update. The conversation and the token labels are an illustration, not model
output.*

Everything is written from scratch in PyTorch + PEFT, with no RL framework. After each assistant turn, a reward
model (RM) reads the reply and the user's next message and produces two training signals:

- **a reward:** the RM votes +1 or −1; the majority of m votes is the score (a tie gives 0);
- **a hint:** a short correction. By default the frozen base model, with the hint appended to the last user
  message, is the teacher for on-policy self-distillation (OPD).

Both enter one per-token advantage, `A_t = w_rl·r + w_opd·clip(log π_teacher − log π_old, −C, C)`, trained
with a clipped policy-gradient loss on LoRA weights.

## Experiments

| | Task | Code | Design doc |
|---|---|---|---|
| Experiment 1 | Learn a user's preference: the agent solves GSM8K problems for a simulated user who has a hidden style preference and asks for rewrites | `exp1_preference/` | [exp1-preference-rl.md](docs/exp1-preference-rl.md) |
| Experiment 2 (to do) | A proactive assistant (Pin AI): at each decision point, stay silent, add a card to the feed, or send a push, and learn from how the user reacts | `exp2_proactive/` | [exp2-pinai-proactive-rl.md](docs/exp2-pinai-proactive-rl.md) |

Both share one base package, `pinrl/`. The [engineering plan](docs/engineering-plan.md) describes its modules,
interfaces and build phases. The design docs are the spec; code comments cite their sections as `exp1 §4.2`.

## Setup

Python 3.11+.

```bash
pip install -e ".[dev,cloud]"
cp .env.example .env              # then fill in the keys
set -a && source .env && set +a   # load them before a run
```

| Key | Used for |
|---|---|
| `DEEPSEEK_API_KEY` | The simulated user of experiment 1: DeepSeek V4.1 Flash, thinking off |
| `OPENROUTER_API_KEY` | Claude through OpenRouter: the evaluator of experiment 1 (Sonnet 5.5), the LLM user and the RM of experiment 2 (Haiku 5.5) |
| `MODAL_TOKEN_ID`, `MODAL_TOKEN_SECRET` | Launching runs on Modal |

`.env` is git-ignored; never put a key in a config. Any OpenAI-compatible vendor works: edit the LLM specs in
`*/configs/cloud.yaml`. The evaluator of experiment 1 must come from a different vendor than the simulated user
and the RM (exp1 §2.3).

## Running on Modal

Training runs in the cloud. `scripts/modal_train.py` starts one container with two H100s: GPU 0 runs the vLLM
server (`scripts/serve_vllm.sh`: the policy LoRA and the frozen base), GPU 1 runs the trainer with the
experiment's `configs/cloud.yaml`. Model weights are cached in the Modal volume `hf-cache`; run directories go
to the volume `pinrl-runs`. Only the two API keys above are sent to the container, not the whole `.env`.

`--detach` keeps a run going if the local client disconnects. Each run is its own container, so groups and seeds
can run in parallel.

## Experiment 1

```bash
modal run --detach scripts/modal_train.py --args "--group combined --seed 0"
modal volume get pinrl-runs exp1 runs/modal   # download the run directories
```

- Groups: `--group base|rl_only|opd_only|combined`.
- Overrides: `--set key=value` or `--set exp.key=value`. Start with a smoke run:
  `--set steps=2 --set batch_size=4 --set exp.eval_n=4 --set exp.accuracy_n=8`.
- Replay: `--replay /runs/exp1/student/combined-seed0/samples.jsonl` retrains on recorded samples (no simulator,
  no RM), e.g. the samples of a `combined` run with `--group rl_only` to compare losses on the same data.

GSM8K is downloaded on first use. The eval set is the first 36 problems of the test split.

### Metric

**Preference score** (0 to 1, higher is better; `eval/pref_score`), scored by an LLM judge. The policy answers
36 held-out GSM8K problems, with neither the preference nor a hint in its prompt. The judge (Claude Sonnet 5.5)
scores how well each first reply matches the user's hidden preference: it should not look AI-written, and it
must still show every step. Each reply gets 5 votes; the score is the mean over votes and problems.

Experiment results:

| Preference score ↑ | Baseline | + RL | + Distillation | + Both |
|---|---|---|---|---|
| Qwen3.5-4B | 0.19 | 0.31 | 0.68 | **0.82** |

### Outputs

One directory per run, `<run_dir>/<scenario>/<group>-seed<k>/` (e.g. `/runs/exp1/student/combined-seed0/`):
`config.yaml`, `samples.jsonl` (replayable), `metrics.jsonl`, `judge_raw.jsonl`, `sessions.jsonl`, `adapters/`.

What to watch in `metrics.jsonl`:

- `eval/format_rate` should fall and `eval/accuracy` should not;
- `logp_gap` should stay near 0 (engine and trainer agree on the weights) and `is_weight` near 1 (samples are
  on-policy);
- `count/dropped_*` counts failed calls; a failure is dropped, never scored as reward 0.

### Where it stands

- Verified on Modal 2 x H100 with 2-step smoke runs only (Qwen3.5-4B, vLLM 0.35, 60.9M LoRA parameters,
  `logp_gap` ~0.01, ~25 s per step at batch 4).
- Not done yet: the Rewrite-SFT comparison group (M4), and the grading scenario's student solutions.

## Experiment 2 (to do)

When to speak up, and what to say. The code is a tested starting point, not a finished experiment, and there are
no results yet.

Built: the simulated day and user, the hard constraints, decision sampling, the per-span reward, a rule baseline
(`python3 -m exp2_proactive.metrics`) and the training loop.

To do:

- [ ] Make the right moment to speak depend on the user's preferences and context. In the current simulated world
  a few timing rules already match an oracle policy, so a trained model would have nothing to prove.
- [ ] Add a stronger rule baseline, the missing comparison groups (status quo, SFT) and a card-quality metric.
- [ ] Train on Modal with `--exp exp2_proactive`. The cloud config has not been run yet.
- [ ] Learn from real feedback: log stitching, offline evaluation and the gate model (P2 in the design doc).

## Tests

```bash
python3 -m pytest -q
ruff check . && ruff format --check .
```

The tests need no GPU, API key or network, only the `Qwen/Qwen2.5-1.5B-Instruct` tokenizer in the Hugging Face
cache; the model they train is a tiny random one.

## Contributing

Read [AGENTS.md](AGENTS.md) first: it holds the ground rules for people and coding agents alike (language,
dependencies, the data contract, failure handling, secrets). Run the tests and ruff before sending a change.

## Acknowledgements

- **GSM8K** (Cobbe et al., 2021, arXiv 2110.14168, MIT): the problems of experiment 1.

## License

[MIT](LICENSE).
