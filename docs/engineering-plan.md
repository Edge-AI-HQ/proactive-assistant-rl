# Engineering plan: one shared base for both experiments

> Scope: engineering only (modules, interfaces, repository layout, build phases, testing) for
> [Experiment 1](exp1-preference-rl.md) and [Experiment 2](exp2-pinai-proactive-rl.md). For the method and the
> experiment design, the two experiment docs are authoritative.

---

## 0. Conclusion

**The code can be shared, and it should be.** The training loops of the two experiments have the same shape:

```
collect samples ──▶ score (reward + hint) ──▶ teacher forward ──▶ per-token advantage ──▶ loss, update ──▶ push new LoRA back to the inference engine
```

Only three things really differ: **where samples come from, how they are scored, and which metrics to watch**. These three become three plugins in each experiment's directory. Everything else goes into the shared `pinrl/`.

| Part | Experiment 1 | Experiment 2 | Where it lives |
|---|---|---|---|
| Sample structure | One reward for the whole reply | One reward each for the decision span and the content span | **Shared**: `Sample` + `Span`; Experiment 1 is the special case with a single span |
| Advantage, loss, hint selection | ✓ | ✓ (per span) | **Shared** `pinrl/core` |
| Inference engine | Generate | Generate + score a few options + forced prefix | **Shared** `pinrl/engine` |
| LLM calls, multi-vote judging | RM voting | Text classification, backfill, hint extraction | **Shared** runtime; each experiment writes its own prompts |
| Trainer and loop | Synchronous online | P1 synchronous online; P2 offline training from logs | **Shared**, with two entry points: online and replay |
| Writing samples to disk and replay | Makes changing hyperparameters easy | The main path for P2 | **Shared** |
| Eval scheduling | ✓ | ✓ | **Shared**: the training loop calls it every `eval_every`; each experiment writes its own metrics |
| Sample source | Multi-turn sessions with a simulated user | Simulated world; stitched real logs | Per experiment (plugin `Source`) |
| Reward rules | RM ±1 | Feedback table + interruption cost + silence backfill | Per experiment (plugin `Reward`) |
| Metrics | Preference score, accuracy… | Opportunity recall, false triggers… | Per experiment (plugin `Metrics`) |

The only new code Experiment 2 needs is the simulated world, the hard constraints, the feedback table, log stitching and offline evaluation. All training code is reused.

---

## 1. Design principles

1. **One loop, three plugins**: `Source`, `Reward`, `Metrics`. The training loop does not know which experiment it is running.
2. **Data contract first**: `Sample` is the only data structure passed between modules. Everything is written to disk as JSONL and can be replayed offline.
3. **`core/` holds only pure functions**: they depend only on PyTorch and the standard library, and every function has a unit test.
4. **Abstract only for needs that are already certain**:
   - Per-span advantage is **done now**: Experiment 2 definitely needs it, and Experiment 1 is just the single-span special case. It costs a few extra lines, and the core will not need to change later;
   - Other features are added in the phase that uses them;
   - No RL framework, no plugin registry, no config framework such as Hydra.

---

## 2. Architecture

```
┌──────────────────────────── Experiment directories (each writes its own) ────────────────────────────┐
│  Source: simulated user / simulated world / log stitching    Reward: RM / feedback table    Metrics  │
└───────────┬────────────────────────────────────────────────────┬───────────────────────────────┬─────┘
            │ Sample (feedback complete)                         │ Sample (scored)               │
┌───────────▼────────────────────────────────────────────────────▼───────────────────────────────▼─────┐
│ pinrl/  engine · llm · judge · train(loop) · core · store · config · obs                             │
└──────────────────────────────────────────────────────────────────────────────────────────────────────┘
```

### 2.1 Data contract: `Sample` + `Span`

```python
@dataclass
class Span:
    start: int                      # interval [start, end) on response_ids
    end: int
    kind: str                       # "all" (Exp1) | "decision" | "content" (Exp2)
    reward: float | None = None     # None = no RL signal for this span
    hints: list[str] = field(default_factory=list)   # qualifying candidate hints
    hint: str | None = None         # the selected one (filled in at training time)

@dataclass
class Sample:
    sample_id: str
    episode_id: str                 # Exp1: session id; Exp2: one simulated day or one real run id
    policy_version: int
    prompt_ids: list[int]           # tokens the inference engine actually saw; never re-tokenized
    response_ids: list[int]         # tokens the inference engine actually generated
    behavior_logprobs: list[float]  # same length as response_ids; a length mismatch raises an error, never pad with 0
    messages: list[dict]            # raw messages, used to build prompts for the judge and the teacher
    spans: list[Span]
    feedback: list[dict]            # raw feedback. Exp1: [the user's next message]; Exp2: events such as exposure, confirmation, text, backfill
    choice_probs: dict[str, float] | None = None   # Exp2: probability of each allowed option at the moment of sampling
    meta: dict = field(default_factory=dict)        # for auditing: vote counts, which feedback-table row matched, trigger source, etc.
```

**How to split spans**:

- **Experiment 1**: the whole reply is one `Span(kind="all")`. The user's next message is `feedback[0]`; the RM's score and hints are set on this span.
- **Experiment 2**: the decision marker is one span and the card content is another; `SILENT` has only the decision span.

**Contract rules**:

- **`behavior_logprobs` must be the probability with which this sample was actually sampled.** Experiment 2 masks forbidden options and then applies a probability floor. It records the probability after this processing, not the model's raw output; otherwise the weights of the offline correction are wrong.
- Tokens that are not in any span get advantage 0.
- A sample is kept only if at least one span has a nonzero reward or a hint.
- Any failed call (simulator, judge, API) drops the sample and increments a counter by reason; it is **never recorded as reward 0** (a rule shared by both docs).

### 2.2 The three plugin interfaces

```python
class Source(Protocol):
    def collect(self, engine: Engine | None, n: int) -> list[Sample]: ...
        # returns samples with all feedback collected and spans already split; reward and hint are still empty

class Reward(Protocol):
    def __call__(self, samples: list[Sample]) -> list[Sample]: ...
        # fills span.reward and span.hints; samples whose calls fail are dropped and counted

Metrics = Callable[[Engine], dict[str, float]]
    # runs the fixed eval set; items whose calls fail are excluded and counted, not scored 0
```

| Plugin | Experiment 1 | Experiment 2 P1 (simulated world) | Experiment 2 P2 (real logs) | Later |
|---|---|---|---|---|
| `Source` | `SimUserSource`: runs multi-turn sessions, one sample per turn | `SimWorldSource`: advances a simulated clock and hands over a sample only after its feedback window closes; silent samples carry the backfill result | `LogSource`: stitches "decision → exposure → feedback → follow-up events" from product logs | `GatewaySource`: the live demo of Experiment 1 M6, collecting real conversations through an OpenAI-compatible gateway |
| `Reward` | RM scoring + hint extraction | Deterministic signals are looked up in a table; text and backfill go to the judge; the interruption cost is subtracted | Same as P1 | — |
| `Metrics` | Preference score, number of sessions that meet the target, accuracy, format-marker rate | Opportunity recall, speaking precision, false-trigger rate, card quality | SNIPS offline estimate | — |

The `JsonlSource` used for replay is shared and lives in `pinrl/store.py`.

### 2.3 Shared modules

| Module | Contents |
|---|---|
| `core/types.py` | `Sample`, `Span` |
| `core/advantage.py` | Majority vote; per-span mixed advantage: `A_t = w_rl · r_{s(t)} + w_opd · d_t · 1[span s(t) has a hint]` |
| `core/loss.py` | Clipped policy-gradient loss, averaged per span, with truncated importance sampling `w_t = min(exp(log π_old − b_t), c_max)` on sampled tokens (Experiment 1 §3.4); E5 adds the decision-marker weight from logged choice probabilities |
| `core/hint_select.py` | Selects a hint by top-k overlap, computed only on the tokens of that span |
| `core/choice.py` | Decision sampling for Experiment 2: mask forbidden options → probability floor → renormalize → sample; returns the chosen option and `choice_probs` |
| `engine/` | `Engine` protocol (see below); `VLLMEngine` (every training run: calls the vLLM server on GPU 0 over HTTP and hot-loads the LoRA under a new name each step), `HFEngine` (unit tests and offline data generation: one process, shares the trainer's weights) |
| `llm.py` | A single `complete(messages) -> str`: one implementation for OpenAI-compatible APIs (DeepSeek, OpenRouter, self-hosted vLLM), one for the Anthropic SDK, and one for self-hosted models through `Engine` (adapter disabled); concurrency, retries, timeouts. Used by the simulated user, the LLM user in the simulated world, the judge and the evaluator |
| `judge.py` | Concurrent multi-vote, parsing of `\boxed{}` and `[HINT]...[/HINT]`, single-vote abstention, raw outputs written to disk. **Contains no prompts** |
| `train/trainer.py` | Loads the base model and LoRA, checks the trainable parameter count, computes logprobs, runs the teacher forward (adapter disabled, each span with its own hint), updates, exports the LoRA |
| `train/loop.py` | `setup`: seed, run directory, policy + LoRA, trainer, engine (hf / vllm), shared by the entry points of both experiments; `run_online`: collect → score → update → sync. Replay = `run_online` + `JsonlSource` + identity scoring (Experiment 1's `--replay`); `LogSource` is added in E5 |
| `store.py` | JSONL append, read, replay; one directory per run |
| `obs.py` | Run directory, metrics log (JSONL), drop counters (see §2.6) |
| `config.py` | Reads yaml into `Config`; supports `key=value` / `exp.key=value` overrides |

**The inference engine provides only three primitives** and has no notion of a "decision":

```python
class Engine(Protocol):
    def generate(self, messages: list[dict], adapter: str | None, prefix: str | None = None) -> Generation: ...
        # prefix: forces the response to start with it (used by Exp2); returns prompt_ids, response_ids, behavior_logprobs, text
    def score(self, messages: list[dict], continuations: list[str], adapter: str | None) -> list[list[float]]: ...
        # per-token logprobs for several continuations (vLLM uses prompt_logprobs, HF runs a plain forward pass)
    def load_adapter(self, path: str, name: str) -> None: ...
```

The Experiment 2 decision = `score` scores `SILENT` / `[FEED]` / `[PUSH]` → `core.choice` samples → if the chosen option is to speak, `generate(prefix=...)` continues with the card. Which options are masked is decided by Experiment 2's `constraints.py`.

**Teacher forward passes are grouped by hint**: spans in the same sample that use the same hint are merged into one forward pass. Experiment 1 runs one per candidate; Experiment 2 has at most two hints (timing, content).

### 2.4 Repository layout

```
proactive-assistant-rl/
├── .env.example                  # the API keys and Modal tokens a run needs
├── pyproject.toml                # vllm is only an optional dependency (server) for the server on the GPU machine; the trainer uses HTTP
├── pinrl/
│   ├── core/                     # types, advantage, loss, hint_select, choice
│   ├── engine/                   # base (protocol), hf, vllm (HTTP client)
│   ├── train/                    # trainer, loop
│   ├── llm.py
│   ├── judge.py
│   ├── config.py
│   ├── store.py
│   └── obs.py
├── exp1_preference/
│   ├── data.py                   # GSM8K, the 36-problem eval set, student solutions for the grading scenario
│   ├── prompts.py                # RM scoring, hint extraction, the two simulated users, the evaluator
│   ├── source.py  reward.py  metrics.py  run.py   # source.py includes the simulated user
│   ├── configs/cloud.yaml        # groups are switched with --group
│   └── data/                     # student solutions for the grading scenario
├── exp2_proactive/
│   ├── world/day.py              # persona, timeline of a day, opportunity windows, do-not-disturb hours, clock, decision points
│   ├── world/reactor.py          # user reactions: exposure and annoyance by program, feedback-row choice and replies by LLM
│   ├── constraints.py            # hard constraints → allowed options
│   ├── prompts.py                # policy, LLM user, RM (row assignment + hint, confirming missed opportunities)
│   ├── source.py  reward.py  metrics.py  run.py   # source.py includes silence backfill; reward.py: feedback table, interruption cost
│   ├── configs/cloud.yaml
│   └── logs/                     # built in E5: stitcher (LogSource), offline_eval (SNIPS)
├── scripts/serve_vllm.sh         # vLLM server on GPU 0 in the cloud
├── scripts/modal_train.py        # either experiment on Modal: one container with 2 × H100, vLLM on GPU 0, trainer on GPU 1
├── tests/
└── docs/
```

- **Dependency direction**: `exp*` depends on `pinrl`; `pinrl` never imports any experiment directory; `core/` depends only on PyTorch and the standard library.
- What is specific to one experiment (simulated users, eval metrics, prompts) lives in that experiment's directory, not in `pinrl/`.

### 2.5 Configuration and running

- One yaml per run: a **shared section** (model, LoRA, engine, judge, `w_rl`, `w_opd`, C, ε, batch, steps, eval interval, seed) plus an **`exp:` section** (the experiment's own parameters). It is read into dataclasses; no config framework.
- Runs are launched on Modal: `modal run scripts/modal_train.py --exp exp1_preference --args "--group combined --seed 0"`, which calls `<exp>.run` with `<exp>/configs/cloud.yaml` in the container. Groups: `--group base|rl_only|opd_only|combined`. Experiment 2 takes its overrides as plain `key=value`.
- One directory per run: a copy of the config, `samples.jsonl`, `judge_raw.jsonl`, `metrics.jsonl`, `adapters/`, `eval/`.

### 2.6 Observability

Logged at every step:

- Number of samples kept, and number dropped by reason (simulator failure, judge failure, no reward and no hint);
- Judge failure rate, multi-vote agreement rate;
- Reward distribution and hint hit rate by span type;
- `mean|log π_old − b|` (whether the engine and trainer weights match);
- Loss, gradient norm, approximate KL to the base model;
- Per-step time breakdown: collection, judging, teacher forward, update.

Experiment 2 also logs: the distribution over the three options, the fraction masked by hard constraints, and the fraction that hits the probability floor.

---

## 3. Execution plan

| Phase | Contents | Depends on | Acceptance criteria | Rough estimate (1 person) |
|---|---|---|---|---|
| **E0 Skeleton + core** | Repository, `pyproject`, ruff + pytest; all of `core/` (including `Span` and `choice`); `store.py` | — | All unit tests pass: with a single span the result matches the Experiment 1 formula; two spans do not affect each other (a negative timing reward does not touch content tokens); tokens the teacher prefers more get a positive advantage; at ρ = 1 the gradient = `−A · ∇log π`; clipping; ties; hint selection; masked options have probability 0, the others are at or above the floor, and the total is 1; JSONL round-trips losslessly | 3–4 days |
| **E1 Engine + trainer** | `HFEngine` (generate, score, prefix); `Trainer`; `loop`; fake engine and fake judge | E0 | Smoke test: fake engine + scripted user + fake judge, no API and no GPU, runs the whole loop in under 1 minute; logprobs from `score` and `generate` match; trainable parameter count checked (Experiment 1 §6.0) | 1 week |
| **E2 Experiment 1 plugins** | `llm.py`, `judge.py`; the three Experiment 1 plugins | E1 | End to end with fakes; failures injected on purpose are dropped and counted | 1 week |
| **E3 Cloud + Experiment 1 full runs** | `VLLMEngine`; launch script for 2 × H100; run all groups | E2 | Experiment 1 M1 to M4; `mean\|log π_old − b\|` stays at a small value | 1–2 weeks (including the runs) |
| **E4 Experiment 2 simulated world** | `world/`, `constraints.py`, the three Experiment 2 plugins, the groups in the simulated world | `world/` depends only on E0; the training part depends on E2 | The acceptance criteria of Experiment 2 P1; the same seed generates an identical world; property tests for the hard constraints (never violated in any case) | 2–3 weeks |
| **E5 Experiment 2 offline path** | `LogSource`, the decision-marker importance weight in `loss.py`, SNIPS offline evaluation, 2B gate (decision span only) | E4; product-side P0 event logging | Samples stitched from real logs can be replayed; unit tests for truncated importance sampling; **validate SNIPS on simulated-world logs**: the ground truth is known, and the estimate must fall within the error bounds | 2–3 weeks |

**Parallelism**:

```
week       1    2    3    4    5    6    7    8    9
E0         ██
E1           ████
E2                ████
E3                     ████████
E4-world        ██████████                   ← can start right after E0
E4-train                    ██████████
E5                                    ███████ ← also waits for P0 event logging
P0         ████████████████████████          ← product side, Experiment 2 §5.2
```

- With 2 people: A takes the main line E0 → E3; B builds the simulated world from week 2 and picks up the training part once E2 is done; about 9 weeks. With 1 person everything is serial: about 11 weeks including E5. Both estimates use the upper bound of each phase, and E5 also depends on when P0 event logging is complete.
- The critical path is E0 → E1 → E2: these phases decide whether the shared base holds up. Only after that do the two experiments go their separate ways.

---

## 4. Testing strategy

| Layer | Contents | When it runs |
|---|---|---|
| `core` unit tests | Pure functions, milliseconds | Every commit |
| End-to-end smoke | Fake engine (fixed tokens and logprobs) + scripted user + fake judge, running the plugins of both experiments; a broken interface shows up immediately | Every commit |
| Fault injection | Simulated timeouts, errors, parse failures: the sample is dropped and counted, and none is recorded as reward 0 | Every commit |
| Replay | The same JSONL gives the same loss on two runs | Every commit |
| Engine consistency | Compare PEFT and vLLM logprobs on the same prompt | When changing the model or the engine version; during training, watch `mean\|log π_old − b\|` online |
| Experiment 2 only | Property tests for the hard constraints; SNIPS checked against the ground truth on simulated logs | E4, E5 |

---

## 5. Deliberately out of scope

| Not doing | When to reconsider |
|---|---|
| RL framework (slime, veRL) | For full-parameter training or 27B: wrap `core/loss.py` as its custom loss |
| Distributed training (FSDP) | LoRA on models above 9B |
| Asynchronous training | Experiment 1 §10; Experiment 2 P2 is offline batch training anyway, so it does not need it |
| Plugin registry, factories, config framework | There are only three plugins; import them directly |
| Online serving gateway | The live demo of Experiment 1 M6 |
| A separate decision classification head | Not needed: the decision probability is the generation probability of the leading marker |

---

## 6. Risks and open questions

| Risk | Mitigation |
|---|---|
| Reserving too much for Experiment 2 makes the shared base complex | Reserve only one thing, `Span`; add the rest phase by phase, and every addition has a user in that phase |
| The decision marker is split into several tokens, so the behavior probability and the per-token ratios do not line up | At the start of E4, check the Qwen tokenizer first; prefer single-token markers; if that is not possible, compute the ratio over the decision span as a whole |
| vLLM and PEFT logprobs do not match | The E3 consistency test plus the online metric |
| The form of Experiment 2 is not settled (cards or chat; one model, or two models: Turn-taker + Generator) | The shared base is not affected: chat form = decision span + message span; two models = the same loop trained twice, each with samples that contain only its own spans |
| API rate limits become the bottleneck | Concurrency + retries in `llm.py`; check the per-step time breakdown to confirm where the bottleneck is |
