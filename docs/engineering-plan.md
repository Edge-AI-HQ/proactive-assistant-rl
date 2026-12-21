# Engineering plan

> Scope: engineering only (modules, interfaces, repository layout, build phases, testing) for
> [Experiment 1](exp1-preference-rl.md). For the method and the experiment design, that doc is authoritative.

---

## 0. Summary

The training loop is generic; the experiment plugs into it:

```
collect samples ──▶ score (reward + hint) ──▶ teacher forward ──▶ per-token advantage ──▶ loss, update ──▶ push new LoRA back to the inference engine
```

Only three things belong to the experiment: **where samples come from, how they are scored, and which metrics to watch**. They are three plugins in `exp1_preference/`. Everything else lives in the base package `pinrl/`.

| Part | What it does | Where it lives |
|---|---|---|
| Sample structure | One reward and one hint for the whole reply | `pinrl/core`: `Sample` + `Span` |
| Advantage, loss, hint selection | Pure functions on tensors | `pinrl/core` |
| Inference engine | Generates and returns token ids and logprobs | `pinrl/engine` |
| LLM calls, multi-vote judging | Runtime only, no prompts | `pinrl/llm.py`, `pinrl/judge.py` |
| Trainer and loop | Synchronous online training, or replay of recorded samples; calls the eval every `eval_every` steps | `pinrl/train` |
| Sample source | Multi-turn sessions with a simulated user | `exp1_preference` (plugin `Source`) |
| Reward rules | RM ±1 and hint | `exp1_preference` (plugin `Reward`) |
| Metrics | Preference score, accuracy… | `exp1_preference` (plugin `Metrics`) |

---

## 1. Design principles

1. **One loop, three plugins**: `Source`, `Reward`, `Metrics`. The training loop does not know which experiment it is running.
2. **Data contract first**: `Sample` is the only data structure passed between modules. Everything is written to disk as JSONL and can be replayed offline.
3. **`core/` holds only pure functions**: they depend only on PyTorch and the standard library, and every function has a unit test.
4. **Abstract only for needs that are already certain**:
   - Features are added in the phase that uses them;
   - No RL framework, no plugin registry, no config framework such as Hydra.

---

## 2. Architecture

```
┌────────────────────────────────────────── exp1_preference/ ──────────────────────────────────────────┐
│  Source: simulated user                                      Reward: RM                     Metrics  │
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
    reward: float | None = None     # None = no RL signal for this span
    hints: list[str] = field(default_factory=list)   # qualifying candidate hints
    hint: str | None = None         # the selected one (filled in at training time)

@dataclass
class Sample:
    sample_id: str
    episode_id: str                 # session id
    policy_version: int
    prompt_ids: list[int]           # tokens the inference engine actually saw; never re-tokenized
    response_ids: list[int]         # tokens the inference engine actually generated
    behavior_logprobs: list[float]  # same length as response_ids; a length mismatch raises an error, never pad with 0
    messages: list[dict]            # raw messages, used to build prompts for the judge and the teacher
    spans: list[Span]
    feedback: list[dict]            # raw feedback: [the user's next message]
    meta: dict = field(default_factory=dict)        # for auditing: vote counts, turn, problem index, etc.
```

**Spans**: the whole reply is one `Span`. The user's next message is `feedback[0]`; the RM's score and hints are set on this span. The core functions accept several spans per sample, each with its own reward and hint.

**Contract rules**:

- **`behavior_logprobs` must be the probability with which this sample was actually sampled**; otherwise the importance weights are wrong.
- Tokens that are not in any span get advantage 0.
- A sample is kept only if at least one span has a nonzero reward or a hint.
- Any failed call (simulator, judge, API) drops the sample and increments a counter by reason; it is **never recorded as reward 0** (Experiment 1 §4.3).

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

| Plugin | Experiment 1 | Later |
|---|---|---|
| `Source` | `SimUserSource`: runs multi-turn sessions, one sample per turn | `GatewaySource`: the live demo of Experiment 1 M6, collecting real conversations through an OpenAI-compatible gateway |
| `Reward` | RM scoring + hint extraction | — |
| `Metrics` | Preference score, number of sessions that meet the target, accuracy, format-marker rate | — |

The `JsonlSource` used for replay is shared and lives in `pinrl/store.py`.

### 2.3 Shared modules

| Module | Contents |
|---|---|
| `core/types.py` | `Sample`, `Span` |
| `core/advantage.py` | Majority vote; per-span mixed advantage: `A_t = w_rl · r_{s(t)} + w_opd · d_t · 1[span s(t) has a hint]` |
| `core/loss.py` | Clipped policy-gradient loss, averaged per span, with truncated importance sampling `w_t = min(exp(log π_old − b_t), c_max)` (Experiment 1 §3.4) |
| `core/hint_select.py` | Selects a hint by top-k overlap, computed only on the tokens of that span |
| `engine/` | `Engine` protocol (see below); `VLLMEngine` (every training run: calls the vLLM server on GPU 0 over HTTP and hot-loads the LoRA under a new name each step), `HFEngine` (unit tests and offline data generation: one process, shares the trainer's weights) |
| `llm.py` | A single `complete(messages) -> str`: one implementation for OpenAI-compatible APIs (DeepSeek, OpenRouter, self-hosted vLLM), one for the Anthropic SDK, and one for self-hosted models through `Engine` (adapter disabled); concurrency, retries, timeouts. Used by the simulated user, the judge and the evaluator |
| `judge.py` | Concurrent multi-vote, parsing of `\boxed{}` and `[HINT]...[/HINT]`, single-vote abstention, raw outputs written to disk. **Contains no prompts** |
| `train/trainer.py` | Loads the base model and LoRA, checks the trainable parameter count, computes logprobs, runs the teacher forward (adapter disabled, each span with its own hint), updates, exports the LoRA |
| `train/loop.py` | `setup`: seed, run directory, policy + LoRA, trainer, engine (hf / vllm); `run_online`: collect → score → update → sync. Replay = `run_online` + `JsonlSource` + identity scoring (`--replay`) |
| `store.py` | JSONL append, read, replay; one directory per run |
| `obs.py` | Run directory, metrics log (JSONL), drop counters (see §2.6) |
| `config.py` | Reads yaml into `Config`; supports `key=value` / `exp.key=value` overrides |

**The inference engine provides only two primitives**:

```python
class Engine(Protocol):
    def generate(self, messages: list[dict], adapter: str | None) -> Generation: ...
        # returns prompt_ids, response_ids, logprobs, text
    def load_adapter(self, path: str, name: str) -> None: ...
```

**Teacher forward passes are grouped by hint**: spans in the same sample that use the same hint are merged into one forward pass, so there is one per distinct candidate hint.

### 2.4 Repository layout

```
proactive-assistant-rl/
├── .env.example                  # the API keys and Modal tokens a run needs
├── pyproject.toml                # vllm is only an optional dependency (server) for the server on the GPU machine; the trainer uses HTTP
├── pinrl/
│   ├── core/                     # types, advantage, loss, hint_select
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
├── scripts/serve_vllm.sh         # vLLM server on GPU 0 in the cloud
├── scripts/modal_train.py        # a run on Modal: one container with 2 × H100, vLLM on GPU 0, trainer on GPU 1
├── tests/
└── docs/
```

- **Dependency direction**: `exp*` depends on `pinrl`; `pinrl` never imports any experiment directory; `core/` depends only on PyTorch and the standard library.
- What is specific to one experiment (simulated users, eval metrics, prompts) lives in that experiment's directory, not in `pinrl/`.

### 2.5 Configuration and running

- One yaml per run: a **shared section** (model, LoRA, engine, judge, `w_rl`, `w_opd`, C, ε, batch, steps, eval interval, seed) plus an **`exp:` section** (the experiment's own parameters). It is read into dataclasses; no config framework.
- Runs are launched on Modal: `modal run scripts/modal_train.py --args "--group combined --seed 0"`, which calls `exp1_preference.run` with `exp1_preference/configs/cloud.yaml` in the container. Groups: `--group base|rl_only|opd_only|combined`.
- One directory per run: a copy of the config, `samples.jsonl`, `judge_raw.jsonl`, `metrics.jsonl`, `adapters/`, `eval/`.

### 2.6 Observability

Logged at every step:

- Number of samples kept, and number dropped by reason (simulator failure, judge failure, no reward and no hint);
- Judge failure rate, multi-vote agreement rate;
- Reward distribution and hint hit rate;
- `mean|log π_old − b|` (whether the engine and trainer weights match);
- Loss, gradient norm, approximate KL to the base model;
- Per-step time breakdown: collection, judging, teacher forward, update.

---

## 3. Execution plan

| Phase | Contents | Depends on | Acceptance criteria | Rough estimate (1 person) |
|---|---|---|---|---|
| **E0 Skeleton + core** | Repository, `pyproject`, ruff + pytest; all of `core/`; `store.py` | — | All unit tests pass: with a single span the result matches the Experiment 1 formula; two spans do not affect each other; tokens the teacher prefers more get a positive advantage; at ρ = 1 the gradient = `−A · ∇log π`; clipping; ties; hint selection; JSONL round-trips losslessly | 3–4 days |
| **E1 Engine + trainer** | `HFEngine`; `Trainer`; `loop`; fake engine and fake judge | E0 | Smoke test: fake engine + scripted user + fake judge, no API and no GPU, runs the whole loop in under 1 minute; logprobs from `generate` and the trainer's forward pass match; trainable parameter count checked (Experiment 1 §6.0) | 1 week |
| **E2 Experiment 1 plugins** | `llm.py`, `judge.py`; the three Experiment 1 plugins | E1 | End to end with fakes; failures injected on purpose are dropped and counted | 1 week |
| **E3 Cloud + Experiment 1 full runs** | `VLLMEngine`; launch script for 2 × H100; run all groups | E2 | Experiment 1 M1 to M4; `mean\|log π_old − b\|` stays at a small value | 1–2 weeks (including the runs) |

The phases run one after another, E0 → E1 → E2 → E3.

---

## 4. Testing strategy

| Layer | Contents | When it runs |
|---|---|---|
| `core` unit tests | Pure functions, milliseconds | Every commit |
| End-to-end smoke | Fake engine (fixed tokens and logprobs) + scripted user + fake judge, running the experiment's plugins; a broken interface shows up immediately | Every commit |
| Fault injection | Simulated timeouts, errors, parse failures: the sample is dropped and counted, and none is recorded as reward 0 | Every commit |
| Replay | The same JSONL gives the same loss on two runs | Every commit |
| Engine consistency | Compare PEFT and vLLM logprobs on the same prompt | When changing the model or the engine version; during training, watch `mean\|log π_old − b\|` online |

---

## 5. Deliberately out of scope

| Not doing | When to reconsider |
|---|---|
| RL framework (slime, veRL) | For full-parameter training or 27B: wrap `core/loss.py` as its custom loss |
| Distributed training (FSDP) | LoRA on models above 9B |
| Asynchronous training | Experiment 1 §10 |
| Plugin registry, factories, config framework | There are only three plugins; import them directly |
| Online serving gateway | The live demo of Experiment 1 M6 |

---

## 6. Risks and open questions

| Risk | Mitigation |
|---|---|
| vLLM and PEFT logprobs do not match | The E3 consistency test plus the online metric |
| API rate limits become the bottleneck | Concurrency + retries in `llm.py`; check the per-step time breakdown to confirm where the bottleneck is |
