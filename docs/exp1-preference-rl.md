# Experiment 1: Learning user preferences online from conversational feedback

> The spec for `exp1_preference/` and for the algorithm in `pinrl/core/`. Code comments cite its sections as
> `exp1 §4.2`. [Experiment 2](exp2-pinai-proactive-rl.md) reuses the core modules built here; the
> [engineering plan](engineering-plan.md) covers modules, interfaces and repository layout.

---

## 0. Summary

**What**: An agent talks with a simulated user and helps the user solve GSM8K math problems. The simulated user has a hidden style preference (for example "don't write like an AI") and asks for a rewrite when not satisfied. From "the agent's reply + the user's next message" we extract two kinds of signal, and we train while the conversation runs:

- **Evaluative signal**: was this turn good or not, ±1, used for RL;
- **Directive signal**: the concrete request in the user's correction, distilled into a hint, used for self-distillation (OPD).

**What we test**:

1. Whether the two signals combined (Combined) learn faster than RL alone or distillation alone;
2. Solving accuracy does not drop while the preference is learned;
3. Polish the core modules that Experiment 2 will reuse: sample structure, judge, advantage computation, loss function, training loop.

**How**: The RL logic is our own, written with PyTorch + PEFT and no RL framework; vLLM generates the text. The policy is Qwen3.5-4B with LoRA, trained in the cloud on two H100s (§6).

**Design choices**:

- Store the token ids and logprobs the inference engine returned; never re-tokenize, never pad logprobs.
- No "keep at least one sample per session": a 0-score sample has advantage 0 and only dilutes the gradient.
- 3 seeds per group, plus a solving-accuracy guardrail.
- The evaluator is a model from another provider than the simulated user and the RM.

---

## 1. Method overview

```
user u1 ──▶ agent y1 ──▶ user u2 ──▶ agent y2 ──▶ user u3 (DONE)
              └── sample 1: (context, y1, next state = u2)
                                     └── sample 2: (context, y2, next state = u3)
```

- **Sample**: each sample has only **one reply**; there is no GRPO-style group sampling and normalization. The next state is the message that immediately follows in the same session; in this experiment it is always a user message.
- **Reward model (RM)**: an LLM judge. It reads (agent reply, next state) and does two things:
  1. **Score**: cast m votes, each +1 / -1 / 0; the majority vote is the final score, and a tie counts as 0. A request to redo, a correction, or re-asking in other words counts as -1; thanks or moving on counts as +1; ambiguous counts as 0.
  2. **Extract a hint**: if the next state holds information that "was only known afterwards and could have made the reply better", write it as 1 to 3 concrete, actionable sentences.
- **Teacher**: the same model. Its input is the original context with the hint appended at the end, followed by **the student's original reply**. It runs one forward pass only, to read out each token's log probability; it does not generate, and no separate model is trained. By default the teacher uses the **frozen initial weights** (weight sync does not push to it); "teacher = current policy" is kept as a config option (§10).
- **Mixing**: at most one sample per turn. With a qualified hint it carries a distillation signal; with a score of ±1 it carries an RL signal; with neither it is dropped. Per-token advantage = `w_rl × reward + w_opd × (teacher logprob − student logprob)`; both weights default to 1. It is optimized with a PPO-style clipped policy gradient.

---

## 2. Experiment design

### 2.1 Task and data

**Dataset**: GSM8K (MIT license), downloaded from Hugging Face `openai/gsm8k`.

- **Training**: problems drawn from the train split (7,473 problems).
- **Evaluation**: a fixed set of 36 problems, the first 36 of the test split (1,319 problems), shared by both scenarios and all experiments, never touched during training. Training and eval problems are kept strictly apart.

**Two preference scenarios**:

| Scenario | What the user wants | Agent input |
|---|---|---|
| Student | The answer should not read like AI wrote it: no markdown, bold or numbered lists, but **the full derivation steps must be kept** | One problem |
| Grading | Feedback like a real teacher writes on homework: point out exactly which steps are right and which are wrong, warm tone, coherent paragraphs, no formatting | Problem + reference answer + one student solution |

- It is called the "grading scenario", not a teacher scenario, to avoid confusion with the distillation "teacher".
- Student solutions are generated once, offline, for the training and the eval problems, by a weak model that makes real mistakes, keeping a mix in which about 30% are wrong. They are stored as fixed files:

```bash
python3 -m exp1_preference.data students --model Qwen/Qwen2.5-1.5B-Instruct
```

### 2.2 Simulated user

- **Behavior**: holds a hidden preference; only states requests and never writes the answer itself; says `DONE` when satisfied, otherwise gives revision feedback; at most 6 turns per session.
- **Model**: DeepSeek V4.1 Flash (`deepseek-flash`, thinking off). Any OpenAI-compatible endpoint can replace it by changing one line in the config.
- **Failure handling**: when a call fails (timeout, error, unparseable output), the turn has no next state: the sample is dropped, the session ends, and a counter is logged. **It is never treated as r = 0** (§4.3).

### 2.3 Evaluation metrics

| Metric | Definition | Role |
|---|---|---|
| **Preference score** | One turn on each of the 36 eval problems, take the first reply; the evaluator scores it 0 / 0.25 / 0.5 / 0.75 / 1, averaged over 5 votes. An LLM judge score | Primary metric |
| **Sessions to target** | The minimum number of sessions until the first reply is accepted directly in 3 consecutive sessions | Primary metric |
| **Solving accuracy** | The final number in the first reply compared with the reference answer | Guardrail: do not trade correctness for style |
| **Step completeness** | The evaluator judges whether the derivation steps are complete | Guardrail: prevents "deleting steps" to look less like AI |
| **Format marker rate** | Share of bold, numbered lists and headings in the first reply (regex) | Very cheap (no API call); used as a progress curve |

- The evaluator must come from a different provider than both the simulated user and the RM, so that no model grades its own test. It is Claude Sonnet 5.5 through OpenRouter.
- 36 problems cannot reveal a small drop in accuracy, so accuracy is computed separately on 300 problems of the test split (regex only, no API cost).
- Eval problems whose calls fail are removed from the average and counted; they are not scored 0.

### 2.4 Comparison groups

| Group | Description |
|---|---|
| Base | No training |
| RL-only | ±1 only (`w_opd = 0`) |
| OPD-only | Hint distillation only (`w_rl = 0`) |
| **Combined** | Both added together; the main method |
| Rewrite-SFT | The model rewrites with the hint, and the rewrite (with the hint removed from the context) is used for SFT. Reuses the same samples and the same loss (advantage fixed at 1). It answers "why not just SFT". Not built yet (M4) |

3 seeds per group; report mean and standard deviation.

---

## 3. Algorithm

### 3.1 Notation

| Symbol | Meaning |
|---|---|
| x, y = (y_1 … y_T) | Context (chat template already applied); the agent's reply, sampled from the behavior policy π_b |
| b_t | log π_b(y_t \| x, y_<t) returned by the inference engine during generation |
| r ∈ {−1, 0, +1} | RM majority-vote score |
| h | The selected hint (may be absent) |
| π_θ, π_old | The policy being trained; the weights at the start of this update |
| π_T | Teacher, by default the frozen base (under LoRA, that is the adapter turned off) |

### 3.2 Hint selection

The RM generates m candidate hints; keep only those judged "useful" and longer than 10 characters. For each candidate h_j:

```
O_j = Σ_t | TopK(π_old(· | x, y_<t)) ∩ TopK(π_T(· | x ⊕ h_j, y_<t)) |      K = 4
h*  = argmax_j O_j
```

Pick the candidate whose teacher distribution is closest to the student distribution: the further apart they are, the higher the variance of the per-token signal and the less stable the distillation. The cost is one teacher forward pass per candidate, which is acceptable at 4B, 16 samples and 3 candidates.

### 3.3 Per-token advantage

```
d_t = clip( log π_T(y_t | x ⊕ h*, y_<t) − log π_old(y_t | x, y_<t),  −C, +C )

A_t = w_rl · r  +  w_opd · d_t · 1[h* exists]
```

- Defaults: `w_rl = w_opd = 1`, `C = 1`; both terms are detached, and no gradient flows into the teacher.
- Sample filtering: keep a sample only if r ≠ 0 or h* exists; no "keep at least one". Samples with failed calls were already dropped before this point (§4.3) and never enter as r = 0.
- The distillation term is a single-sample gradient estimate of reverse KL. Overall this roughly equals "maximize `E[w_rl · r] − w_opd · KL(π_θ(·|x) ‖ π_T(·|x ⊕ h))`". When the teacher is the frozen base, the KL term also pulls the student toward the initial model, like an implicit regularizer, so no separate KL penalty is used.

### 3.4 Loss

```
ρ_t = exp( log π_θ(y_t) − log π_old(y_t) )

w_t = min( exp( log π_old(y_t) − b_t ),  2 )                      truncated importance weight

L = − mean_i [ Σ_spans s (1/|s|) Σ_{t∈s} w_t · min( ρ_t · A_t,  clip(ρ_t, 1 − ε_lo, 1 + ε_hi) · A_t ) ]

ε_lo = 0.2,  ε_hi = 0.28
```

- Average over the tokens of each span, add the spans, then average over samples. Long replies do not dominate the gradient, and in Experiment 2 a short decision span counts as much as the card content after it. This experiment has one span per sample, so it is the plain token mean.
- **Truncated importance sampling**: `w_t` corrects for samples drawn by a slightly different policy than π_old: a sample carried over from the previous version, a replayed sample, or bf16 numerics in vLLM. On fresh samples it is about 1 (logged as `is_weight`). Tokens whose behavior logprob is not a model logprob (Experiment 2's decision marker) get `w_t = 1`.
- **By default each batch gets only one update**: ρ is always 1, clipping has no effect, and the loss reduces to "advantage-weighted log probability"; π_old is just the detached value from the same forward pass.
- **Health metric**: π_b and π_old are the same weights, differing only by numerical error between the inference engine and the training engine. Log `mean|log π_old − b|` every step; a large value means the two sides loaded different weights.

### 3.5 Training loop (pseudocode)

```python
while not done:
    # 1. Collect: run simulated sessions until batch_size valid samples are gathered
    samples = []
    while len(samples) < batch_size:
        episode = run_session(sim_user, policy_engine)       # (x, y, b, s') per turn; the session ends early if the simulator fails
        for turn in episode.turns:
            judged = judge(turn)                              # r, candidate hints (votes run concurrently)
            if judged is None:                                # any call failed: drop and count, not r = 0
                continue
            if judged.r != 0 or judged.hints:
                samples.append(judged)

    # 2. Teacher forward: for each sample with hints, once per candidate
    for s in samples:
        if s.hints:
            s.hint, s.teacher_logp = select_hint(trainer, s)  # §3.2

    # 3. Update
    loss, metrics = combined_loss(trainer, samples, cfg)      # §3.3 + §3.4
    loss.backward(); optimizer.step(); optimizer.zero_grad()

    # 4. Sync weights and log
    policy_engine.load_adapter(trainer.export_lora(version))
    log(metrics)
    if step % eval_every == 0:
        evaluate(policy_engine)                               # §2.3
```

No updates during collection, no collection during updates. This synchronous loop is enough for the experiment stage.

---

## 4. Modules and data contract

Data flow: simulated user ⇄ session driver (`exp1_preference/source.py`) ⇄ inference engine (`pinrl/engine/`) → sample → RM (`exp1_preference/reward.py`, running on `pinrl/judge.py`) → once a batch is full → trainer (`pinrl/train/` + `pinrl/core/`) → the new LoRA is pushed back to the inference engine.

### 4.1 Sample structure (the only data contract between modules)

Both experiments share `Sample` + `Span`, defined in [the engineering plan](engineering-plan.md) §2.1. How this experiment uses them:

- The whole reply is a single `Span(kind="all")`; the RM majority-vote score (−1 / 0 / +1) and the candidate hints are both set on this span.
- `feedback[0]` is the user's next message (the "next state"); `meta["votes"]` records each vote, and `None` means that vote failed to parse (an abstention).
- `behavior_logprobs` are the raw values returned by the inference engine, the same length as `response_ids`. A length mismatch raises an error; it is never padded with 0.

Samples are also written to disk as JSONL and can be replayed offline: changing the loss or hyperparameters does not require rerunning the simulation.

### 4.2 Inference engine

The `Engine` protocol (`generate`, `score`, `load_adapter`) is defined in [the engineering plan](engineering-plan.md) §2.3. How this experiment uses it:

- Training runs use `VLLMEngine`, with multi-LoRA enabled: policy requests carry the adapter name, RM requests do not (they use the base). The new adapter is hot-loaded every step (4B, rank 32: about 120–130 MB in bf16).
- `HFEngine` generates with the trainer's own weights in one process. It serves the unit tests and the offline student solutions (§2.1), not training runs.
- Teacher logprobs are computed on the trainer (adapter off). They come from the same engine as the student logprobs, so there is no numerical difference.

### 4.3 Reward model (RM)

- Two prompts, scoring and hint extraction. Both reason briefly first, then put the verdict in `\boxed{}` and the hint in `[HINT]...[/HINT]` (key points in Appendix A).
- Votes run concurrently; a single vote that fails to parse counts as an abstention (`votes` records `None`), not as a 0 vote.
- **Drop on failure**: if any call in a turn fails, simulator or judge (timeout, error, all votes abstain), the whole sample is dropped and counted, and is **never recorded as r = 0**. r = 0 is a real judgment, "the feedback is ambiguous". Letting failures in disguises infrastructure problems as data features, pollutes the distribution of r, and is hard to trace. The failure rate is logged every step.
- The default RM is the same base, self-hosted (adapter off; nearly free).
- All raw judge outputs are written to disk, for manual spot checks and for computing inter-vote agreement.

---

## 5. Code structure

The shared base `pinrl/` is described in [the engineering plan](engineering-plan.md) §2.3 and §2.4. This experiment's own part:

```
exp1_preference/
├── data.py                       # GSM8K download, 36-problem eval set, student solution generation for the grading scenario
├── source.py                     # simulated users (student and grading scenarios) + SimUserSource: runs multi-turn sessions, one sample per turn
├── reward.py                     # RM: scoring + hint extraction
├── metrics.py                    # preference score, sessions to target, accuracy, format marker rate
├── run.py                        # entry point: plugs the three plugins into the shared loop; --replay retrains on saved samples
├── prompts.py                    # RM scoring, hint extraction, the two simulated users, evaluator
├── configs/cloud.yaml            # Modal, 2 × H100; comparison groups switched with --group
└── data/                         # student solutions for the grading scenario (generated offline, fixed)
```

Runs are launched with `scripts/modal_train.py` (§6.2).

**`core/` is the part Experiment 2 reuses directly**: its inputs and outputs are only tensors and dataclasses, and it does not import vLLM or any RL framework. A later move to a distributed framework would wrap `core/loss.py` as a custom loss. Every function has a unit test, in particular: when the teacher prefers a token more, that token's advantage must be positive; at ρ = 1 the gradient of the loss must equal `−A · ∇log π`.

---

## 6. Infrastructure

### 6.0 Model choice

- **Policy: Qwen3.5-4B, thinking off**. The newest small Qwen, Apache-2.0; vLLM supports LoRA for it from v0.34.0. Fallback: Qwen3-4B-Instruct-2507 (pure Transformer), if the hybrid architecture causes problems or there is not enough headroom.
- **Why not Qwen4-35B-A3B**: it is MoE, and even LoRA training must keep all experts in GPU memory (at least 70 GB in bf16); RL on MoE has to deal with routing drift; its toolchain is unconfirmed.
- **Thinking off**: the preference concerns only the final visible text, and thinking off is several times cheaper.
- **Measure headroom before the runs**: a new model may already avoid markdown out of the box. Before M3, run Base once on each of the two candidates and pick the one with more preference-score headroom and adequate accuracy.

**LoRA on the Qwen3.5 hybrid architecture: three things to verify**:

- **Attach to the linear-attention layers**: 24 of the 32 layers are Gated DeltaNet, whose projection layers are named differently from standard attention. If `target_modules` lists only `q/k/v/o/gate/up/down`, those 24 layers get LoRA on the MLP only, **and no error is raised**. The config therefore also lists `in_proj_qkv`, `in_proj_z` and `out_proj` (`in_proj_a/b` have only one output dimension per head and are left out). The expected count at rank 32 is 60.95 million trainable parameters.
- **vLLM matches training**: compare PEFT and vLLM logprobs on the same prompt, i.e. `mean|log π_old − b|` from §3.4.
- **Leave the vision tower alone**: the weights include a vision part (`Qwen3_5ForConditionalGeneration`); LoRA is not attached to vision layers.

### 6.1 Smoke run first

Before a full run, do a 2-step run with a small batch and a small eval set on the same container. It shows that the pipeline works, not results:

```bash
modal run scripts/modal_train.py --args "--set steps=2 --set batch_size=4 --set exp.eval_n=4 --set exp.accuracy_n=8"
```

Check that the logged trainable parameter count is right (§6.0), that `logp_gap` stays near 0 after step 1 (§3.4), and that samples, metrics and adapters are written.

### 6.2 Full runs (Modal, one container with 2 × H100)

- **Platform**: Modal. One container requests `gpu="H100:2"`; vLLM and the trainer talk over localhost in the same container; the model cache and run directories live on a Modal Volume, and keys in a Modal Secret. Billed per second; several seeds / comparison groups can run in parallel in several containers.
- **GPU 0**: vLLM, serving both the policy (base + latest adapter) and the RM (base). `--enable-lora --max-lora-rank 32` (the default limit is 16), and `VLLM_ALLOW_RUNTIME_LORA_UPDATING=1` for hot loading.
- **GPU 1**: trainer (transformers + PEFT + our own loss); teacher logprobs are computed here too.
- **One run**: LoRA rank 32, batch 16 (one update per 16 samples), 40 steps, eval every 5 steps.
- **Rough budget**: the bottleneck is API latency, about 1 minute per step. 4 training groups × 3 seeds = 12 runs, about 10 hours of 2-GPU time in total; at on-demand prices of $2.69–4.39 per GPU-hour, GPU cost stays under a hundred dollars. API calls are only for the simulated user and the evaluator, on the order of one to two hundred dollars. These are estimates from December 2026 prices.

---

## 7. Milestones and acceptance criteria

| Milestone | Content | Acceptance criteria |
|---|---|---|
| M0 | `core/` written | All unit tests pass: advantage sign, gradient at ρ = 1, clipping, majority-vote ties, hint selection |
| M1 | End to end | A smoke run (§6.1) completes "collect → judge → update → sync"; sample JSONL can be replayed; with simulator and judge failures injected on purpose, samples are dropped and counted, and none is recorded as r = 0; trainable parameter count checked (§6.0) |
| M2 | Learns | In the student scenario the format marker rate drops clearly within 20 steps, and accuracy does not drop |
| M3 | Main experiment | Measure headroom and pick the model; Base / RL-only / OPD-only / Combined with 3 seeds each; preference-score curves and sessions to target for both scenarios |
| M4 | SFT comparison and conclusions | Rewrite-SFT with 3 seeds; a one-page conclusion: is Combined the fastest, does accuracy hold, where does it beat SFT |
| M5 (later) | Conflicting preferences across multiple users | See §10; the conclusion feeds into Experiment 2 |
| M6 (later) | Live demo | Terminal UI + Pi agent connected to the loop through our own OpenAI-compatible RL gateway; feedback from one real conversation can enter a training step |

---

## 8. Risks

| Risk | Symptom | Mitigation |
|---|---|---|
| reward hacking | Deleting derivation steps also makes it "not like AI" | Two guardrails, step completeness and accuracy; the simulated user prompt states that steps must be complete |
| Judge bias, eval leakage | The RM brings its own style preference; evaluator and simulated user are the same model, so scores are inflated | The RM looks only at the user's reaction; the evaluator comes from another provider; spot-check raw judge outputs |
| Unstable conclusions | A single curve fluctuates a lot; the 36-problem eval set is small | Report variance over 3 seeds; accuracy on 300 problems |
| No headroom | Base is already high, or prompting alone solves it | Measure headroom before the runs (§6.0); if not enough, switch to a harder preference (§10) |
| LoRA not fully attached | Linear-attention layers left out, or the adapter vLLM loads differs from training; no error, but learning is poor | Print the trainable parameter count; watch `mean\|log π_old − b\|` |
| Failed calls scored as 0 | API jitter disguised as "ambiguous feedback"; statistics distorted | Drop on failure and count (§4.3); covered by M1 acceptance |

---

## 9. Related work

Check the original before citing specific numbers; "abstract only" marks papers that were not read in full.

| Paper | Key points | Relation to this experiment |
|---|---|---|
| Kleine Buening et al., Aligning Language Models from User Interactions (2603.12273) | Reverse-KL self-distillation with the same model as teacher, conditioned on the user's next message; on about 14,000 WildChat conversations, Qwen3-4B's AlpacaEval goes from 37.9 to 46.1, **while SFT on the same data drops to 18.9** | Almost the same idea as OPD, with real user data; answers "why not just SFT", and shows the user's own words can be used directly as the hint (§10) |
| SDFT (2601.19897), SDPO (2601.20802), abstract only | The same model as teacher, with demonstrations or feedback put in its context | Also in-context self-distillation; reported to forget less than SFT |
| Liu, Zhang, Choi, EMNLP 2025 | Analyzes implicit user feedback in WildChat and LMSYS | Training on positive/negative polarity alone degrades; supports "use not just ±1 but also the content of the feedback" |

---

## 10. Later / optional

Once the main line (M0–M4) gives clear conclusions, pick from these as needed:

- **More comparisons**: Memory (no weight changes; past feedback is summarized into the system prompt, e.g. Mem0 / Cognee); GRPO-n4 (sample 4 replies for the same context and normalize within the group; only possible in simulation; estimates how much "one reply per turn" loses).
- **Ablations**: teacher weights (frozen base / current policy), hint selection (longest / overlap), clip C, number of RM votes m, w_rl : w_opd, hint source (distilled by the RM / the user's own words), RM switched to an API model (`claude-haiku-5-5`), simulated user switched to `claude-opus-5-5` for spot checks.
- **Scenario extensions (M5)**: multiple users with conflicting preferences (A likes bullet points, B hates formatting; the system prompt carries a one-line profile), to see whether a shared model can learn to "act according to the profile" instead of baking one preference into its weights. This matters more for a multi-user Pin AI. Also noisy feedback (ambiguous, no reply).
- **Cross-check**: run Combined again on Tinker to check our own implementation.
- **Scaling**: 9B LoRA fits on one GPU; 27B LoRA needs 4–8 H100s (the same code plus FSDP2) or Tinker's Qwen3.8-27B; for full-parameter training, move to slime and plug `core/loss.py` into its custom loss (4B full-parameter needs 3–4 GPUs; 27B full-parameter needs 8 GPUs or more).
- **Asynchronous training**: when training while serving, samples carry a weight version number and stale ones are dropped; truncated importance sampling is already in the loss (§3.4).

---

## Appendix A: prompt key points

The full text is in `exp1_preference/prompts.py`.

- **RM scoring**: input the agent reply and the next state (with roles labeled); first classify the next state (positive / correction / ambiguous), then give `\boxed{1|-1|0}`. "Asking for changes" is itself negative feedback and must not be treated as a neutral new instruction.
- **RM hint extraction**: first judge whether the next state holds information that could have made the reply better (`\boxed{1}` / `\boxed{-1}`); only if it is 1, write 1 to 3 sentences of advice in `[HINT]...[/HINT]`. Give only the direction, not a model answer: when the hint contains a full answer, the teacher and student distributions are too far apart and distillation is unstable.
- **Simulated user · student**: a lazy student who talks casually; asks for a rewrite when the answer looks like AI (bold, numbering, "Final answer:"), but all steps must be kept; when satisfied, replies only `DONE`.
- **Simulated user · grading**: a busy but conscientious teacher whose comments will be copied straight onto the homework; asks for a rewrite when the feedback is formatted, vague, or does not point out exactly which step is right or wrong; when satisfied, replies only `DONE`.
- **Evaluator**: input the problem, the first reply, and a plain-text description of the preference; reason first, then give `\boxed{0|0.25|0.5|0.75|1}`.
