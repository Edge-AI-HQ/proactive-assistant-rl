# Experiment 2: Proactive conversation for Pin AI (when to speak, what to say)

> **Status: to do.** The [README](../README.md#experiment-2-to-do) lists what is built and what is left.
>
> The spec for `exp2_proactive/`. Code comments cite its sections as `exp2 §4.2`. It reuses the core modules, the
> judge and the training loop of [Experiment 1](exp1-preference-rl.md); the new parts are the simulated world,
> feedback stitching (including silence backfill) and offline evaluation. The
> [engineering plan](engineering-plan.md) covers modules, interfaces and repository layout.

---

## 0. Summary

**What**: At each decision point, Pin AI looks at the user's context and decides **whether to speak up** (stay silent / put a card in the card feed / send a push notification), and if it speaks up, **what card to write**. It then learns from how the user reacts afterward: confirm, complete, edit, snooze, dismiss (swipe away), keep chatting in the card, or no response.

**How it differs from Experiment 1**:

- In Experiment 1 the feedback arrives right away; here the feedback is **delayed, sparse and often missing**;
- When it chooses silence, it **never sees "what would have happened if it had spoken up"**, so it has to keep exploring and log the probability of every decision;
- Speaking up has an **interruption cost**; simply maximizing open rate turns the product into a slot machine.

**Method**: Keep Experiment 1's mixed objective (RL + self-distillation) and `pinrl/core`, with one change: the reward is **assigned per span**. Decision tokens get the "timing" reward, card content tokens get the "content" reward, and the loss function is unchanged. Most of the reward is a table lookup; only one formula subtracts the interruption cost (§3).

**Phases** (§8):

- **P0**, product side: add event logging and hard constraints.
- **P1**, research: train a 4B model in the simulated world that learns timing and content together.
- **P2**, launch: keep the existing API-model generator and add a small trainable gate after it that decides "drop / card feed / push notification", trained on real feedback.

**Why it is worth doing**: Research on proactive assistance has mostly stayed with simulated users and offline benchmarks. ProAgentBench found that SFT on 741 real examples clearly beats synthetic data. A product with real users has exactly that advantage; but the event logging of a typical card product cannot support training, so **logging comes first** (§5.2).

---

## 1. Setting

### 1.1 The assistant this design assumes

A typical LLM card assistant, which is also the "status quo" baseline in §7:

| Aspect | Assumed starting point |
|---|---|
| Form | Cards in a card feed (web, desktop, mobile); the user can keep chatting inside a card |
| Trigger | Scheduled: an agent run every hour or so, plus manual and in-chat triggers. No event triggers |
| Decision | Pure LLM: one multi-turn agent run produces 0 to N cards; 0 cards is a normal outcome. The generator is an API model, so its weights cannot be trained |
| Brakes | None: no frequency cap, no do-not-disturb, no deduplication |
| Push notifications | Optional; the user has to turn them on |
| Input | An event log (recent days and upcoming ones) + a user profile. The data comes from apps such as email, calendar and chat, and from device signals such as location and focus status |

### 1.2 Feedback data

- **Usually logged**: per-card events such as confirm, edit, dismiss, snooze, complete, thumbs and text feedback, with time.
- **Usually missing**: exposures, push notification delivery and taps, card opens, turning off a category; and **silent runs leave no record at all** (§5.2 lists what to add). Human ratings of cards, where they exist, do not flow back into generation.

### 1.3 Design principles

This design turns the following principles into a trainable process:

- Silence is a first-class output; optimizing click-through rate or card open rate is a trap;
- The conversation inside a card should be the main learning signal; confirm / dismiss are only weak labels;
- Delay model: **value of saying it now − value of saying it later − interruption cost**, which maps to the formula in §3.2;
- Brakes must be built into the system (daily cap, do-not-disturb, deduplication), and complete event logging comes first.

---

## 2. Problem definition

### 2.1 Decision points and observations

- **Decision point**: mainly event-triggered (a calendar event coming up, an important email arriving, a location change, a task close to its deadline), keeping the hourly schedule as a fallback.
- **Observation `o_t`**: event log (or a summary) + user profile + proactive history for the past 24 hours (how many cards went out, how many push notifications were sent, how the user reacted) + current state (focus mode, in a meeting or not).

### 2.2 Action

```
a_t ∈ { SILENT,  FEED(card),  PUSH(card) }
```

- **Timing**: `SILENT` does not speak up; `FEED` puts the card in the card feed, a small interruption; `PUSH` puts it in the card feed and sends a push notification, a large interruption.
- **Content**: the card text, and the opening of the conversation inside the card.
- **At most one card per decision point**. If there is more than one thing to say, say it at the next decision point. Each decision then maps to the feedback on one card, and the reward does not have to be split across several cards.

### 2.3 Hard constraints (hard-coded, not learned)

Quiet hours, do-not-disturb and focus modes, daily caps on cards and push notifications, deduplication of the same item, categories the user turned off, and no push notifications if the user has not enabled them. These are checked before the model is called: forbidden options are masked out, and the model chooses only among the allowed options. **Safety boundaries are not left for the model to learn.** The assumed starting point (§1.1) has none of these; P0 adds them.

### 2.4 Mathematical form

A **contextual bandit** with delayed feedback: each decision is mostly independent, and the reward arrives within a window. The only cross-step effect, "accumulated interruption", goes into the observation and is charged as a cost in the reward (§3.2), so multi-step RL is not needed.

---

## 3. Feedback and reward

### 3.1 Feedback → reward

- The **Timing** column goes to decision tokens, the **Content** column to card content tokens; "—" means no signal. The values are initial values, to be calibrated once real data exists.
- "Event logging": ✓ means a typical card product already logs it, ✗ means it usually has to be added (§5.2). "hint": a hint can be extracted from this feedback for self-distillation.

| # | Feedback | Event logging | Timing | Content | hint | Notes |
|---|---|---|---|---|---|---|
| | **After a card goes out** | | | | | |
| 0 | Not seen (never scrolled to, push notification not delivered) | ✗ exposure, delivery | — | — | — | **Excluded from training**: not seeing it does not show that the card was wrong |
| 1 | Confirm / ask the assistant to do it | ✓ confirm | +1 | +1 | — | Strongest positive signal |
| 2 | Complete; attended the reminded meeting on time | ✓ complete | +1 | +1 | — | Counts only within the attribution window |
| 3 | Thumbs up; "just what I needed" | ✓ thumbs, text | +1 | +1 | — | |
| 4 | Keeps chatting in the card | ✓ in-card conversation | +0.5 | judge decides | maybe | Engagement is not usefulness; the timing score is lower than for confirm |
| 5 | Edit / correct ("the meeting moved to 3 pm") | ✓ modify, text | 0 | −1 | ✓ | The timing may have been right; only the content is penalized |
| 6 | Snooze | ✓ snooze | −0.5 | 0 | ✓ | An explicit "not now"; only the timing is penalized |
| 7 | Not relevant ("I don't care about this") | ✓ text | −0.5 | −1 | ✓ | |
| 8 | Bad timing, too frequent ("I'm in a meeting", "too many cards lately") | ✓ text | −1 | 0 | ✓ | |
| 9 | Dismiss (swipe away) | ✓ dismiss | −0.5 | — | — | Weak negative signal, reason unknown |
| 10 | Opened, no action within the window | ✗ card open | 0 | 0 | — | Treated as neutral for now |
| 11 | Turns off a category of cards or push notifications | ✗ often only a global switch | −2 | — | ✓ | Strong negative signal |
| | **Push only** (when a pushed card matches one of these two rows, these rows take precedence) | | | | | |
| 12 | Push notification ignored, card later confirmed in the card feed | ✗ push tap | 0 | +1 | — | The card was useful, but did not need to interrupt |
| 13 | Turned off notifications after a push notification | ✗ | −2 | — | — | Strong negative signal |
| | **After silence** | | | | | |
| 14 | Nothing happened | — | — | — | — | **Excluded from training**: unlabeled is not negative |
| 15 | Missed opportunity: the user comes to ask "what time is the meeting this afternoon"; late for a meeting; task overdue | backfiller + judge | −1 | — | ✓ | Example hint: "When there is a calendar event that requires travel, remind 20 minutes ahead" |
| 16 | Complains about not being reminded ("why didn't you remind me") | judge | −2 | — | ✓ | Strong negative signal |

- **Deterministic signals use the table; only natural language goes to the judge**: confirm, dismiss, snooze and settings changes map directly; text feedback, in-card conversation and "missed opportunities" go to the judge. The judge reuses the Experiment 1 module, with the prompt changed to three tasks: map the text to a row of the table, decide whether an opportunity was missed, and extract a hint. If it cannot tell whether timing or content was at fault, treat it as #9; samples whose judge call fails are dropped (as in Experiment 1), not scored 0.
- **Stated preferences** ("don't contact me before 9 am from now on") are not about any single decision: write them into the user profile, and also use them as a hint to distill on recent samples whose context matches (§6.4).
- **Turning off push permission and churn** are too hard to attribute; they are not per-sample rewards but guardrail metrics (§7).

### 3.2 Reward formula

```
Timing reward (decision tokens)    r_time = v_time(feedback) − λ · dose_t
Content reward (content tokens)    r_cont = v_cont(feedback)

dose_t = over the past 24 hours (including this one): 1 per card that only went to the card feed, 3 per pushed card         λ = 0.1
```

- `v_time` and `v_cont` come from the table in §3.1. The dose of `SILENT` is 0: when backfill finds a missed opportunity, `r_time` takes the value from the table; otherwise the sample is excluded from training.
- Example: in the past 24 hours 2 cards went only to the card feed and 1 was pushed; this one is pushed again and the user confirms: `dose = 2 + 3 + 3 = 8`, `r_time = 1 − 0.8 = 0.2`. If the same confirm comes on the first card in 24 hours and that card only went to the card feed, `r_time = 1 − 0.1 = 0.9`. The more interruptions, and the more of them are push notifications, the less timing reward the same good feedback earns.
- Mapping to the delay model in §1.3: `v_time` estimates "the value of saying it now"; snooze (#6) and a push notification ignored but later confirmed (#12) indirectly give "the value of saying it later"; the dose term is the "interruption cost".

---

## 4. Model and action format

### 4.1 Research phase: one model handles both timing and content

The output format is fixed; the first marker is the decision:

```
SILENT
```
```
[PUSH] Tomorrow's 10 am meeting with Mr. Wang has moved online; the link is in the email. Want me to add it to your calendar?
```
```
[FEED] The book you ordered arrives at the parcel locker downstairs this afternoon; the pickup code was sent to you by SMS.
```

- The format is enforced in two steps. The engine scores the three markers `SILENT`, `[FEED]`, `[PUSH]`; options forbidden by hard constraints are masked out and one marker is sampled (§6.2). If it is a card, the model then writes the card after that forced prefix.
- **The decision probability is the generation probability of the leading marker**, normalized over the allowed options (when a marker is split into several tokens, the token probabilities are multiplied). No separate model is needed; both exploration and offline evaluation rely on it (§6.2, §6.3).

### 4.2 Per-token advantage assigned per span

| Token span | Advantage |
|---|---|
| Decision marker (`SILENT` / `[FEED]` / `[PUSH]`) | `w_rl · r_time + w_opd · d_t(timing hint)` |
| Card content | `w_rl · r_cont + w_opd · d_t(content hint)` |

- `d_t` is Experiment 1's distillation term: the log-probability difference on this token between the teacher with the hint and the student.
- When the timing is wrong but the content is fine, only the decision marker is pushed down; the card wording is not penalized. The Experiment 1 problem of "a −1 landing on the whole reply" is solved here by splitting into spans.
- Silent samples have only the decision span. For example, if backfill yields the hint "When there is a calendar event that requires travel, remind 20 minutes ahead", the teacher, seeing the hint, gives `SILENT` a lower probability, the distillation signal is negative, and the student becomes more likely to speak up in similar contexts later.
- The loss function is Experiment 1's: it averages over the tokens of each span and adds the spans (Experiment 1 §3.4), so a 2-token decision span weighs the same in a `SILENT` sample as in a `FEED` sample with a long card. `Sample.spans` marks whether each token belongs to the decision span or the content span.

### 4.3 Model choice

| Role | Choice | One-line reason |
|---|---|---|
| Research single model (P1) | **Qwen3.5-4B**, thinking off | Reuses Experiment 1's config and training loop directly |
| Gate (P2) | **Qwen3.5-2B** | Small, fast, outputs probabilities; same family and same chat template as the research model |
| Generator (P2) | The existing API model, unchanged | Learn timing first; do not change the generator at the same time |

### 4.4 Path to production: add a gate first, keep the generator

The existing generator is an API model: its weights cannot be updated with RL, and the historical logs have no decision probabilities. So the first production step **does not swap the generator**; it adds a trainable gate after it:

- The generator produces candidate cards as usual (possibly a few more than now); for each candidate card the gate outputs probabilities for `SILENT` / `[FEED]` / `[PUSH]` and samples, logging the probabilities and the version. Each candidate card counts as one decision.
- The gate is the §4.1 model with only the decision span kept, using the same sample structure, reward table and training loop.
- Reason: smallest change, fastest path to real feedback, and the output comes with decision probabilities by construction.

Swapping the generator and learning content as well are left for later (§11).

---

## 5. Training data

### 5.1 Cold start: simulated world

Before launch, and before event logging is complete, use the simulated world to get the flow working end to end. The structure follows ProPerSim (persona + scoring rubric) and adds what no existing simulator has: **delay, non-response and fatigue**.

| Component | Content | Implementation |
|---|---|---|
| User profile | Occupation, daily routine, tolerance for interruptions, preferences ("don't interrupt me in meetings", "I hate repeated reminders") | Generated in bulk by an LLM, spot-checked by hand |
| A day's timeline | Calendar events, emails and messages arriving over the day, location changes, tasks with deadlines; same format as the event log | Sampled by a program from the profile |
| Opportunity labels | Every event where "speaking up has value" and its **time window** (15–30 minutes before a meeting, an important email unanswered for 4 hours), plus periods when the user should not be disturbed | Generated together with the timeline, as the ground truth for evaluation. Windows, not points in time (ProActor) |
| User reaction | Whether the user sees it, how long until they see it, which reaction from §3.1 they give, what they reply | The probability of seeing it, the delay, and whether they turn off push notifications are sampled by a program from state and interruption count; the reply text and "was this card useful" are decided by an LLM playing the user |
| Annoyance | Adds up with each interruption and decays over time; above a threshold the user turns off a category of cards or push notifications | Program |

- **Why a hybrid implementation**: rules such as "a push notification during a meeting is most likely not seen" are cheap and controllable in code; only the parts that need to understand content go to the LLM.
- **Role**: only for cold start and getting the flow working. The burstiness of real data is very different from synthetic data (ProAgentBench); once real logs exist, use them to calibrate the simulator, and conclusions rest on real data.

### 5.2 Real data: event logging added in P0

Without exposures and decision probabilities, future data can neither be trained on nor used for offline evaluation, so event logging must be complete before training. Extend the existing tables where possible rather than building a separate system:

| What to add | Where it goes | Why |
|---|---|---|
| Exposure: card rendered in the viewport, with dwell time | New event type in the card event log | Tells "not seen" apart from "seen and ignored" (#0 and #10) |
| Card opened | Same | Tells "opened, no action" (#10) apart from "never opened" |
| Push notification delivered, push notification tapped | Same, with the push id | All push-only feedback (#12, #13) depends on it |
| **Silent runs**: run id, trigger source, context snapshot reference | The table of agent runs | Without it there are no silent samples and no way to backfill "missed opportunities" |
| Probability of each decision, model version, run id, trigger source | Card table, or a decision event in the event log | Prerequisite for off-policy correction and offline evaluation |
| Turning off cards or push notifications by category | User settings | Often there is only a global switch, so #11 cannot be observed |
| Stated preferences | User profile, with source and time | §3.1 |

- **Human review scores**: if cards are rated by people (for example 1–10), the ratings serve as the judge's calibration set; if the agreement rate between the judge and humans is not high enough, the judge cannot be used to produce rewards.
- **Privacy**: training use requires user consent; context snapshots store only references and redacted summaries; set a retention period and support per-user deletion; train only on de-identified data. Sensitive sources such as ambient audio transcripts and SMS stay out of training samples by default.

---

## 6. Training process

### 6.1 Pipeline

```
Decision log (incl. silent) ──▶ wait for the feedback window to close ──▶ stitcher: decision + exposure + feedback + later events → sample
                                                                            │
                                                     Silent samples ──▶ backfiller: was there a "missed opportunity" later?
                                                                            │
                                                                            ▼
                  Judging: deterministic signals use the table; text and backfill go to the judge → per-span rewards + hint
                                                                            │
                                                                            ▼
                  Training (Exp1 training loop, advantage filled per span) ──▶ new model / new gate
                                                                            │
                                                                            ▼
                  Offline evaluation check ──▶ small-traffic A/B ──▶ full rollout
```

Train in daily or weekly batches, with no real-time online updates: this is easier to review and more resistant to poisoning. In the simulated world (P1), use Experiment 1's synchronous loop directly; the "feedback window" is advanced by the simulated clock.

### 6.2 Exploration and logging decision probabilities

- **Sample by model probability** among the allowed options instead of taking the maximum; every allowed option gets a probability of at least 0.05 (renormalized after clipping), so there is always exploration.
- Every decision logs: the probabilities of all options, the actual choice, the model version, the run id and the trigger source.
- Hard constraints always take precedence: exploration never crosses quiet hours, do-not-disturb or the push notification cap.

### 6.3 Off-policy correction and offline evaluation

- **At training time**: real logs come from older model versions. Experiment 1 trains synchronously and can ignore this; here it must be corrected: compute importance weights from the behavior logprobs in the logs, and truncate them (the shared loss already applies truncated importance sampling to sampled tokens, Experiment 1 §3.4; the decision marker needs the logged choice probability instead). Experiment 1's sample structure already stores the behavior logprobs.
- **Before launch**: for the decision part, use the logged probabilities with SNIPS to estimate the new policy's confirm rate and negative feedback rate; for the content part, rely on judge scores plus human review. With delayed feedback, offline evaluation can rank policies wrongly (Lee et al.), so it **only serves as a check; A/B results decide**.
- **The existing generator's historical logs have no decision probabilities**: they cannot be used for offline evaluation, nor directly as RL samples; they can only be used to calibrate the judge.

### 6.4 Shared model + user profile

- No per-user weight updates. Data from all users trains one shared model, and personal preferences live in the user profile as context. RL learns a **general skill**: understand the context and act on the preferences written in the profile.
- The same text feedback goes to two places: **into the profile**, so the user benefits right away next time; **as a hint for distillation**, so the model learns "what to do when it sees this kind of profile". Relying on retrieval-based memory alone to remember "stop bothering me" does not work well (MemPABench), which is exactly why training is needed.

---

## 7. Evaluation

| Level | Metrics |
|---|---|
| Simulated world | Opportunity recall, **speak-up precision, false-trigger rate** (share of speak-ups when the user should not be disturbed), number of times the simulated user turns off push notifications, card quality (judge) |
| Offline logs | Confirm rate and negative feedback rate estimated with decision probabilities (pre-launch check) |
| Human review | Share of useless cards, share of standout cards, mean reviewer score |
| Online A/B | Confirm rate, completion rate, dismiss rate, snooze rate, cards and push notifications per day. **Guardrails**: push opt-out rate, category opt-out rate, 7-day retention; roll back if they get worse |

- **Do not report F1 alone**: the 66.47% F1 in the Proactive Agent paper comes from 100% recall and under 50% precision, which amounts to "always trigger".
- **Open rate and acceptance rate are metrics to watch, not targets**: maximizing them directly biases toward "moments that are easy to accept" (survey by Tang et al.), which matches §1.3.

**Baselines in the simulated world**: Rules (remind 15 minutes before a meeting, remind when an important email has been unanswered for 2 hours); Status quo (one LLM run per hour, no brakes); Prompt + profile (base model + instructions + profile, no training); SFT (opportunity labels as targets); RL-only (per-span reward only); **Combined** (per-span reward + hint distillation, the main method).

---

## 8. Milestones

| Phase | Content | Acceptance criteria |
|---|---|---|
| P0 (product side) | Add the event logging in §5.2; add the hard constraints in §2.3; store silent runs in the database | The full "decision → exposure → feedback → later events" chain can be stitched by card id; a silent decision and its context can be found by run id |
| P1 (research) | Simulated world; Qwen3.5-4B single model (the format in §4.1), trained in the cloud like Experiment 1 (Experiment 1 §6); all baselines | In the simulated world, Combined beats both "Rules" and "Prompt + profile" on opportunity recall and false-trigger rate at the same time |
| P2 (launch) | Launch the gate (§4.4) with exploration and probability logging; batch-train on real logs; small-traffic A/B after the offline check | Offline-estimated confirm rate no lower than the status quo, negative feedback rate no higher than the status quo; A/B guardrails do not get worse |
| Later | Swap the generator and learn content as well (§11) | — |

P0 and P1 run in parallel: P1 depends only on the simulated world and does not wait for event logging.

---

## 9. Risks

| Risk | Symptom | Mitigation |
|---|---|---|
| Learns to be a slot machine | More cards and more push notifications earn more opens and replies | Interruption cost in the reward; confirm scores higher than a reply; turning off push notifications or a category is a strong negative signal and a guardrail |
| Feedback noise | A user dismissing a card casually does not mean the card was bad | dismiss gets only a weak negative score; feedback with an unclear reason is treated as dismiss |
| Selection bias | Feedback is only visible for contexts where a card went out | Store silent runs; sample by probability and log it; offline evaluation uses SNIPS |
| Sim-to-real gap | A policy learned in simulation does not work for real users | Simulation is only for cold start; real logs and A/B decide |
| Privacy | The model memorizes private information; sensitive data enters training | Use only de-identified data; personal information goes into the profile, not the weights; ambient audio and SMS stay out of training by default |
| Poisoning | Malicious or misleading feedback contaminates the model | Offline batch training; cap the share of samples from any single user |
| Unauthorized action | Proactively "doing something for the user" that it should not | Proactive cards may only suggest and ask; any execution requires user confirmation |

---

## 10. Related work

Only the papers that directly shape the design are listed. Check the original before citing a specific number.

| Paper | Key finding | Implication for us |
|---|---|---|
| ProAgentBench, Tang et al. (2602.04482) | SFT on 741 real examples reaches 74.0% accuracy vs. 62.1% with synthetic data; burstiness of real data 0.787, synthetic 0.166 | A small amount of real logs beats a large amount of synthetic data |
| Proactive Agent, Lu et al. (2410.12361) | An F1 of 66.47% comes from 100% recall and 49.78% precision, which is basically always triggering | Report precision and false-trigger rate as well |
| CoLabScience, Wu et al. (2604.15588) | A small model learns when to intervene with GRPO; treating all unlabeled cases as negatives works worst | Silence is not a negative example |
| ProPerSim, Kim et al. (2509.21730) | Simulated persona + candidates at each step that include "no recommendation"; much of what is learned is to talk less. Does not model annoyance or non-response | Silence is a candidate action; the simulator needs delay and fatigue |
| HeartSteps, Liao et al. (1909.03539) | A contextual bandit decides whether to send; interruption dose is part of the state; the send probability is clipped | Interruption goes into the observation and the reward; put a floor on exploration probability |
| TGL, Liu et al. (2605.30152) | A trigger model with 1.16 million parameters beats letting the LLM decide by itself | Decouple triggering from generation; a small gate is feasible |
| Survey by Tang et al. (2609.03727) | Authorization is a hard constraint; acceptance rate cannot be used directly as reward; offline evaluation needs logged decision probabilities | Hard-code the hard constraints; log probabilities |

The body also cites ProActor (Ding et al., ACL 2026), MemPABench (2610.30485, abstract only) and Lee et al. (2608.11560, abstract only).

For self-distillation from language feedback (Kleine Buening et al.), see Experiment 1. It depends on the user's next message, and **in silence there is no next message**, so "when to speak" still has to rely on reward and backfill.

---

## 11. Later / optional

Once the main line (P0–P2) works, pick from these as needed:

- **Swap the generator**: tentatively Qwen3.8-27B (dense, Apache-2.0, trainable on Tinker; training LoRA ourselves needs 4–8 H100s). Before deciding, generate once with it and once with Qwen4-35B-A3B on the same set of contexts and run an inference-only comparison. For cold start, run SFT on cards that the existing generator wrote and that got positive feedback, then train with Combined; the gate stays as the first-stage filter.
- **No-change pre-gate**: before the generator is called, the gate judges "there is probably nothing to say this time" and skips the run, saving generation cost.
- **Several cards at once**: if "at most one per decision point" clearly misses opportunities, allow 0–N cards; at that point, define separately how the reward of the decision marker is aggregated over several cards.
- **Finer rewards**: a per-user interruption coefficient (raise it when the user finds cards too frequent); a separate reward set for push notifications; whether "seen and ignored" counts as weak negative. Add these only when real data shows they are needed.
- **Stronger offline evaluation**: Doubly Robust estimation; set aside a small share of decision points for uniform exploration and flag them.
- **Multi-step modeling**: if long-term effects turn out to matter (more interruptions today make the user more likely to turn off push notifications tomorrow).
- **Public benchmarks**: ProactiveBench and ProAgentBench for offline evaluation and gate pretraining.
