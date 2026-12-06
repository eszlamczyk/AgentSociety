# 06 — Affordable Generative Agents review, and an audit of which LLM calls are decisions

Written 2026-11-21. Analysis of existing logs and code only: no simulation was run, no project code was changed, nothing is committed. Evidence tags as in `03_speedup_options.md` (**[CODE]**, **[MEASURED]**, **[EST]**, **[INFERRED]**). `pkg/` means `packages/agentsociety/agentsociety/`; other paths are relative to `examples/internet/`.

This note supersedes the "what does not need an LLM" verdicts of `03_speedup_options.md` B.2 where they replace a decision with a rule, a fitted distribution or a cache. The implementation record in 03, 02 and 05 is unchanged.

**Runs used**

| Short name | Path | What it is |
|---|---|---|
| day run | `logs/2026-10-10/` | 100 agents, 288 steps (24 h), PLGrid Bielik-11B, LLM status summary still on |
| nosummary | `logs/throughput/vllm_1000a_4h_nosummary/` (+ `.log`) | 1,000 agents, 48 steps (06:00–10:00), vLLM, templated status summary, original prompt order. 42,856 calls, 18.87 M input / 2.44 M output tokens |
| prefix | `logs/throughput/vllm_1000a_4h_prefix/` (+ `.log`) | Same, with the static-first prompt order of note 05. 56,669 calls, 24.77 M / 3.32 M tokens |

`requests.jsonl` holds token counts and latency per request but no prompt text and no call label. Call types below are inferred from token sizes and call order (section 9), and cross-checked against `$DEBUG$` lines in the run logs where those exist. Shares are therefore approximate; counts taken from run logs are exact.

---

## 1. Summary

1. **Sleeping, moving and "continue my current step" cost no LLM call.** Only 17% of agent-steps make any call. There is nothing to strip there.
2. **Two rules now constrain every speed-up** (section 2): each behavioural decision stays with an LLM, and reuse of earlier outputs is not acceptable without a diversity metric, because it works against thesis goal O1.
3. **The savings that respect both rules are in output nobody reads and in questions asked twice**: the dispatcher's `reason` text (about 28% of all generated tokens), the top-level dispatch (19% of calls, re-deciding what the planner already decided, and without seeing the planner's answer because of a rendering bug), and the emotion update (a separate call that could be extra fields in a call that already runs).
4. **AGA's Lifestyle Policy does not transfer.** Per-agent reuse would hit 2–11% of the time in our runs; a population-wide cache would hit 67–70% but is exactly the homogenisation O1 forbids. AGA itself is evaluated only by GPT-4 believability ratings.
5. **Two fidelity defects surfaced on the way**: no agent can ever shop (the consumption budget is 0 because the monthly economy plan crashes for every agent), and one noisy dispatch decision created about 500 spurious trips in the nosummary run.
6. **Nothing here is implemented.** Section 8 lists the proposals and the order to test them.

---

## 2. The constraint (set by the user, 2026-11-21)

- **Every behavioural decision must be made by an LLM.** No rule, lookup table or fitted distribution in place of a decision. Removing a call is acceptable when the call is not a decision (its output is discarded, or it repeats a decision already made), or when two decisions can be asked in one call.
- **Caching or reusing earlier LLM outputs conflicts with O1** (behaviour fidelity of the synthetic data). A cache fixes behaviour to what it already contains. That suits game NPCs; for synthetic data it is the homogeneity problem of Santos et al. 2026 ("When Plausible Is Not Realistic", arXiv:2606.13835; see `../Synthetic behavior data evaluation/llm_agent_sim_eval.md` Q1–Q2). Anything of that kind needs a diversity metric measured before and after.

Effect on `03_speedup_options.md`: the B.2 verdicts "Rule", "Sampled distribution", "Lookup" and "Cache", roadmap rows built on them, and capacity stages S2 and S4 in section F are no longer the plan. They stay in 03 as a record, marked as withdrawn.

---

## 3. Where LLM calls happen in a tick

**[CODE]** An agent's tick is `before_forward → forward → status_summary` (`pkg/agent/agent_base.py:445-466`).

- `status_summary` is an f-string unless `STATUS_SUMMARY_LLM=1` (`internetagent.py:57`, `:214`). No call.
- `forward` starts with `check_and_update_step` (`internetagent.py:363` wrapping `pkg/cityagent/societyagent.py:428`). It returns before any LLM call when the agent is moving or when the current step's time has not elapsed. A sleeping agent is simply inside a long step.
- Calls happen only at boundaries:
  - **A plan ends and the next begins** (8 sequential calls): emotion update on completion → need-satisfaction evaluation → guidance → detailed plan → website choice (if the first step uses a device) → top-level dispatch → sub-dispatch → duration.
  - **A new step of the current plan starts** (3–6 calls): website choice (optional) → top-level dispatch → then per block. Mobility: place analysis → place category → sub-category → radius. Other / Economy / Social: sub-dispatch → duration or message.
  - **A chat message arrives**: emotion update → reply decision.

**[MEASURED]** Share of agent-steps with at least one call (`06_scripts/agent_step_activity.py`):

| Run | Agent-steps with a call | Excluding step 0 | Calls per active agent-step |
|---|---|---|---|
| nosummary | 8,167 of 48,000 = 17.0% | 15.2% (35,241 calls) | 5.2 |
| prefix | 25.3% | 23.7% (50,161 calls) | 4.7 |

**[MEASURED]** Nights are not a sleep → wake → re-plan loop (day run, `06_scripts/plan_sequences.py`): of 100 agents, 11 had no plan containing a sleep step, 60 had one, 27 had two, 2 had three. Plans started per hour between 00:00 and 06:00: 47, 50, 35, 36, 23, 4, out of 1,295 in the day. A new plan has the same target as the agent's previous one in 7.4% of cases (day run) and 7.8% (nosummary), and never the same steps. The prefix run is the exception: 33.6% (section 7).

So the cost is concentrated in boundaries, and what limits step time is the length of the sequential chain at a boundary, not idle agents.

---

## 4. Call mix after the status-summary change

**[MEASURED]**, classified with `06_scripts/call_mix.py`. nosummary run:

| Call | Calls | % calls | % input | % output | In / out per call |
|---|---:|---:|---:|---:|---|
| Short answers (website, place category ×2, radius, place analysis) | 15,164 | 35.4 | 19.4 | 6.9 | 241 / 11 |
| Top-level dispatch | 8,126 | 19.0 | 19.9 | 19.7 | 463 / 59 |
| Sub-dispatch | 5,916 | 13.8 | 4.5 | 14.0 | 143 / 58 |
| Duration estimate | 3,305 | 7.7 | 6.0 | 1.2 | 345 / 9 |
| Detailed plan | 2,340 | 5.5 | 27.0 | 29.7 | 2,176 / 310 |
| Guidance | 2,339 | 5.5 | 4.6 | 13.1 | 372 / 136 |
| Unclassified (mostly message-triggered emotion updates, ~389 / 47) | 1,476 | 3.4 | 3.0 | 2.9 | — |
| Need-satisfaction evaluation | 1,338 | 3.1 | 4.8 | 5.1 | 675 / 94 |
| Emotion update on plan completion | 1,045 | 2.4 | 3.2 | 2.9 | 584 / 67 |
| Initial needs (step 0) | 1,001 | 2.3 | 2.0 | 3.1 | — |
| Chat reply | 787 | 1.8 | 5.4 | 1.5 | 1,296 / 46 |

Prefix run, same classifier: short answers 16,879 (29.8% of calls); top-level dispatch 11,254 (19.9% of calls, 21.2% of input, 19.9% of output); sub-dispatch 10,540 (18.6%, 6.4%, 18.3%); duration 4,218; detailed plan 3,040 (5.4%, 26.8%, 28.1%); guidance 3,012; needs evaluation 2,039; emotion on plan completion 1,674; chat reply 578.

Cross-checks against the run logs: 8,123 `top-level dispatch` lines (classifier: 8,126); 1,338 completed plans in `plan_logs.jsonl` (needs evaluation: 1,338); 2,340 detailed plans = those 1,338 plus 1,002 still open when the run ended.

**Correction to `05_prompt_reordering.md`.** Its call-mix table labels a bucket of 8,177 calls and 19.3% of input tokens as `emotion_update`. About 5,700 of those are top-level dispatches: the two prompts have nearly the same input size (≈ 460 tokens), and the table told them apart by output length, counting only dispatches with a short `reason` (under 50 output tokens; 2,586) as `dispatch_top`. Requests with 440–480 input tokens number 8,179, against 8,123 dispatch lines in the run log. Real emotion updates in that run are about 2,075 (737 received messages + 1,338 completed plans). The `dispatch_sub 5,918` row is right. A correction note has been added there.

**[MEASURED]** Latency (nosummary, `06_scripts/latency_by_call.py`): latency ≈ −0.31 s + 155 ms per output token, so generated tokens are what an agent's chain waits for.

| Call | Mean latency | Share of summed latency |
|---|---|---|
| Detailed plan | 60.0 s (median 25.1) | 38.5% |
| Top-level dispatch | 8.72 s | 19.5% |
| Short answers | 2.64 s | 13.6% |
| Emotion, needs evaluation, other | 9.30 s | 11.8% |
| Sub-dispatch | 5.44 s | 8.8% |
| Guidance | 10.99 s | 7.1% |
| Chat reply | 3.59 s | 0.8% |

---

## 5. Calls that are not decisions

### 5.1 The `reason` field of both dispatchers

- **[CODE]** `BlockDispatcher` (`pkg/agent/dispatcher.py:103-108`) asks for `{block_name, reason}`, both required, `block_name` first. `reason` is only written to a debug log (`:186-200`). The same class serves the top-level dispatcher and the sub-dispatchers inside the Other, Economy and Social blocks.
- **[EST]** A dispatch answer is 58–59 output tokens, of which about 10 are the block name and JSON syntax. (8,126 × 49) + (5,916 × 48) ≈ 682k tokens of 2.44 M: **about 28% of everything the model generates is `reason` text**.
- Because `block_name` is generated before `reason`, dropping the field should not change which block is chosen. Confirm on a few raw responses that the key order is as in the schema.

### 5.2 The top-level dispatch re-asks what the planner already decided

- **[CODE]** Each plan step carries a `type` (mobility / social / economy / other) chosen by the planner, which sees the agent's profile, need, time and place. The dispatch prompt tells the model to follow "the task type below" (`utils/prompts.py:17-40`), but the template writes `${context.current_step["type"]}`, and `FormatPrompt._eval_expr` (`pkg/agent/prompt.py:101-104`) looks up the whole string `current_step["type"]` as a dictionary key. It renders as `Don't know`. **The dispatcher never sees the planner's type.** It sees the intention text and the block descriptions only: no profile, no time, no place. (Already listed as a quirk in note 05; this is its consequence.)
- **[MEASURED]** (`06_scripts/dispatch_consistency.py`)

| | day run | nosummary | prefix |
|---|---|---|---|
| Dispatches | 4,917 | 8,123 | 12,075 |
| Same block as the planner's type | 76.6% | 66.3% | 68.6% |
| Intentions seen ≥ 5 times: share of calls that get the majority answer for that text | 91.5% | 93.8% | 94.8% |
| Entropy of the block choice → entropy given the intention text | 1.83 → 0.24 bits | 1.72 → 0.22 | 1.70 → 0.17 |

- Largest (planner type → block) pairs in nosummary: other → Other 3,100; mobility → Mobility 1,321; other → Mobility 776; economy → Economy 699; other → Economy 657; economy → Other 576. The planner also emits a fifth type, `work`, 257 times (128 → Economy, 129 → Other).
- **What variety the call adds is noise, and it is not tied to the agent.** "Cook the meal": EconomyBlock 89, OtherBlock 95 (day run). "Prepare for work": Mobility 589 / Economy 28 / Other 2 in nosummary, Economy 196 / Other 121 / Mobility 3 in prefix.
- **A wrong route is expensive and changes behaviour.** nosummary: the planner typed "Prepare for work" as `other` 596 times; the dispatcher sent it to MobilityBlock; place analysis answered "home" (577 of 589); the keyword guard in `utils/mobility_block_custom.py:218-240` then distrusted a "home" answer with no home word in the text and sent the agent to a searched "other" destination. Result: **512 destination searches that the plan never asked for** (584 "distrusting no-op" lines in total), each costing a place-analysis call and three place-selection calls, about 2,300 calls or 5% of the run, and ending in a trip whenever the search finds a place. In the prefix run the dispatcher stopped doing this (3 such lines). **[INFERRED]** That could explain up to a third of that run's drop in trips (5,744 → 4,076; `02_run_and_measure.md` 3.5).

Options, both leave the decision with an LLM:

- **B1 — fix the rendering** (pass the type under a flat context key) so the dispatcher sees the type it is told to follow. Keeps the call; expected to raise agreement with the plan. Smallest change.
- **B2 — let the planner's `type` select the block and drop the call.** The decision is then made once, by the call that knows the agent. Saves 8,123 calls (19%) and one link in every chain. Needs a mapping for `work` (→ EconomyBlock) and for unknown values (→ current dispatcher as fallback).

Either one changes 23–34% of routes, so it is a behaviour change and needs its own comparison run.

### 5.3 Place analysis

For reference: for repeated intentions the home / workplace / other answer is the majority one in 95.4% (day), 96.6% (nosummary), 98.4% (prefix) of calls; entropy 1.5 bits → 0.13 / 0.14 / 0.07 given the text. It is nearly a function of the text, but it is the only call that sees the agent's known places, and it costs 9 output tokens. Leave it.

### 5.4 Shopping always fails (fidelity defect, not a saving)

- **[CODE]** `ConsumptionBlock.forward` (`pkg/cityagent/blocks/economy_block.py:206-220`) refuses when `consumption >= to_consumption_currency`. That budget defaults to 0.0 (`pkg/cityagent/memory_config.py:248-251`) and is only set by the monthly economy plan (`economy_block.py:548`), which runs from `EconomyBlock.before_forward` (`:349-354`).
- **[MEASURED]** The monthly plan raises `list index out of range` for every agent in every run (1,000 warnings in each 1,000-agent log, 100 in the day run). The line is `bank_id = bank_id[0]` (`:443`): the example has no bank, firm or government agents (`04_agent_configuration.md` A.4, last row). The budget therefore stays 0 and **every consumption step is refused** with "I have passed the monthly consumption limit, so I will not consume."
- **[MEASURED]** Failed steps: day run 792 (712 of them this refusal), nosummary 951 (890), prefix 1,799 (1,208). A refused step has taken a top-level dispatch and an Economy sub-dispatch, ends with zero duration, and puts the refusal text into the log that the needs evaluation reads.
- The same crash means the monthly plan's own LLM call and the 20-item questionnaire (`economy_block.py:500`, `:589`) never run. Row 15 of the call inventory in `03_speedup_options.md` A.4 assumed they did.
- **This does not save calls when fixed.** A successful consumption makes no LLM call either; it lasts 20 simulated minutes instead of 0. The fix is about behaviour: today shopping steps finish instantly and report failure. How to fix is a design decision: add firm and bank agents so the vendored economy works, or give agents a budget at initialisation, or replace the block. Not verified: what `ConsumptionBlock` does with an empty firm list once the budget is positive.

---

## 6. Emotion update

**[CODE]** `CognitionBlock.emotion_update(incident)` (`pkg/cityagent/blocks/cognition_block.py:317`) returns `{sadness, joy, fear, disgust, anger, surprise, conclusion, word}`.

- **Triggers:** every received chat message (`internetagent.py:826-845`) and every completed or failed plan (`societyagent.py:478`, `:507`).
- **What is read afterwards:** only `word` (`emotion_types`) reaches other prompts: plan, guidance, radius, duration, chat reply. The six intensities feed the next emotion update and the once-a-day thought and attitude updates. `conclusion` is stored as the agent's thought on the plan path and thrown away on the message path (`internetagent.py:835-837`).
- **The plan-completion incident is always a success.** Failed steps are flipped to success (`internetagent.py:363-396`) so that one failure does not abort the plan; the incident text is therefore always "You have successfully completed the plan: …".

**[MEASURED]** Volume = messages received + plans completed:

| Run | On message | On plan completion | Share of calls |
|---|---|---|---|
| day run | 2,099 | 1,295 | ≈ 12% of the ~27,500 calls left after the status summary |
| nosummary | 737 | 1,338 | 4.8% |
| prefix | 578 | 2,039 | 4.6% |

Parse failures: 2–3 per run.

**[MEASURED]** The emotion word stored when a plan is generated (`06_scripts/diversity_baseline.py`). Every agent's first plan carries the default "Relief" (`memory_config.py:191-194`), so first plans are excluded:

| Run | Plans #2+ | Distinct words | Entropy | Most common |
|---|---|---|---|---|
| day run | 1,195 | 23 | 2.24 bits | Joy 46%, Satisfaction 32%, Relief 7% |
| nosummary | 474 | 23 | 3.59 bits | Relief 18%, Satisfaction 17%, Hope 14% |
| prefix | 1,064 | 12 | 0.56 bits | Relief 92%, Neutral 4% |

- With the original prompt order the word varies. An earlier reading of this data ("Relief 71%" in nosummary) counted the 864 first plans with their default and was wrong.
- **With static-first prompts the emotion channel collapses to "Relief".** The word list, the question and the JSON example `… "word": "Relief"}` used to be the end of the prompt, after the incident; they are now the system message, and the incident comes last. **[INFERRED]** The model copies the example word when the instructions come first. Not confirmed, and the direction is not obvious, because prompts and responses are not logged. Test: send one emotion prompt in both layouts 50 times and count the words; then change the example word and see whether the mode follows it.
- In the day run 78% of plans start in Joy or Satisfaction, which follows from the always-successful incident.

**Reduction that keeps the LLM:**

- **Plan completion: ask for the emotion fields in the needs-evaluation call.** The two calls run back to back on the same input (the finished plan and its step log). One call fewer per plan (1,338 here) and one link fewer in the 8-call chain.
- **Message: add the emotion fields to the chat-reply JSON, before the reply text**, so the reply is still conditioned on them. One call fewer per received message (737 here, 2,099 on the day run). `conclusion` can be dropped on this path; nothing reads it.
- Not proposed: updating less often, or a formula. Both take the decision away or change what an agent feels about a given message.

Both merges change prompts, and note 05 showed that even a reorder moves behaviour. Each needs its own comparison run, with the emotion-word distribution as an explicit check.

---

## 7. Affordable Generative Agents (Yu et al., TMLR 08/2024, arXiv:2402.02053)

Paper read in full (`~/agh/papers/2701_Affordable_Generative_Agents.pdf`); code read at `~/Affordable-Generative-Agents` (commit `18359cb`, 2024-08-28).

**What it does**

- **Lifestyle Policy.** Stores a successful plan decomposition with its execution condition and reuses it when a new task matches: exact text first, then embedding cosine above 0.97 (`GA/reverie/backend_server/pool.py:97`; the paper states the same threshold).
- **A second cache the paper barely mentions**: `sub_task_pool` (`pool.py:122`) maps an action text to everything derived from it (location, object, event triple), skipping about 8 LLM calls per action.
- **Social Memory.** A short relationship summary replaces the retrieved event list in dialogue prompts.
- **Mind Wandering** (§6): random events injected into prompts to widen the set of activities. Described in the paper; I did not find it in the released code.
- **Scope:** pools are per agent and saved to JSON between runs.

**What it reports**

- Token cost with GPT-3.5-Turbo over two game days: Lifestyle Policy alone 40.2% of baseline, Social Memory alone 58.6%, both 31.1% (3-agent town); 42.7% in the 25-agent town; 3.4% in VirtualHome.
- These figures are with pools already filled by earlier runs. The limitations section says so: "AGA must be executed repeatedly to store certain policies."
- Evaluation is GPT-4 rating activities and dialogues for human-likeness on a 5-point Likert scale (Table 3). No distributional or diversity metric. The paper's own analysis (Fig. 7) is that agents "cease to generate new activities" after repeated runs, and it presents that finiteness as the reason caching is safe.

**Replay on our logs** — **[MEASURED]**, `06_scripts/cache_replay.py`, exact match after lower-casing and stripping punctuation:

| Key | Run | Total | Distinct | Seen before, any agent | Seen before, same agent |
|---|---|---:|---:|---:|---:|
| Step intention | day run | 5,553 | 1,862 | 66.5% | 10.8% |
| | nosummary | 5,986 | 1,978 | 67.0% | 1.7% |
| | prefix | 10,169 | 3,021 | 70.3% | 2.2% |
| Plan target | day run | 1,295 | 76 | 94.1% | — |
| | nosummary | 1,338 | 99 | 92.6% | — |
| | prefix | 2,039 | 37 | 98.2% | — |
| Whole plan (target + steps) | day run | 1,295 | 1,148 | 11.4% | 1.0% |
| | nosummary | 1,338 | 1,211 | 9.5% | 0.0% |
| | prefix | 2,039 | 1,888 | 7.4% | 0.0% |

- **Per-agent reuse, as AGA does it, would almost never hit** within one simulated day.
- **Targets repeat, plans do not.** A cache keyed on the target would turn about 1,200 distinct plans into fewer than 100.
- **No saturation.** Share of step intentions never seen before, per eighth of the day run: 56, 49, 37, 29, 28, 22, 24, 23%. This is unlike AGA's Fig. 7, and it is the variety O1 needs.

**Verdict**

- **Not adopted: Lifestyle Policy, in either scope.** Per agent it does not hit. Shared across agents it would hit two thirds of the time and would by construction make agents with the same step text behave identically, with no evidence from AGA that this preserves anything beyond believability. If it is ever revisited (multi-day runs), the diversity baseline of section 8.2 has to be measured with and without it.
- **Social Memory: no speed-up here; a low-priority "maybe" as a fidelity feature** (looked at again 2026-11-21, section 7.1).
- **Not adopted: Mind Wandering.** Our runs do not saturate, so there is no shortage of new activities to fix.
- **What does carry over is the observation, not the mechanism:** many of our calls are a function of the step text alone (section 5.2, 5.3). AGA answers that with a cache. Under our constraint the answer is to stop asking the redundant question, or to ask it inside a call that already runs.
- For the literature review: AGA is an example of evaluation by LLM-judged believability only, the weakest family in `llm_agent_sim_eval.md` Q1.

### 7.1 Inter-agent interactions (Social Memory) in more detail

**What AGA does (paper §3.2, appendix B).** For each conversation partner an agent keeps two things: "Relationship & Feeling" keywords (for example "acquaintances, friendly") and "Summary Events", a short summary of the events relevant to that partner. The dialogue prompt gets these instead of the 30–45 events that Generative Agents retrieves from the memory stream for every dialogue round (about 2,000 tokens → about 100). After a conversation ends, one extra LLM call updates the relationship and feeling.

**Why it saves nothing in our simulation.**

- **[CODE]** Our chat-reply prompt has no retrieved events to compress. It is a fixed rules text (`CHAT_REPLY_SYSTEM_PROMPT`, 3,307 characters) plus a 524-character template with gender, occupation, personality, emotion word, relationship label and strength, current step, and the last 10 turns (`internetagent.py:842-880`, `utils/prompts.py:254`, `:308`).
- **[MEASURED]** About 85% of the 1,296 input tokens of a chat-reply call are those fixed rules (`05_prompt_reordering.md`: 3,378 of 3,928 characters shared across agents). With the static-first layout they are prefix-cache hits. The part Social Memory would shorten is the transcript, at most 100–150 tokens per call.
- Adding it would add about 100 tokens to each prompt and one LLM call per conversation. Cost goes up, not down.
- If chat cost ever needs cutting, the lever is the length of the rules text. Chat replies are 5.4% of input tokens in the 4-hour morning runs but about 15% on a full day once the status summary is gone (2,099 replies × ~1,300 tokens at 100 agents).

**What it could add: memory of people across conversations.** This is a fidelity gap in our agents, not a cost item.

- **[CODE]** Relationship type and strength are drawn once by `utils/social_network.py` and I found no code that changes them afterwards. An agent's only memory of a partner is the stored chat string, cut to 40 turns, of which the model sees 10.
- A per-partner record (relationship, feeling, two-line summary), updated by one LLM call when a conversation ends, would let ties strengthen or cool and let later chats refer to earlier ones. That is an LLM decision per agent pair, so it fits the constraint, and it makes agents less alike rather than more.
- It only shows up in runs longer than one day, and only if who-talks-to-whom and message content are among the evaluated outputs.

**Status: maybe, low priority.** Not a speed-up. Revisit when multi-day runs exist and the chat graph is being evaluated. Cost if adopted: one more call per conversation and a behaviour change to validate.

---

## 8. Proposals, and how to test them

### 8.1 Ranked list (none implemented)

| # | Change | Saves (nosummary run) | Decision stays with an LLM? | Risk to O1 |
|---|---|---|---|---|
| A | Drop `reason` from the dispatcher schema | ~28% of generated tokens; no calls | Yes, same call | Should be none; check key order on raw responses |
| B1 | Fix the `Don't know` rendering so the dispatcher sees the planner's type | Nothing directly | Yes | Changes routes (towards the plan) |
| B2 | Planner's step `type` selects the block; no top-level dispatch call | 8,123 calls (19%), 20% of input tokens, 1 chain link | Yes, made by the planner | Changes 23–34% of routes; removes spurious trips of section 5.2 |
| C | Emotion fields in the needs-evaluation call at plan completion | 1,338 calls (3.1%), 1 chain link | Yes | Prompt change; watch the emotion word |
| D | Emotion fields in the chat-reply JSON | 737 calls (1.7%); 2,099 on a full day at 100 agents | Yes | Prompt change; watch reply rate and emotion word |
| E | Make consumption possible (section 5.4) | No calls | n/a | A fidelity repair; shopping steps start to take time |
| F | Sub-dispatch chosen inside the plan (later) | up to 5,916 calls (14%) | Yes | Larger plan-prompt change; do last |
| G | **Maybe, low priority:** per-partner relationship record, AGA's Social Memory (section 7.1) | Nothing. Adds one call per conversation | Yes | A fidelity feature for multi-day runs, not a speed-up |

A + B2 + C + D together: about 24% of calls, about a quarter of input tokens and about 30% of generated tokens **[EST]**; the plan-boundary chain goes from 8 sequential calls to 6. Leave alone: detailed plan, guidance, duration estimates, place choice, chat reply, message generation. Those are per-agent decisions.

Open before B: whether the emotion collapse of section 6 is caused by the example word. If so it is a one-word prompt fix and belongs with the static-first follow-ups in note 05.

### 8.2 Diversity baseline

Any change to prompts or call structure gets these numbers before and after, next to `metrics/compare_runs.py`. **[MEASURED]** today (`06_scripts/diversity_baseline.py`):

| Indicator | day run (100 agents, 24 h) | nosummary (1,000, 4 h) | prefix (1,000, 4 h) |
|---|---|---|---|
| Plans / agents with a plan | 1,295 / 100 | 1,338 / 864 | 2,039 / 975 |
| Distinct plan targets; entropy | 76; 4.04 bits | 99; 4.64 bits | 37; 2.26 bits |
| Distinct step intentions (share of all); entropy | 34%; 9.32 bits | 33%; 9.19 bits | 30%; 9.79 bits |
| Whole plans that are distinct | 89% | 91% | 93% |
| New plan repeats the agent's previous target | 7.4% | 7.8% | 33.6% |
| Plans at the 6-step maximum | 31% | 35% | 55% |
| Emotion word, plans #2+: distinct; entropy | 23; 2.24 bits | 23; 3.59 bits | 12; 0.56 bits |

- nosummary and prefix are directly comparable (same agents, hours and model; only the prompt order differs). The day run covers 24 h with 100 agents and is listed for reference.
- **The table already shows a homogenisation that the plan and trip counts in note 02 did not name**: after the reorder, plan targets fall from 99 to 37 kinds, a third of new plans repeat the previous target, and the emotion word is constant.
- Still to add, because they need the position and device logs: between-agent variance of time budgets per activity type, unicity of location traces, Vendi score on chat text, coverage against the baseline run (definitions in `metrics/evaluation_methods_research.md` and `llm_agent_sim_eval.md` Q2).

### 8.3 Procedure

1. Run the unchanged configuration twice more at 1,000 agents × 48 steps to get the run-to-run spread of `cmp_summary.csv` and of the table in 8.2 (the noise floor of `03_speedup_options.md` B.4 has still not been measured).
2. One change per run, in the order A, B1 or B2, C, D. E separately, since it is meant to change behaviour.
3. Accept a change when the comparison and the diversity indicators stay inside the spread, or move towards reference data.

---

## 9. Scripts and limits

`06_scripts/` (plain Python, standard library only; run from `examples/internet/`):

| Script | Input | Gives |
|---|---|---|
| `agent_step_activity.py` | `requests.jsonl`, agent count, step count | Share of agent-steps with a call; sample call sequences |
| `call_mix.py` | `requests.jsonl` | Call mix by inferred type |
| `latency_by_call.py` | `requests.jsonl` | Latency per call class; fit against output tokens |
| `dispatch_consistency.py` | run log | Dispatch vs planner type; consistency per intention; no-op and failed-step counts |
| `plan_sequences.py` | `plan_logs.jsonl` | Repeated targets, emotion words, sleep plans per agent, plans per hour |
| `cache_replay.py` | `plan_logs.jsonl` | Hit rates of an exact-match cache, any agent and same agent |
| `diversity_baseline.py` | `plan_logs.jsonl` | The table in 8.2 |

Limits:

- **Call types are inferred.** The classifier uses token-size windows that fit these two runs (plan ≥ 1,950 input tokens; chat reply 1,000–1,950; top-level dispatch 458–470; and so on) and each agent's call order. It will need new windows if prompts change. Message-triggered emotion updates are not adjacent to the chat reply in start order, so most land in "unclassified"; their volume is taken from the run log instead.
- **The fix is cheap:** have the client write a `call_type` label per request into `requests.jsonl` (listed in `02_run_and_measure.md` section 6).
- The day run used a different backend (PLGrid) and had the status-summary call on; its counts are used only for behaviour, not for cost.
- All three runs are single runs at temperature 1 with no seed. Differences between nosummary and prefix include run-to-run noise of unknown size.
