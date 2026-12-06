# 05 — Static-first prompt layout for vLLM prefix caching

Plan written 2026-11-08. Implementation and results are appended at the bottom by the agent that does the work.

## Goal

Raise the vLLM prefix-cache hit rate of the internet simulation's LLM calls by reordering every prompt so that text identical across agents and steps comes first and per-agent / per-step text comes last. **Wording, information content, sampling parameters, schemas and `max_tokens` must not change** — only the order of the text and the split between system and user messages. The output of the model should be statistically the same; the server should just do less work.

## Why (measured, 2026-11-06..08, one A100 40 GB, Bielik-11B-v3.0-Instruct, vLLM 0.32.0)

- vLLM caches KV blocks (16 tokens each) keyed by the exact token prefix. The first token that differs between two requests ends reuse for everything after it.
- Prefix-cache hit rate: 0.27 in step 0, 0.21–0.24 in steady state, up to 0.46 in the best step.
- Step 0 (initial planning of all agents) costs 12 min at 1,000 agents and 37 min at 3,000, is KV-cache-bound (1,329 preemptions) and linear in agent count. 51.6% of its input tokens are one request per agent of 2,000–2,249 tokens — the detailed-plan prompt, which is ~1,470 tokens of static instructions plus the agent's profile. Those 3,000 requests are nearly identical, but the per-agent fields are at the top of the prompt, so the cache misses almost all of it.
- Server throughput tracks the hit rate: 11.1k tok/s in the step with hit rate 0.41–0.46, 6–7k in steps at ~0.22. Cached prompt tokens are nearly free.
- Earlier estimate (03_speedup_options.md C.3): about 74% of plan-prompt tokens and 53% of chat-prompt tokens can become cacheable.

## Where the prompts are

All paths relative to `examples/internet/`. Line numbers are from an earlier read; verify them.

| Prompt | Where | Notes |
|---|---|---|
| `CUSTOM_DETAILED_PLAN_PROMPT` | `utils/prompts.py:51` | Largest and most frequent large call. Variables first (`:54-82`), ~1,470 static tokens after (`:86-180`) |
| `CHAT_REPLY_PROMPT` | `utils/prompts.py:218` | Variables `:220-234`, ~710 static tokens of rules/examples after |
| `CUSTOM_BLOCK_DISPATCH_PROMPT` | `utils/prompts.py:1` | Block list is static, intention is variable |
| `INTERNET_AWARENESS_PROMPT` | `utils/prompts.py:25` | check how it is used |
| `TIME_AWARE_SLEEP_PROMPT` | `utils/prompts.py:185` | |
| `TIME_AWARE_TIME_ESTIMATE_PROMPT` | `utils/other_block_custom.py:32` | |
| `TIME_AWARE_EVALUATION_PROMPT` | `utils/needs_block_custom.py:100` | |
| `CUSTOM_PLACE_ANALYSIS_PROMPT` | `utils/mobility_block_custom.py:77` | |
| Dispatcher (framework) | `packages/agentsociety/agentsociety/agent/dispatcher.py` | `DISPATCHER_PROMPT` puts the intention before anything else; the vLLM branch in `dispatch()` appends the block descriptions *after* the intention (`dialog[-1]["content"] = ...`). The block list is static per agent class and should come first |
| Framework blocks still used by `InternetAgent` | `packages/agentsociety/agentsociety/cityagent/` (vendored, editable install) | Inventory which framework prompts the internet example actually sends (plan guidance, emotion update, social blocks, place selection, …) by following `internetagent.py` and the custom blocks under `utils/`. Reorder those too if they are sent at volume |

Mechanism available: `FormatPrompt(template, system_prompt=..., memory=...)` in `packages/agentsociety/agentsociety/agent/prompt.py` (`system_prompt` at `:25`, emitted as the first message in `to_dialog()` at `:214`). Bielik uses a ChatML template, so a system message is rendered first and is part of the cached prefix.

## Target layout for every prompt

1. **System message**: all instructions, rules, output format, examples — everything that is identical for every agent and every step.
2. **User message, top**: per-agent fields that do not change during a run (profile: name, age, occupation, personality, devices, home/work, interests). Same agent → same prefix across its steps.
3. **User message, bottom**: per-step fields (time, current need/intention, emotion, recent memory, plan so far, incoming message).

Keep the exact sentences; moving a labelled field moves its label with it. Where a variable is embedded mid-sentence inside static text, leave that sentence intact and move it as a unit to the volatile part rather than rewriting it.

## Verification (offline, no GPU needed)

1. Render each reordered prompt for at least 3 different agents at 2 different ticks, using the real `FormatPrompt`/memory path (not by hand), and compare with the pre-change rendering: the **multiset of sentences/fields must be identical**, only the order differs. A small script under `metrics/` or the scratchpad that diffs sorted lines is enough.
2. For each prompt type report the length of the common prefix (a) across agents at the same tick and (b) for the same agent across ticks, before and after. Use the Bielik tokenizer if it is in the local HF cache; otherwise characters are an acceptable proxy (a 16-token block is roughly 60 characters). Weight by call frequency to give an expected overall hit-rate gain.
3. Check `to_dialog()` output for each prompt: the system message exists and is the first message, and no prompt sends an empty user message.
4. Run the existing smoke path if a vLLM server is reachable (`curl -s localhost:8000/v1/models -H "Authorization: Bearer $(cat hpc/.vllm_api_key)"`; never print the key): `../../.venv/bin/python throughput_test.py --backend vllm --agents 100 --steps 2 --concurrency 256 --label smoke_prefix 2>&1 | tee logs/throughput/smoke_prefix.log`, then compare `vllm_prefix_hit_rate` in `python metrics/throughput_report.py logs/throughput/smoke_nosummary logs/throughput/smoke_prefix`. If no server is up, say so and skip.

Fidelity check (to be run by the user later, not by the agent): 1,000 agents × 48 steps on vLLM, compared with `logs/throughput/vllm_1000a_4h_nosummary` using `metrics/throughput_report.py` and `metrics/compare_runs.py`.

## Constraints

- Do not commit. Do not touch `.env` or `hpc/.vllm_api_key`.
- Do not change `max_tokens`, temperatures, JSON schemas, tool definitions, the dispatcher's vLLM/PLGrid branching, or any non-prompt logic.
- The PLGrid backend sends the same prompts; the reorder must work for both (it is harmless there).
- Keep the `{{agent.interests}}`-style placeholders exactly as they are, even where they look wrong (`04_agent_configuration.md` notes `utils/prompts.py:73-75` may pass them literally); fixing that is a separate change.

## Results

Implemented 2026-11-08. Nothing committed. No vLLM server answered on `localhost:8000` (`curl` returned 000), so the live smoke test was skipped; everything below is offline.

### Layout used

Every prompt is now `[system: all text identical for every agent and step] [user: environment fields (same for everyone) → stable per-agent profile → per-step fields last]`. Sentences were moved, never rewritten. System prompts are plain strings (FormatPrompt sends `system_prompt` as-is), so their JSON examples use single braces where the old single-message templates had `{{ }}`; the rendered text is identical.

### Files changed (path → what moved)

Example (`examples/internet/`):

| File | Change |
|---|---|
| `utils/prompts.py` | Every prompt split into `*_SYSTEM_PROMPT` + user template: `CUSTOM_BLOCK_DISPATCH_*` (rules → system; "Select the most appropriate block…" + task → user), `CUSTOM_DETAILED_PLAN_*` (all routine rules, notes and JSON example → system via `detailed_plan_system_prompt(max_plan_steps)`; user = weather/temperature/other info → consumption/occupation/age → ICT block incl. the three literal `{{agent.*}}` lines → plan target, location, emotion, thought, time, day info), `TIME_AWARE_SLEEP_*`, `CHAT_REPLY_*` (the one-line system message that lived in `internetagent.py` is now the first line of `CHAT_REPLY_SYSTEM_PROMPT`, followed by the rules and examples; user = who I am → who wrote → doing now → time → counts → transcript → new message). New static-first copies of framework prompts: `CUSTOM_GUIDANCE_SELECTION_*`, `CUSTOM_INITIAL_NEEDS_*`, `WORKTIME_ESTIMATE_*`, `TIME_ESTIMATE_*`, `WEBSITE_SELECTION_SYSTEM_PROMPT`. `INTERNET_AWARENESS_PROMPT` untouched (it is not referenced anywhere). |
| `internetagent.py` | New `_install_static_first_prompts()` called at the end of `__init__`: re-registers the top-level dispatcher prompt with its system part, replaces `plan_block.detail_prompt` / `plan_block.guidance_prompt`, `needs_block.initial_prompt` and the vendored `EconomyBlock.work_block.guidance_prompt` with system+user `FormatPrompt`s. `do_chat` sends `CHAT_REPLY_SYSTEM_PROMPT`. `_select_website_for_task`: rules → system message, interests first in the user message, site list last ("Website:" cue stays at the end). `agent_params.need_initialization_prompt` set like the other two params. |
| `utils/other_block_custom.py` | `TIME_AWARE_TIME_ESTIMATE_*` split; `OtherBlock.__init__` re-wraps the vendored `SleepBlock.guidance_prompt` with `TIME_AWARE_SLEEP_SYSTEM_PROMPT` (only when the configured sleep prompt is the time-aware one). |
| `utils/needs_block_custom.py` | `TIME_AWARE_EVALUATION_*`: "You are an evaluation system…" + "Please return an updated value for ALL FOUR…" → system; user = Notes block first (note 1 names `{current_need}` mid-sentence, so the block stays in the user part; it has five variants, one per need), then goal/time/log/satisfaction. Constructor re-wraps `evaluation_prompt`. |
| `utils/mobility_block_custom.py` | `CUSTOM_PLACE_ANALYSIS_*` split (user = other info → place list sentence → plan → requirement). Static-first copies of the vendored `PLACE_TYPE_SELECTION`, `PLACE_SECOND_TYPE_SELECTION`, `RADIUS` prompts, attached to `place_selection_block` in `MobilityBlock.__init__`. |
| `utils/social_block_custom.py` | Static-first copies of the vendored `FindPersonBlock.prompt` and `MessageBlock.default_message_template` (instructions/output format first, profile, then intention/emotion/thought/chat history; user message only, see below); `SocialNoneBlock.guidance_prompt` re-wrapped with `TIME_ESTIMATE_SYSTEM_PROMPT`. |

Framework (`packages/agentsociety/agentsociety/`, both hunks commented with a pointer to this note):

| File | Change |
|---|---|
| `agent/dispatcher.py` | `BlockDispatcher.__init__` and `register_dispatcher_prompt` take an optional `system_prompt`. In the vLLM branch the block list + "Answer with a JSON object…" is appended to the system message (or becomes one if the prompt has none) instead of being appended after the intention. The PLGrid/tools branch, the schema and the branching are untouched. Sub-dispatchers (Other/Social/Economy blocks) use the vendored `DISPATCHER_PROMPT` unchanged: it was already static-first, and the block list now precedes it. |
| `cityagent/blocks/cognition_block.py` | `emotion_update` only: the 21-word list and the "Please reconsider…" question/JSON example are the system message; user = profile sentences → intensities → thought → incident. `thought_update`/`attitude_update` (once per simulated day) untouched. |

### Verification

Harness (scratchpad, `render_prompts.py` / `compare.py` / `weight.py`): renders 19 prompt types for 3 agents × 2 ticks through the real code paths — `FormatPrompt.format/to_dialog`, `BlockDispatcher.dispatch` (vLLM branch, capturing LLM), `CognitionBlock.emotion_update`, `InternetAgent.do_chat`, `InternetAgent._select_website_for_task`, and the custom block constructors — once against a copy of the pre-change tree (plus the pre-change `dispatcher.py`/`cognition_block.py`) and once against the current tree, with a stub memory. Per-agent state (plan, intention, need, emotion, thought, incident, transcript) differs per agent and per tick; weather/temperature/time are shared per tick.

1. **Content:** multiset of whitespace-separated tokens identical for all 114 (agent-tick × prompt) pairs. The only line-level difference is the intended split of `needs_eval`'s first line at the sentence boundary ("You are an evaluation system for an intelligent agent." / "The agent has performed the following actions to satisfy the {need} need:").
2. **`to_dialog()`:** 17 of 19 prompt types now send `[system, user]` with a non-empty system message first and a non-empty user message. `find_person` and `message_gen` are user-only (the vendored blocks build `FormatPrompt(template)` inside their `forward()`/`get_prompt()` with no system parameter; adding one would mean copying those methods). Their static text is at the top of the user message instead, which caches the same way.
3. **Common prefix** (tokens = Qwen3-0.6B BPE, the only tokenizer in the local HF cache; Bielik's is not. From the 4h run's observed sizes the Bielik/Qwen ratio is 1.10–1.25, so block counts below are slightly conservative). `xagent` = common prefix of the 3 agents at the same tick, `xtick` = same agent across the 2 ticks, `xall` = across all 6 renderings (the always-hot prefix):

| prompt | tokens | before xagent / xtick / xall | after xagent / xtick / xall | 16-token blocks shared across agents, before → after |
|---|---:|---|---|---|
| plan_detail | 1,940 | 3% / 3% / 3% | 87% / 94% / 87% | 4 → 105 |
| plan_guidance | 338 | 20% / 20% / 20% | 77% / 81% / 77% | 4 → 16 |
| initial_needs | 312 | 12% / 26% / 12% | 82% / 96% / 82% | 2 → 16 |
| dispatch_top | 414 | 4% / 4% / 4% | 94% / 94% / 94% | 1 → 24 |
| dispatch_sub | 166 | 27% / 27% / 27% | 93% / 93% / 93% | 2 → 9 |
| emotion_update | 363 | 2% / 34% / 2% | 53% / 84% / 53% | 0 → 11 |
| chat_reply | 1,040 | 6% / 8% / 6% | 86% / 88% / 86% | 3 → 55 |
| website | 219 | 17% / 100%* / 17% | 43% / 100%* / 43% | 2 → 5 |
| other_time | 290 | 13% / 13% / 13% | 79% / 79% / 79% | 2 → 14 |
| sleep_time | 197 | 35% / 29% / 29% | 96% / 91% / 91% | 4 → 11 |
| worktime | 160 | 31% / 31% / 31% | 96% / 96% / 96% | 3 → 9 |
| needs_eval | 492 | 5% / 5% / 5% | 8% / 8% / 8% (same need: 71%, see below) | 1 → 2 (same need: 21) |
| place_analysis | 228 | 15% / 15% / 15% | 83% / 83% / 83% | 2 → 11 |
| place_type | 151 | 23% / 23% / 23% | 74% / 74% / 74% | 2 → 7 |
| place_type2 | 137 | 25% / 25% / 25% | 71% / 71% / 71% | 2 → 6 |
| radius | 159 | 32% / 32% / 32% | 89% / 89% / 89% | 3 → 8 |
| find_person | 270 | 11% / 30% / 11% | 36% / 56% / 36% | 1 → 6 |
| message_gen | 244 | 2% / 18% / 2% | 31% / 55% / 31% | 0 → 4 |
| social_time | 188 | 20% / 20% / 20% | 76% / 76% / 76% | 2 → 8 |

\* the website sample used the same action for both ticks. `needs_eval`: across different needs the prefix stops at "Notes: 1. The dimension matching the current need (…)"; for two calls with the same need (different agents, different ticks) the common prefix is 348–356 of ~490 tokens (71%) after vs 29–38 (6–8%) before. With five need values all of those variants stay hot.

In characters (≈60 chars per block) the picture is the same, e.g. plan_detail 365 → 7,314 shared chars of 8,355 across agents; chat_reply 270 → 3,378 of 3,928; dispatch_top 95 → 1,854 of 1,972; emotion_update 36 → 685 of 1,424.

4. **Weighting by the real call mix** (`logs/throughput/vllm_1000a_4h_nosummary/requests.jsonl`, 42,856 requests, 18.87M input tokens, 1,000 agents × 48 steps). Requests were attributed to prompt types from (input, output) token sizes, calibrated on per-agent call sequences: step 0 is initial_needs (386 in / 75 out) → guidance (370/127) → plan (2,177/≈300) → website (277/5) → top dispatch (461/42) → sub-dispatch (135–151/40–70); emotion_update is ≈462/55–92, needs_eval 600–750/≈85, chat_reply 1,150–1,500/≈45, mobility steps are place_type (219–248/15) → place_type2 (174–322/15) → radius (173/15) → place_analysis (257–286/9), time estimates 300–360/8. Per type: calls, share of input tokens, cross-agent prefix before → after (whole 16-token blocks):

| type | calls | token share | before → after |
|---|---:|---:|---|
| plan_detail | 2,340 | 27.0% | 3% → 87% |
| emotion_update | 8,177 | 19.3% | 0% → 49% |
| needs_eval | 1,971 | 6.9% | 3% → 7% (71% between same-need calls) |
| dispatch_top | 2,586 | 6.3% | 4% → 93% |
| other_time | 3,197 | 5.6% | 11% → 77% |
| website | 3,974 | 5.5% | 15% → 37% |
| chat_reply | 787 | 5.4% | 5% → 85% |
| place_type(+2) | 4,082 | 5.0% | 22% → 74% |
| plan_guidance | 2,337 | 4.6% | 19% → 76% |
| dispatch_sub | 5,918 | 4.5% | 20% → 86% |
| place_analysis | 3,019 | 4.4% | 14% → 77% |
| radius | 2,919 | 2.7% | 31% → 80% |
| initial_needs | 1,000 | 2.0% | 10% → 82% |
| sleep_time | 549 | 0.7% | 33% → 89% |

> **Correction (2026-11-21).** Two rows of this table are mislabelled. The `emotion_update` and top-dispatch prompts have nearly the same input size (≈ 460 tokens), and the attribution split them by output length. Most of the `emotion_update` bucket is top-level dispatches with a longer `reason`.
>
> | type | as listed | corrected |
> |---|---|---|
> | dispatch_top | 2,586 calls, 6.3% | **8,123 calls** (count of `top-level dispatch` lines in the run log; 8,179 requests have 440–480 input tokens), **≈ 19.9%** of input tokens |
> | emotion_update | 8,177 calls, 19.3% | **≈ 2,075 calls** (737 received messages + 1,338 completed plans), **≈ 5–6%** of input tokens |
>
> The other rows agree with an independent classification within a few percent (`06_aga_review_and_call_audit.md` section 4, script `06_scripts/call_mix.py`). Effect on the weighted figure below: the dispatch prompt shares 93% of its tokens and the emotion prompt 49%, so the "after" share is about 75% rather than 68.9% **[EST]**, which fits the hit rate measured later (0.78) better. Nothing in the reordering itself depended on these two rows.

**Weighted share of input tokens inside a prefix shared by all concurrent requests of the same type: 7.9% before → 68.9% after** (≈73% if `needs_eval`'s same-need sharing is counted). This is the static-prefix share, not a hit-rate prediction: the measured 21–24% hit rate before came on top of the 7.9% from same-agent/same-tick repeats and from step-0 requests sharing time and location, and those contributions remain. The expected hit rate after is therefore "≥ 65%" rather than exactly 69%; the fidelity run (1,000 × 48 vs `vllm_1000a_4h_nosummary`) will give the real number. Keep `--enable-prefix-caching` on.

Note on the KV budget: Bielik-11B stores ≈200 KB of KV per token, so the A100's cache holds on the order of 60k tokens — about 30 plan prompts. Only prefixes that are requested continuously stay resident. That is why the measurement weights the cross-agent prefix (the system part, which every request of a type touches) rather than the per-agent "same prefix across ticks" tier: an agent's previous request is normally evicted before its next one. The per-agent ordering costs nothing and helps at small agent counts, but the gain at 1,000–3,000 agents comes from the system messages.

### Not reordered, and why

- `thought_update` / `attitude_update` (cognition, once per agent per simulated day) and `MonthEconomyPlanBlock` (monthly): negligible volume.
- `status_summary`: off by default (`STATUS_SUMMARY_LLM=0`); the vendored prompt was left as is.
- `reflect_to_environment` (`ENVIRONMENT_REFLECTION_PROMPT`): only fires when `sense_aoi` returns information, which it does not in this example.
- The vendored `do_chat` branch for economic messages (never reached for social messages).
- `FindPersonBlock` / `MessageBlock`: reordered within the user message only (no system parameter without copying the vendored methods); 36% / 31% of their tokens are now shared, up from 11% / 2%.
- `needs_eval`: note 1 contains `{current_need}`, so the Notes block could not go to the system message without rewording; it leads the user message instead (five hot variants).
- `max_plan_steps`: the system part of the plan prompt is built once per agent with `detailed_plan_system_prompt(self.params.max_plan_steps)` instead of `${context.max_plan_steps}` (the value is fixed per run). Same rendered text.

### Pre-existing quirks seen in the renderings (left alone on purpose)

- `${context.current_step["type"]}` (dispatch prompt), `${context.plan_context["plan"]}` and `${context.current_step["intention"]}` (sleep and work time estimates) render as `Don't know`: `FormatPrompt._eval_expr` passes the bracket expression to `DotDict.get`, which is plain `dict.get`. The dispatcher therefore never sees the planned step type, and `SleepBlock`/`WorkBlock` never see the plan or action. Same before and after; worth a separate fix. *2026-11-21: measured consequence in `06_aga_review_and_call_audit.md` section 5.2. The dispatcher agrees with the planner's type in only 66–77% of calls, and one mis-route ("prepare for work" → MobilityBlock) produced 512 unrequested destination searches in `vllm_1000a_4h_nosummary`.*
- `${context.current_position}` in the plan prompt renders `Don't know` (the context field is `current_location`).
- The three `{{agent.*}}` lines render literally (`04_agent_configuration.md` finding 4); kept verbatim as required.

### Risks for behaviour

- Instructions now precede the data in every prompt instead of following it. For a weak model this can shift outputs slightly even with identical text; the fidelity run is the check.
- A few deictic words now point the wrong way because wording was frozen: dispatch rules say "the task type above" (the task is now in the user message below), the website rules say "the list above", needs-eval note 1 says "shown above" and note 3 "its value above" (the data now follows the notes). If the fidelity run shows a regression in one of these calls, rewording those words is the first thing to try — it is a one-line change per prompt and is outside this note's no-wording-change rule.
- `emotion_update` keeps 47% of its tokens outside the shared prefix because the per-agent profile sentences come first in the user message and differ per agent; the remaining static sentence ("In the following 21 words…") moved to the system message. Nothing else can move without rewriting the profile paragraph.
- `register_dispatcher_prompt` gained an optional keyword argument; existing callers are unaffected. Sub-dispatchers now receive a system message on vLLM where they had none; on PLGrid nothing changes.

### Follow-up (2026-11-08, after review)

The six references that pointed the wrong way after the move were corrected by one word each, since the system message now precedes the data: `utils/prompts.py` dispatch "task type above" → "below" (×2), initial-needs "profile above" → "below", website-selection "list above" → "below"; `utils/needs_block_custom.py` "shown above" → "below", "its value above" → "below". No other wording changed. Still pending: the 1,000 × 48 fidelity run against `logs/throughput/vllm_1000a_4h_nosummary`.

### Fidelity run result (2026-11-11)

Hit rate 0.21 → 0.78 at 1,000 agents and 0.28 → 0.83 at 3,000; step 0 halved; served tokens/s up to 18–19k in the best steps. **Behaviour did not stay the same**: +52% plans, plans fill to 6 steps far more often (472 → 1,114), 15 one-step plans (none before), `economy`-typed steps 857 → 2,095, trips −29%, agents stationary all day 150 → 346, LLM calls per agent-step in steps 1–8 0.48 → 1.27, so total input tokens rose 31% despite the cache. Details and the proposed bisection: `02_run_and_measure.md` 3.5–3.6. The one-step plans also exposed an unguarded index in `simulationengine._save` (fixed).

### Further shifts found in the same two runs (2026-11-21)

From `plan_logs.jsonl` and the run logs of `vllm_1000a_4h_nosummary` (before) and `vllm_1000a_4h_prefix` (after). No new run. Scripts: `06_scripts/diversity_baseline.py`, `06_scripts/dispatch_consistency.py`. Single runs, noise floor unknown.

| | before | after |
|---|---|---|
| Emotion word when a plan is generated, excluding each agent's first plan | Relief 18%, Satisfaction 17%, Hope 14%; 23 distinct, 3.59 bits | **Relief 92%**, Neutral 4%; 12 distinct, 0.56 bits |
| Emotion word differs from the agent's previous plan | 74.5% | 8.2% |
| Distinct plan targets (entropy) | 99 (4.64 bits) | 37 (2.26 bits) |
| New plan has the same target as the agent's previous one | 7.8% | 33.6% |
| Top-level dispatches | 8,123 | 12,075 |
| Consumption refusals (always fail, see `04` finding 12) | 890 | 1,208 |
| "Prepare for work" routed to Mobility / Economy / Other | 589 / 28 / 2 | 3 / 196 / 121 |
| Moves where a "home" answer was overridden to a searched destination | 584 | 3 |

- **The emotion channel collapsed.** "Relief" is the word in the JSON example at the end of the emotion prompt (`"word": "Relief"`) and the default value of `emotion_types`. Before the reorder the word list, the question and that example were the last thing in the prompt, after the incident; now they are the system message and the incident comes last. **[INFERRED]** The model copies the example word when the instructions come first. Not confirmed, and the direction is not obvious (the example used to be closer to the answer): prompts and responses are not logged. Cheapest test: send one emotion prompt 50 times in each layout and count the words, then change the example word and see whether the mode follows. If confirmed, the fix is one word or a placeholder in the example, with no cost to caching.
- The emotion word is an input to the plan, guidance, radius, duration and chat prompts, so a constant word is a candidate cause for the narrower plan targets and the repeated targets. Untested.
- **Part of the drop in trips is a dispatcher change, not a planner change.** Before, the dispatcher sent "prepare for work" to MobilityBlock and the keyword guard turned 512 of those into destination searches. After, it sends the same text to Economy or Other. That is up to about a third of the 1,668 fewer trips **[INFERRED]**.
- These are reasons to bisect by prompt, starting with the emotion prompt, rather than only reverting the small prompts as a group (`02_run_and_measure.md` 3.6).
