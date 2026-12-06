# 03 — Speed-up options: where the time goes, what does not need an LLM, and how to reach 100k–1M agents

Written 2026-11-06. Nothing was run on Athena and no simulation was started. Companion to `02_run_and_measure.md` (runbook and how to measure).

**Evidence tags used throughout**

| Tag | Meaning |
|---|---|
| **[CODE]** | Read in the source, with `file:line`. Paths starting `pkg/` mean `packages/agentsociety/agentsociety/`; all others are relative to `examples/internet/`. |
| **[MEASURED]** | Computed from existing logs: `logs/2026-10-10/` (100 agents, 288 steps, PLGrid Bielik-11B, complete) and `logs/throughput/2026-10-25_1928_vllm_1000a/` (1000 agents, vLLM on one A100, did not finish step 0). |
| **[BENCH]** | A few-second micro-benchmark of one library object on the local machine (6 cores, 15 GB). Not a simulation run. |
| **[DOCS]** | Current vLLM / Ray documentation, fetched through context7 on 2026-11-06. |
| **[EST]** | My estimate; the arithmetic is shown. |
| **[INFERRED]** | A conclusion I could not confirm directly. |

**State of the working tree.** While this note was being written, another change landed in the same tree: `pkg/llm/llm.py` now uses `await asyncio.sleep` in its retry back-off (uncommitted), and `hpc/athena_vllm.sbatch`, `hpc/submit_vllm.sh` and `throughput_test.py` were edited (walltime 3 h 30, `TIME=` override, default 48 steps). This note describes the tree as of 09:10 on 2026-11-06.

### Update 2026-11-21 — read this first

**A constraint now applies to everything below.** Every behavioural decision has to be made by an LLM, and reusing earlier LLM outputs (plan or policy caches, archetype sharing) is not acceptable without a diversity metric, because it works against thesis goal O1 (behaviour fidelity; Santos et al. 2026, arXiv:2606.13835). Details and evidence: `06_aga_review_and_call_audit.md`.

- Verdicts in B.2 that replace a decision with a rule, a lookup, a fitted distribution or a cache are **withdrawn**. They are kept below as a record and marked. The current list of call reductions is in the new section B.5.
- Paragraphs marked "Update 2026-11-21" were added on that date. Nothing was deleted.

**What is implemented so far** (all in the working tree, uncommitted, as checked with `git diff` on 2026-11-21):

| Change | Date | Where | Result | Recorded in |
|---|---|---|---|---|
| Template status summary (`STATUS_SUMMARY_LLM=0` by default) | 2026-11-07 | `internetagent.py:57`, `:214` | −59% calls, step 90 → 44 s at 1,000 agents | §8; `02` 3.1 |
| Non-blocking retry back-off (`await asyncio.sleep`) | 2026-11-06 | `pkg/llm/llm.py` | Oct 25 stall has not recurred | C.1; `02` §5 |
| `--concurrency 256`, then 1024 at 3,000 agents | 2026-11-06 / 11-11 | `throughput_test.py` argument | 0 retries; client-side queueing gone at 1024 | `02` 3.4–3.5 |
| `max_tokens` field in `LLMConfig`; `--max-tokens 2000` default | 2026-11-07 | `pkg/llm/llm.py`, `throughput_test.py` | 2 of 42,856 requests hit the cap | §8 |
| Dispatcher uses `response_format` json_schema on vLLM | 2026-11-06 | `pkg/agent/dispatcher.py` | Dispatch failures 71% → 0.4% | C.2 |
| Dispatcher tolerates a JSON list reply | 2026-11-11 | `pkg/agent/dispatcher.py` | One occurrence seen | `02` 3.5 |
| `--max-num-batched-tokens 16384` | 2026-11-08 | `hpc/athena_vllm.sbatch` | Effect not separable; left in | C.2; `02` 3.4 |
| Static-first prompt layout (all prompts; `emotion_update` split into system + user) | 2026-11-08, six words corrected the same day | `utils/prompts.py`, `internetagent.py`, `utils/*_custom.py`, `pkg/agent/dispatcher.py`, `pkg/cityagent/blocks/cognition_block.py` | Prefix hit rate 0.21 → 0.78 (1,000 agents), 0.28 → 0.83 (3,000). **Behaviour shifted** (+52% plans, −29% trips; plan targets 99 → 37 kinds; emotion word constant). Still in the tree; keep or bisect is undecided | `05`; `02` 3.5; `06` §8.2 |
| `_save` guard for an out-of-range plan step index | 2026-11-11 | `pkg/simulation/simulationengine.py` | Fixes the crash at step 16 of the 3,000-agent run | `02` 3.5 |
| Ray memory monitor disabled; `client_metrics.csv`; GPU sampling to `gpu-<job>.csv` | 2026-11-08 | `throughput_test.py`, `hpc/athena_vllm.sbatch` | Data from the 2026-11-11 runs on | `02` 3.4, §6 |
| Simulation as a second Slurm job (`hpc/ares_sim.sbatch`) | written by 2026-11-11 | `hpc/` | No run recorded yet | `02` 3.5 |

**Checked and still open on 2026-11-21:** HTTP 4xx errors are still retried; the httpx pool is still 100 connections per actor (`llm.py:113`); `utils/needs_block_custom.py:217-218` still sends `guided_json`, which vLLM 0.32.0 ignores; vLLM is still unpinned (`VLLM_SPEC=vllm`); the dispatcher still requires `reason`; temperature is 1 on every call except website choice; debug prints are not gated. No run exists after 2026-11-11.

**Update 2026-11-29 — next step after the 3,000-agent run:** a decision-model tier for the fixed-choice calls. First "LLM-as-Jev" on Bielik itself (one output token, sample from the option logprobs, no training). Then a smaller model trained on Bielik's answers. Plan, pitfalls and acceptance test: `07_decision_model_tier.md`.

---

## 1. Executive summary

Top five speed-ups, ranked by expected gain × ease:

1. **Replace the per-tick `status_summary()` LLM call with a template string.** It is 51% of all LLM calls, 34% of input tokens and 51% of output tokens **[MEASURED]**, and its output is never read by any prompt **[CODE]**. About ten lines in `internetagent.py`, no behavioural path affected.
2. **Fix the client-to-vLLM path before any further scale test.** Real client concurrency is 600, not 2000; deterministic HTTP 4xx errors are retried 10 times; `guided_json` no longer exists in current vLLM; the driver runs on a 6-core laptop through an SSH tunnel. These, not GPU speed, are why the 1000-agent run never finished a step.
3. **Move routing and estimation calls to CPU**: block dispatch (two levels), duration estimates, website choice, travel radius, need initialisation. About 29% of today's calls **[EST]**, and they shorten the sequential chain that sets step wall time.
4. **Give vLLM its KV cache back and make prompts cacheable.** The A100 was memory-bound at about 35 running sequences with 98–100% KV usage and 274 preemptions **[MEASURED]**. Serve the official AWQ or FP8 build, set `--max-num-seqs`, put the static 700–1,500 tokens of each prompt first (prefix-cache hit rate was 15%), cap `max_tokens`, and add replicas through `Config(llm=[...])`.
5. **For 100k and above, change the architecture**: shard agents across processes, wake only agents that have something to decide, reuse plans (policy cache / archetypes), and let only a sampled tier of agents call the LLM. Per-call tuning alone leaves 1M agents at roughly 70–100 A100s in real time **[EST]**.

Combined effect of items 1 and 3 on tokens per agent per simulated day: about 304k today → 195k → 79k **[EST]**; with cache-friendly prompts the GPU-relevant figure falls to about 43k.

On the hunch behind this note ("maybe evaluations do not need an LLM"): correct, but the evaluation calls are small. The need-satisfaction evaluation is 2.4% of calls. The metrics scripts already use no LLM at all. The large CPU-replaceable items are the status summary, the dispatchers and the time estimates.

**Update 2026-11-21 — status of the five items.**

1. Done 2026-11-07 (measured −59% calls).
2. Partly done: the back-off, the concurrency setting and the dispatcher's structured output are fixed; 4xx retries, pool size, `guided_json` in the needs evaluation and the laptop driver are open.
3. **Withdrawn as written.** Routing and estimation are decisions and stay with the LLM. What replaces it (B.5): drop the dispatcher's unused `reason` text, let the planner's step type select the block instead of asking again, and fold the emotion update into calls that already run. About 24% of calls and 30% of generated tokens **[EST]**, against the 29% of calls estimated here.
4. Static-first prompts are implemented (hit rate 0.78–0.83) but changed behaviour; `--max-num-seqs` was measured and left alone; `max_tokens` cap done; quantised weights and replicas not started.
5. **Plan reuse, policy caches and archetypes are not pursued** (conflict with O1). Sharding, event-driven wake-up and the two-tier idea are untouched by the constraint in mechanism, but a Tier B generator fitted on Tier A traces is reuse by another name and would need the same diversity evidence.

The token figures in the paragraph above (195k → 79k → 43k) assumed item 3 as written; see the note under F.1.

---

## 2. Section A — Where does time go today?

### A.1 Process layout

- **All agents live in one Python process on one asyncio event loop [CODE].** The engine builds every agent in-process (`pkg/simulation/simulationengine.py:868-909`) and runs a step as one `asyncio.gather` over all agents (`:1546-1547`). There are no agent groups or agent actors in this vendored version (1.5.6, `packages/agentsociety/pyproject.toml:7`).
- **Ray is used only for the LLM client [CODE].** `LLMActor` is the only `@ray.remote` class (`pkg/llm/llm.py:95`); there are `min(cpu_count, 8)` of them (`:266`, `:315`), which is 6 on the local machine (`run_meta.json`: `client_cpu_count: 6`).
- **The city simulator is a separate Go process** (`agentsociety-sim-oss`, started with `Popen`, `pkg/environment/environment.py:647`) reached over gRPC.
- **The LLM half and the CPU half are on different machines.** vLLM runs on Athena; the driver runs locally and reaches it through `hpc/tunnel.sh`.

### A.2 What one simulated step does

One step is 5 simulated minutes (`internet.py:111`); 288 steps make a day.

1. **Message wave** (`simulationengine.py:1544` → `_message_dispatch`, `:1358-1417`). Agents with queued chat messages run `do_chat`. Different agents run concurrently; one agent's inbox is processed serially (`:1387-1391`).
2. **Main wave** (`:1546-1547`). Every agent runs `run()` (`pkg/agent/agent_base.py:445-466`): `before_forward` → `forward` → `status_summary`.
3. **Save and advance** (`:1586-1680`): sqlite writes, then 300 sequential simulator ticks (`environment.py:695-699`).

**Within one agent every LLM call is sequential [CODE].** Each `atext_request` is awaited inline; there is no `gather` anywhere in the agent or block code. **Across agents calls are concurrent**, bounded by `Semaphore(concurrency)` (`llm.py:281-283`, `:416`) and by the HTTP pools (section C.1).

### A.3 Measured totals (100 agents, full day, PLGrid)

| Quantity | Value | Source |
|---|---|---|
| LLM requests | 56,322 | last `LLM request count` line in `run.log` |
| Requests per agent per day / per step | 563 / 1.96 | derived |
| Input / output tokens | 27.18 M / 3.18 M | `steps.csv` |
| Tokens per agent per day | 272k in, 31.8k out | derived (÷100) |
| Tokens per request | 483 in, 56.5 out | derived |
| Wall time | 4.51 h (5.3× faster than real time) | `steps.csv` |
| Step wall time | min 27 s, median 45 s, max 264 s | `steps.csv` |
| Throughput seen by the simulation | 1,872 tok/s total, 196 output tok/s | derived |
| Agent-steps containing exactly one LLM call | 82.6% (23,791 of 28,800) | `agents.csv`, rows with input < 420 tokens |

Two readings of this table:

- **Most ticks do nothing but describe themselves.** In 82.6% of agent-steps the only call is one of about 321 input and 57 output tokens. That is `status_summary()`.
- **At 100 agents the step time is latency-bound, not throughput-bound [INFERRED].** A step lasts as long as the longest sequential chain in any one agent. An agent that starts a new plan chains 10–12 calls (next table), and 27–45 s is what 10–12 calls of 2.5–4 s give.

### A.4 Inventory of LLM calls

Counts are for 100 agents over one day. "M" counts come from `run.log` / `plan_logs.jsonl`; "E" counts are derived from them. Token sizes marked E come from template length at 4.4 characters per token, a ratio calibrated on the two call types whose tokens are measured (rows 1 and 5+6).

| # | Call | Where | Fires | Count | Tokens in / out |
|---|---|---|---|---|---|
| 1 | Status summary | `pkg/cityagent/societyagent.py:234-299`, called from `agent_base.py:463` | every agent, every tick, unconditionally | 28,800 (M) | 321 / 57 (M) |
| 2 | Top-level block dispatch (forced tool call) | `pkg/agent/dispatcher.py:121-125`, from `societyagent.py:692` | each time a plan step starts | 4,917 (M) | ~330 / ~40 (E) |
| 3 | Sub-block dispatch (same mechanism) | `other_block.py:232`, `economy_block.py:367`, `social_block.py:490` | each Other / Economy / Social step | ~4,370 (E: 2,245 + 1,207 + 916) | ~100 / ~40 (E) |
| 4 | Duration estimate | `utils/other_block_custom.py:75`; `other_block.py:81` (sleep); `economy_block.py:109` (work); `social_block.py:120` | after row 3 | ~3,500 (E) | ~300 / ~8 (E) |
| 5 | Emotion update on a received message | `internetagent.py:758` → `cognition_block.py:391` | every chat message received | 2,099 (M) | rows 5+6 together: 1,849 / 114 per message (M) |
| 6 | Chat reply decision | `internetagent.py:806-812` | every chat message received | 2,099 (M) | see row 5 |
| 7 | Website selection | `internetagent.py:550-554` (`max_tokens=50`) | plan step with `device_usage` | 2,743 (M) | ~200 / ~8 (E) |
| 8 | Guidance selection | `pkg/cityagent/blocks/plan_block.py:203` | once per new plan | ~1,400 (E) | ~450 / ~110 (E) |
| 9 | Detailed plan | `plan_block.py:243` with `utils/prompts.py:51-180` | once per new plan | ~1,400 (E) | ~2,000 / ~200 (E) |
| 10 | Need-satisfaction evaluation | `utils/needs_block_custom.py:198-202` | plan completed or interrupted | 1,324 (M: 1,295 + 29 retries) | ~600 / ~45 (E) |
| 11 | Emotion update on plan completion | `societyagent.py:478`, `:507` | plan completed or failed | ~1,295 (E) | ~600 / ~65 (E) |
| 12 | Place selection: category, sub-category, radius | `pkg/cityagent/blocks/mobility_block.py:205`, `:226`, `:238` | every mobility step, three calls in sequence | 1,620 (M: 540 × 3) | ~150–250 / ~10 (E) |
| 13 | Place analysis (home / work / other) | `utils/mobility_block_custom.py:133-136` | every mobility step | 540 (M) | ~300 / ~10 (E) |
| 14 | Message generation, find person | `social_block.py:385`, `:243` | plan-driven sends | 428 sends (M) | ~500 / ~40 (E) |
| 15 | Step-0 one-offs: need initialisation; monthly economy plan and a 20-item mental-health questionnaire | `needs_block.py:200`; `economy_block.py:500`, `:589` (triggered from `:349-354`) | first tick of each agent | ~300 (E) | step 0 used 502k input tokens against a typical ~95k (M) |
| 16 | Environment reflection | `societyagent.py:379-387` | only when an AOI message is registered | 0 here (`environment.py:252-264` returns "") | — |
| 17 | Daily thought and attitude update | `cognition_block.py:304-315` | on day change | 0 in a one-day run | — |

Cross-check: the rows sum to about 57,300 calls against 56,322 measured, and to about 23 M input tokens against 27.2 M measured. About 15% of input tokens are not attributed (plan text and device text embedded in prompts make the E sizes low).

Shares of calls: status summary 51%; the two dispatch levels 16.5%; chat 7.5%; duration estimates 6%; plan generation 5%; website 4.9%; mobility 3.8%; need evaluation 2.4%; emotion on plan completion 2.3%.

Three side observations from reading the prompts:

- **The dispatcher is told to copy the plan's step type, and disagrees 23% of the time [MEASURED].** Of 4,917 dispatches, 3,766 matched the step's `type`; the largest mismatch is 698 `other` steps sent to `EconomyBlock`. `utils/prompts.py:20-22` says "Planning already classified this step — don't second-guess it".
- **Three placeholders in the plan prompt are probably never filled [INFERRED from code].** `{{agent.interests}}`, `{{agent.known_websites}}` and `{{agent.is_browsing_internet}}` (`utils/prompts.py:73-75`) use doubled braces, which `str.format` (`pkg/agent/prompt.py:183`) turns into the literal text `{agent.interests}`. Prompts are not logged, so I could not confirm it from a run.
- **The dispatcher schema requires a free-text `reason`** (`dispatcher.py:92-97`) that is only written to a debug log (`:136-151`). It is most of the output tokens of rows 2 and 3.

**Update 2026-11-21 — the inventory after the status-summary change, from the 1,000-agent runs.** Full tables, method and scripts: `06_aga_review_and_call_audit.md` sections 3–6.

- **Idle agents make no call.** With the status summary templated, 17.0% of agent-steps contain any LLM call in `vllm_1000a_4h_nosummary` (25.3% in `vllm_1000a_4h_prefix`). A sleeping or moving agent returns from `check_and_update_step` before any call. Active agent-steps average about 5 calls.
- **Call mix, `vllm_1000a_4h_nosummary` (42,856 calls) [MEASURED, types inferred from token sizes and call order]:**

| Call (row above) | Calls | % calls | % input tokens | % output tokens |
|---|---:|---:|---:|---:|
| Short answers: website, place category ×2, radius, place analysis (7, 12, 13) | 15,164 | 35.4 | 19.4 | 6.9 |
| Top-level dispatch (2) | 8,126 | 19.0 | 19.9 | 19.7 |
| Sub-dispatch (3) | 5,916 | 13.8 | 4.5 | 14.0 |
| Duration estimate (4) | 3,305 | 7.7 | 6.0 | 1.2 |
| Detailed plan (9) | 2,340 | 5.5 | 27.0 | 29.7 |
| Guidance (8) | 2,339 | 5.5 | 4.6 | 13.1 |
| Need-satisfaction evaluation (10) | 1,338 | 3.1 | 4.8 | 5.1 |
| Emotion update, message + plan completion (5, 11) | ~2,075 | ~4.8 | ~5 | ~5 |
| Initial needs (15) | 1,001 | 2.3 | 2.0 | 3.1 |
| Chat reply (6) | 787 | 1.8 | 5.4 | 1.5 |

- **Latency is set by output tokens**: about 155 ms per generated token. The detailed plan is 38.5% of summed latency, the top-level dispatch 19.5%.
- **Row 15 is wrong about the economy calls.** The monthly economy plan raises `list index out of range` at `economy_block.py:443` for every agent in every run (there are no bank or firm agents), before its LLM call. Neither it nor the questionnaire ever runs. The only step-0 one-off is need initialisation.
- **Consequence of that crash: no agent can shop.** The consumption budget stays at its default 0, so `ConsumptionBlock` refuses every time. 712 of 792 failed steps in the day run, 890 of 951 in `nosummary`, 1,208 of 1,799 in `prefix` (`06` section 5.4).
- **Why the dispatcher disagrees with the plan** (first side observation above): the prompt's `${context.current_step["type"]}` renders as `Don't know` (`pkg/agent/prompt.py:101-104`), so the dispatcher never sees the type it is told to copy. Agreement is 76.6% in the day run, 66.3% and 68.6% in the two 1,000-agent runs. For intentions seen at least five times, 92–95% of calls give the same block for the same text; the rest is sampling noise ("cook the meal": Economy 89, Other 95).
- **The `reason` field** (third side observation) is about 682k of 2.44 M output tokens: 28% of everything generated.

### A.5 CPU-side costs

| Cost | Where | Size |
|---|---|---|
| Two in-memory Qdrant stores per agent | `pkg/vectorstore/vectorstore.py:38`, one each for status and stream memory (`pkg/memory/memory.py:37`, `:315`) | 1.3 MB and 12 ms per agent to create **[BENCH]** |
| BM25 embed + upsert on every `stream.add`, synchronous on the event loop | `memory.py:352-359`, `vectorstore.py:78`, `:105` | 176 µs per call **[BENCH]**. The store is searched only by surveys, interviews and the day-change thought and attitude updates (`pkg/agent/agent.py:228-229`, `:359-360`; `cognition_block.py:136`, `:218`), none of which run in a one-day simulation **[CODE]** |
| `deepcopy` under a lock on every `status.get` | `memory.py:139` | 34 µs for a plan-sized dict **[BENCH]**; about 25 get/update calls per idle agent tick **[EST]** |
| One `GetPerson` gRPC per agent per tick, then one status update per motion field | `internetagent.py:373-380` | not measured |
| One Ray actor round trip per LLM call (pickles the config and the dialog) and a new `AsyncOpenAI` object per call | `llm.py:417-432`, `:175-180` | not measured |
| sqlite: one transaction per thought and per chat message under a global lock; one multi-row INSERT of all agent statuses per step | `pkg/agent/agent.py:447`, `:487-490`; `pkg/storage/database.py:679-709`, `:713-743` | `sqlite.db` is 72 MB today |
| Custom JSONL logs: open, append, close per event under a thread lock | `utils/device_logger.py:73-75`, `:127-129`; `utils/plan_logger.py:117-118`; `utils/antennas.py:159-160`, `:241-242` | 13,489 events per 100-agent day **[MEASURED]** |
| `print()` debug lines | throughout `internetagent.py` and `utils/*_custom.py` | 30,040 lines in `run.log` per 100-agent day **[MEASURED]** |
| 300 sequential simulator tick RPCs per step | `environment.py:695-699` | not measured |

I could not split step wall time into LLM wait and CPU work from the existing logs: `agent_time_log` is returned by the engine but not recorded. At 100 agents the CPU share is small **[INFERRED]** (27–264 s steps against roughly 0.1 s of estimated Python work). It becomes the limit at 10k and above (section D).

---

## 3. Section B — What does not need an LLM?

### B.1 Evaluation and metrics code

- **No metrics script calls an LLM [CODE].** `metrics/collect.py`, `compare_runs.py`, `traffic_analysis.py`, `mobility_analysis.py`, `activity_analysis.py`, `guardrail_analysis.py` and `throughput_report.py` use only csv, json, numpy and matplotlib.
- **`metrics/evaluation_methods_research.md` does not propose LLM-based evaluation.** Its recipe is statistical: JSD, Wasserstein, KS, MMD, classifier two-sample tests, TSTR, unicity curves. It quotes a review calling LLM-as-judge "self-evidently problematic" (line 444) and says only predictive-fidelity and distributional-trace evaluations give hard numbers (lines 403-408).
- **The only model-based pieces it mentions run on CPU**: a small classifier for C2ST, and a text-embedding model for the Vendi score on chat content.

So evaluation in the metrics sense is already CPU-only and should stay that way. The LLM "evaluations" are inside the simulation loop, rows 10 and 4 above.

### B.2 Classification of every in-loop LLM call

> **Update 2026-11-21.** This table is the 2026-11-06 analysis and is kept as a record. Under the constraint at the top of this note, every verdict that replaces a decision is withdrawn: "Rule" (rows 2, 3, 10, 13), "Sampled distribution" (4, 7, 15), "Lookup" (12c), "Cache / embedding" (12a, 12b), and the "cache, share" part of rows 8–9. Still valid: status summary removed (done), emotion merged into the reply decision (row 5), guidance and plan as LLM calls, message generation. The current verdicts are in B.5.

| Call (row in A.4) | Verdict | Replacement | Fidelity risk | How to verify |
|---|---|---|---|---|
| Status summary (1) | **Remove** | f-string from the same fields, or skip; override `status_summary()` in `InternetAgent` | None for behaviour: the text is written to memory (`societyagent.py:299`) and read only by the sqlite status writer (`simulationengine.py:1454`, `:1470`). The web UI's status line becomes templated | Confirm `cmp_summary.csv` differences sit inside run-to-run spread |
| Top-level dispatch (2) | **Rule** | `type → block` lookup; optional keyword override for `other` steps that are really work | Medium: changes 23% of routes, mostly `other → EconomyBlock` (698). The prompt already asks for the lookup | Offline first: replay the 4,917 logged `(type, intention) → block` lines. Then activity-by-hour and block mix in `compare_runs.py` |
| Sub-block dispatch (3) | **Rule** | Other: keyword "sleep" → `SleepBlock`. Economy: work vs shopping keywords. Social: always `MessageBlock` (it already finds a target itself, `utils/social_block_custom.py:33-39`) | Low to medium | Sleep-by-hour plot; work-hours distribution |
| Duration estimates (4) | **Sampled distribution** | Empirical table keyed by normalised intention and hour of day, built from `consumed_time` in `plan_logs.jsonl`; sample with jitter | Low. The LLM is weak here already; the vendored fallback is `random.randint(1, 180)` | Plan-duration and plans-per-agent distributions; sleep-by-hour |
| Emotion update on each message (5) | **Less often / merge** | Fold into the reply decision (one JSON with both), or update once per conversation instead of per message | Medium: emotion feeds plan, radius and chat prompts | Distribution of `emotion_types` in `plan_logs.jsonl` and position logs |
| Chat reply decision (6) | **Must stay LLM**; rule pre-filter possible | Regex or near-duplicate check for farewells and pure acknowledgements before calling the model | Conflicts with the stated policy in `internetagent.py:37-41` ("every received message gets a real decision"; "don't re-add silent drops"). Needs your decision, not a default | Chat-by-hour; received/sent ratio (4.9× today); turns per conversation |
| Website selection (7) | **Sampled distribution**, or constrained choice | Weighted sample over the same 15 candidates (interest score × category match × popularity); or keep the LLM with a choice constraint | Low. Site popularity becomes an explicit, calibratable distribution | Top-websites plot; per-category JSD |
| Guidance + detailed plan (8, 9) | **Must stay LLM**; merge, cache, share | One call instead of two; reuse an agent's own earlier plan for the same (need, hour bucket, place); share across similar agents (section E) | Caching: medium to high (homogenisation) | Plan-target mix, trips per agent, between-agent variance of per-agent statistics |
| Need-satisfaction evaluation (10) | **Rule** | Formula: gain in the addressed need = f(minutes actually spent ÷ typical minutes for that need). The prompt already states this rule and the constants (`needs_block_custom.py:118-128`) | Medium: it drives which need fires next. It also gives direct control over the parked sleep problem (energy decay and sleep gain) | `satisfaction_before/after` in `plan_logs.jsonl`; plan-target mix; sleep-by-hour |
| Emotion update on plan completion (11) | **Less often / small model** | Keep, or use a small model; it is a seven-field classification | Low to medium | As row 5 |
| Travel radius (12c) | **Lookup** | Table from emotion word to radius, or a fitted trip-length distribution | Low; trip length is a metric the evaluation note says these simulators get wrong anyway | Trip-distance plot |
| POI category and sub-category (12a, 12b) | **Cache / embedding** | Cache by intention text; nearest-neighbour over category names with a small embedding model; or one constrained-choice call instead of two | Medium. 47 of 540 already fell back to a random category | Movement-purpose plot; POI category mix |
| Place analysis (13) | **Rule** | Keyword rules; `utils/mobility_block_custom.py:107-113` already has the keyword lists | Low | Share of trips to home / work / other |
| Message generation (14) | **Must stay LLM** | — | — | — |
| Need initialisation (15) | **Sampled distribution** | Sample by hour and profile bucket | Low; overwritten within hours by decay | Satisfaction values at step 1 |
| Monthly economy plan and questionnaire (15) | **Remove or sample** | Not relevant to network traffic; sample propensities, skip the questionnaire | Low for this study | Work and consumption steps unchanged |

### B.3 What the replacements add up to

Per 100 agents per day **[EST]**, built from the A.4 counts:

| Stage | Calls | Input tokens | Output tokens |
|---|---|---|---|
| Today (measured) | 56.3k | 27.2 M | 3.18 M |
| After removing the status summary | 27.5k | 17.9 M | 1.55 M |
| After also moving rows 2, 3, 4, 7, 10, 12, 13, 15 to CPU and merging row 5 into row 6 | ~6.6k | ~7.3 M | ~0.64 M |

That is 563 → 66 calls per agent per day. The remaining calls are plan generation (28 per agent-day), chat decisions (21), plan-completion emotion (13) and message generation (4).

**Update 2026-11-21.** The third row of the table is no longer the target: it moved decisions to CPU. Under the constraint the reachable figure is the second row less the B.5 changes: about 27.5k → 19k calls per 100 agents per day (−4,917 top-level dispatches, −3,394 emotion calls, both counted in the day run), with about 30% fewer generated tokens **[EST, from the output shares measured at 1,000 agents]**.

### B.4 How to verify without fooling yourself

- **Establish the noise floor first.** The simulation is not seeded and runs at temperature 1 (`llm.py:121`). Run the unchanged baseline two or three times at 100 agents and record the spread of every row of `cmp_summary.csv`. A replacement is acceptable when its difference from baseline is inside that spread, or moves toward real data.
- **Replay offline before running.** The logs already hold input/output pairs for the dispatcher (4,917 per run), place analysis (540) and step durations (about 5,000 steps in `plan_logs.jsonl`). A rule or table can be scored against them in seconds.
- **One change per run**, compared with `metrics/compare_runs.py BEFORE AFTER --labels … --agents 100 --out DIR`.
- **Watch between-agent variance, not only means.** The evaluation note lists flattening and homogeneity as the main failure of LLM populations; caching and sharing make it worse.
- **The target is real data, not the current LLM behaviour.** The evaluation note cites an independent study finding AgentSociety-style simulators wrong on trip lengths, dwell times and transitions. A fitted distribution for durations, radius and site popularity can be more realistic than the model's guess, and it is tunable.

**Update 2026-11-21.**

- The last bullet no longer applies: fitted distributions in place of the model's decisions are ruled out by the constraint.
- **The noise floor has still not been measured.** No two runs of the same configuration exist at 1,000 agents.
- **A diversity baseline now exists** and goes next to `compare_runs.py` for every change (`06_aga_review_and_call_audit.md` section 8.2, script `06_scripts/diversity_baseline.py`). Values for `nosummary` → `prefix`: distinct plan targets 99 → 37 (entropy 4.64 → 2.26 bits); a new plan repeats the agent's previous target 7.8% → 33.6%; emotion-word entropy at plan time 3.59 → 0.56 bits; plans at the 6-step maximum 35% → 55%. Distinct step intentions (33% → 30% of all) and distinct whole plans (91% → 93%) barely move, so those two alone would have missed the change.
- Offline replay stays useful as a measurement (how consistent is a call given its input), not as a way to score a rule.

### B.5 Revised verdicts under the constraint (added 2026-11-21)

Counts are from `vllm_1000a_4h_nosummary` (1,000 agents, 4 simulated hours, 42,856 calls). Evidence for each row: `06_aga_review_and_call_audit.md`. **None of this is implemented.**

| Call | Calls | Is it a decision? | Verdict | Saves | Risk to behaviour |
|---|---:|---|---|---|---|
| Dispatcher `reason` text (both levels) | 14,042 | No. Written to a debug log only | **Drop the field** from the schema | ~28% of generated tokens; no calls | Should be none: `block_name` is generated first. Check on raw responses |
| Top-level dispatch | 8,123 | A repeat. The planner already typed the step, and the dispatcher cannot see that type because of the `Don't know` rendering | **Let the planner's `type` select the block** (B2), or at least fix the rendering so the dispatcher sees it (B1) | B2: 19% of calls, 20% of input tokens, one chain link | Changes 23–34% of routes; removes the unrequested destination searches caused by mis-routes (512 in this run) |
| Emotion update on plan completion | 1,338 | Yes | **Merge**: ask for the emotion fields in the needs-evaluation call that follows | 3.1% of calls, one chain link | Prompt change; watch the emotion word |
| Emotion update on a received message | 737 | Yes | **Merge**: emotion fields first in the chat-reply JSON | 1.7% of calls here; 2,099 calls on the 100-agent day | Prompt change; watch reply rate |
| Sub-dispatch | 5,916 | Yes (sleep vs other, work vs shop) | Keep for now. Later: have the planner name the sub-block | up to 14% of calls | Larger plan-prompt change |
| Duration estimate | 3,305 | Yes | Keep (9 output tokens) | — | — |
| Website, place category ×2, radius, place analysis | 15,164 | Yes | Keep. Constrained-choice output (C.4) is fine: it limits the format, not the choice | Fewer fallbacks | None |
| Need-satisfaction evaluation | 1,338 | Yes | Keep; replace the ignored `guided_json` with an enforced schema | Fewer retries | None |
| Guidance, detailed plan | 2,339 + 2,340 | Yes | Keep. No cache, no sharing. Merging the two into one call is allowed but is a large prompt change | −1 call per plan | Medium |
| Chat reply, message generation | 787 | Yes | Keep | — | — |
| Consumption step | 890 refusals | A defect | Repair the budget (the monthly plan crashes; no agent can shop) | No calls | Intended behaviour change |

Together (drop `reason`, B2, both emotion merges): about 24% of calls, about a quarter of input tokens, about 30% of generated tokens **[EST]**, and the plan-boundary chain goes from 8 sequential calls to 6. Test order and acceptance: one change per run, compared with `compare_runs.py` and the diversity baseline against the noise floor.

---

## 4. Section C — Speeding up the LLM half

### C.1 Client side (fix first)

| Issue | Evidence | Fix |
|---|---|---|
| Blocking back-off in an async actor | `time.sleep` at `llm.py:220, 231, 241, 251` until today; now `await asyncio.sleep` in the working tree **[CODE]**. Ray runs all methods of an async actor on one event loop **[DOCS]**, so each sleeping retry froze one sixth of all LLM traffic | Done, uncommitted |
| Deterministic errors retried 10 times | `OpenAIError` covers HTTP 400 (`llm.py:223-233`); expected back-off is 0.5 × (2⁹ − 1) ≈ 255 s per failing call | Do not retry 4xx; fail fast and count a guardrail |
| Concurrency is 600, not 2000 | httpx `max_connections=100` per actor (`llm.py:109-111`) × 6 actors. Server-side running + waiting plateaued at exactly 600 **[MEASURED]** | Size the pool to the semaphore, or better, lower the semaphore to what the server can run (C.2) |
| The timeout in `LLMConfig` is probably not the one enforced | `LLMConfig.timeout` ≤ 60 (`llm.py:35`, `:81`), but each request passes `timeout=300` (`:126`, `:194`) **[CODE]**; which wins was not checked at runtime | Pass one explicit value |
| No `max_tokens` on any call except website selection | `llm.py:122` default `None`; p99 output of an agent-step was 809 tokens, max 2,847 **[MEASURED]** | Cap per call type (for example 16 for durations, 64 for dispatch, 120 for chat, 500 for plans) |
| Temperature 1 on classification-type calls | `llm.py:121` | 0–0.3 for dispatch, place and duration calls; keep 1 for plans and chat |
| Chain depth sets step time | A.3 | Run independent calls together: radius alongside category selection; status alongside `forward`; merge guidance + plan, and emotion + chat decision |
| Driver on a laptop behind an SSH tunnel | `hpc/tunnel.sh`; 6 cores, 15 GB | Run the driver inside the GPU job on Athena (16 cores and 128 GB per GPU are allocated; Athena's docs say it is for GPU jobs only, so a separate CPU-only job is not an option there) |

**Status 2026-11-21.** Done: back-off (2026-11-06); `max_tokens` as a global cap of 2,000 (2026-11-07), not per call type; driver-next-to-GPU prepared as `hpc/ares_sim.sbatch` but not yet run. Open: 4xx retries, pool size (`llm.py:113`, still 100), the timeout question, temperature. Temperature on dispatch, place and duration calls should stay as it is until the diversity baseline says otherwise: lowering it reduces variety in decisions. "Merge guidance + plan, and emotion + chat decision" stands (B.5).

**Why the 1000-agent run stalled [INFERRED].** The server drained its queue after 11 minutes and sat idle for 37 more while the client was still alive. Two things point at the dispatcher calls: the comment in `hpc/athena_vllm.sbatch:61-64` says vLLM rejected forced tool calls with HTTP 400 until a parser flag was set, and when I first listed the file its modification time was 20:16 on 2026-10-25, one minute before that run's `finished_at`. If every dispatch call returned 400, each was retried with blocking sleeps: 1000 calls × 255 s ÷ 6 actors ≈ 11.8 h. The console output was not saved, so this is unconfirmed.

### C.2 vLLM flags in `hpc/athena_vllm.sbatch`, checked against current docs

| Flag / setting | Now | Assessment |
|---|---|---|
| vLLM version | unpinned (`VLLM_SPEC=vllm`, line 18) | **Pin it.** Request fields change between releases (next row) |
| `guided_json` in `extra_body` | used by `utils/needs_block_custom.py:201` | **Removed in vLLM v0.12.0 [DOCS].** Use `extra_body={"structured_outputs": {"json": schema}}` or `response_format={"type": "json_schema", …}`. I did not check whether a current server ignores or rejects the old field; test with one `curl`. The 29 `satisfaction_eval_retry` firings on PLGrid show the schema was not enforced there either |
| `--max-num-seqs` | not set (256) | **Leave it.** Measured 2026-11-06/07: throughput is flat from ~100 running up to 256 and peaks at ~10k tok/s there; preemptions (245 of 380 in a 48-step run) are confined to step 0, ~3% of a simulated day. Lowering it would slow the other 97% for nothing. Freeing memory (INT8 row) is the right fix for step 0 |
| Model precision | BF16, 11.17 B parameters ≈ 22 GB of weights | **The main memory problem, and now also the compute ceiling.** The server reports a KV cache of 77,296 tokens **[MEASURED, job 3514197 log]**; estimate was 66–75k: 50 layers × 8 KV heads × 128 dims × 2 (K and V) × 2 bytes = 205 kB per token. That matches the observed ~35 sequences of ~2k tokens. SpeakLeash publish official `-awq` (4-bit) and `-FP8-Dynamic` builds; on Ampere cards FP8 runs weight-only through Marlin **[DOCS]**. Either roughly doubles KV space. On Ampere, AWQ/FP8-via-Marlin are weight-only and give more concurrent sequences, not faster prefill. **INT8 W8A8 (llm-compressor) is the one that also speeds prefill** on A100: INT8 tensor cores run at 2× the BF16 rate, and our traffic is ~8 prompt tokens per generated token, i.e. prefill-bound. Needs a calibrated quantisation of Bielik (no official W8A8 build seen) and one behaviour comparison run **[DOCS for support; speed-up is an estimate, 1.3–1.5×]** |
| `--gpu-memory-utilization 0.92` | set | Equal to the documented default. 0.95 is reasonable on a dedicated card |
| `--enable-prefix-caching` | set | Harmless; I believe it is already the default in current versions but did not confirm it. The real issue is prompt layout (C.3) |
| `--max-num-batched-tokens` | **16384 from 2026-11-08** (`MAX_BATCHED_TOKENS=` to override) | Current docs say the default budget is 2048 and recommend >8192 for throughput; an older note in the source said large values hurt on A100, so this is a benchmark, not a given. The startup log did not print the effective default, so the sbatch now sets it explicitly and echoes it. Test: 3,000 agents × 24 steps; if the server peak stays at ~10k tok/s the flag did nothing (`02_run_and_measure.md` 3.4) |
| `--enable-auto-tool-choice --tool-call-parser hermes` | set | Needed to avoid HTTP 400 on forced tool calls. **Tested live 2026-11-06: a forced named tool call is NOT schema-constrained on this server**, and Bielik's template never shows the model the tool, so it invented block names (71% of dispatches failed). Fixed in `agent/dispatcher.py`: on vLLM the dispatcher asks for the same arguments via `response_format` json_schema with the block list in the prompt (0.4% failures). `extra_body={"guided_json": …}` is silently ignored by vLLM 0.32.0; `extra_body={"structured_outputs": {"json": …}}` and `response_format` json_schema are enforced |
| `--api-server-count` | not set | One API process tokenises every request. Worth 2–4 once request rates pass a few hundred per second **[DOCS]** |
| `--max-model-len 8192` | set | Fine; the largest single agent-step used 7,740 input tokens across several calls |
| `--gres=gpu:1`, 3 h 30 walltime | set | One GPU. The partition allows 48 h; a 100-agent day took 4.5 h on PLGrid |

### C.3 Prefix caching and prompt layout

- **Measured hit rate: 14.8% of prompt tokens on the failed Oct 25 run; 21–24% on the completed 1,000-agent runs of 2026-11-06/07.** Still low: cached tokens cost almost no compute, so this is the cheapest way past the ~10k tok/s BF16 ceiling (C.6).
- **Cause [CODE]:** every prompt is one user message with the per-agent, per-tick fields at the top and the long static text after them. vLLM hashes KV blocks by their full token prefix **[DOCS]**, so the first variable field ends all reuse.
  - Plan prompt: variables at `utils/prompts.py:54-82`, then about 1,470 static tokens (`:86-180`).
  - Chat prompt: variables at `:220-234`, then about 710 static tokens of rules and examples (`:236-283`).
  - Dispatch prompt: the intention at `:4-5`, then static rules.
- **Fix:** static text first (a system message; `FormatPrompt` already supports one, `pkg/agent/prompt.py:214-217`), then the stable per-agent profile, then the volatile fields last.
- **Two gains:** less prefill compute, and less KV memory, because sequences that share a cached prefix share those blocks.
- **Expected:** about 74% of plan-prompt tokens and 53% of chat-prompt tokens become cacheable **[EST]**.

### C.4 Structured output, to cut retries and output tokens

- **Enumerations** (block name, place type, POI category, website): `structured_outputs: {"choice": [...]}` returns a few tokens and cannot fail to parse. Today: 47 random-category fallbacks and 5 website fallbacks per 100-agent day **[MEASURED]**.
- **Dispatcher:** drop `reason` from the schema (A.4). Measured 2026-11-21: `reason` is about 28% of all generated tokens (B.5). Not done yet.
- **Plans:** a JSON schema with `type` as an enum of the four step types removes the plan-parse fallbacks and the `work`-typed steps seen in the dispatch log.

### C.5 Model choice and replicas

- **Per-call model tiers.** Classification-sized calls do not need 11 B parameters. SpeakLeash also publish `Bielik-Minitron-7B-v3.0`, `Bielik-4.5B-v3.0` and `Bielik-1.5B-v3.0` (all Apache 2.0). The 4.5B and 1.5B are tagged Polish-only, and the prompts here are English, so test before relying on them. `LLM` has no per-call model selection today: it round-robins every request over all configs (`llm.py:409`).
- **Replicas need no load balancer.** `Config(llm=[…])` takes a list (`internet.py:63`) and the client already rotates over it. Either one `vllm serve` per GPU on its own port, or `--data-parallel-size N` behind one port; `--max-num-seqs` applies per replica **[DOCS]**.
- **Make routing sticky per agent.** Round-robin by request index sends the same agent's prompts to different replicas and loses its cached prefix. Route by `agent_id % n_replicas`.
- **Published single-A100-40GB figures for 12–14B models are 400–620 output tok/s at 50 concurrent requests; 7–8B models reach about 2,100–2,200** (third-party benchmark, section E.3). The measured 600 output tok/s here is in line with that class.

### C.6 Measured GPU ceiling and the order of levers (added 2026-11-07)

From the three completed 1,000-agent runs (`02_run_and_measure.md` section 3):

- One A100 40 GB serves Bielik-11B BF16 at **~10k tok/s (≈8,700 prompt + 1,350 generation) when 160–256 requests are running**. Averages over a run are lower (6.2–6.7k) only because the simulation does not keep that many requests in flight: a step ends when its longest serial chain (4 calls median, 18 worst) ends, and 28–48% of step time has fewer than 32 requests in flight.
- Roofline **[EST]**: 22 GFLOP/token × 14k tok/s = the A100's 312 BF16 TFLOPS. Observed computed tokens (peak minus prefix-cache hits) ≈ 8k/s ≈ 55–60% of that, so ~10k is near the practical BF16 limit for this model on this card. More concurrency will not raise it.
- Order of levers, by cost:

| Lever | What it buys | Status |
|---|---|---|
| More agents per GPU (2,000–3,000) | Fills the idle tail: average → peak, ~1.6× | Next test. *2026-11-21: run twice at 3,000 agents (2026-11-08, 2026-11-11); neither finished, for client-side reasons (laptop memory, `_save` crash, now fixed). See `02` 3.4–3.5* |
| `--max-num-batched-tokens 16384` | Possibly higher prefill peak; may be nothing | In the sbatch, untested. *2026-11-21: in use since 2026-11-08; effect not separable from other changes* |
| Static-first prompts (C.3) | Prefix hits 21–24% → 60%+ **[EST]**; cached tokens are nearly free | Not started. *2026-11-21: **implemented 2026-11-08**, measured 2026-11-11: hit rate 0.78 at 1,000 agents and 0.83 at 3,000, server peak 18–19k tok/s. Behaviour shifted, so input tokens rose 31%. Keep-or-bisect undecided (`05`, `02` 3.5–3.6)* |
| INT8 W8A8 Bielik | ~1.3–1.5× prefill **[EST]**, halves weights → ~2× KV space, removes step-0 preemptions | Needs a quantised checkpoint + one fidelity run |
| Fewer input tokens per call (B, C.4) | Lower GPU-hours per agent-day, not higher tok/s | Partly done (status summary). *2026-11-21: next candidates in B.5* |
| Fewer generated tokens (*added 2026-11-21*) | Latency is ~155 ms per output token, and an agent's chain is sequential, so this shortens steps directly. Dropping `reason` removes ~28% of generated tokens | Not started |
| H100 (Helios) | 2–3× per GPU, FP8 supported | Different machine and queue |

- Measured cost after the status-summary change: **~5–6 A100-hours per 1,000 agent-days** (was projected at 17 from PLGrid numbers); ~3.5 if the card is kept at its peak.

---

## 5. Section D — Speeding up and scaling the CPU half

### D.1 Cheap changes

- **Skip agents with nothing to do.** Once the status summary is gone, an agent in the middle of a step does no useful work in `run()`. Wake an agent only when its step ends (`societyagent.py:451`), a message arrives, or it is moving.
- **Stop embedding the memory stream.** In a one-day run nothing searches it. A flag that skips `add_documents` (or builds the Qdrant stores lazily) removes 1.3 MB and 12 ms per agent **[BENCH]**. This is a vendored-package change.
- **Turn the sqlite writer off when the web UI is not used** (`DatabaseConfig(enabled=False)`, `internet.py:65-69`). The JSONL logs are the data product. `metrics/readable_log.py` and `readable_plan_log.py` read profiles from sqlite and would need another source.
- **Buffer the JSONL logs**: keep the files open, write once per step.
- **Gate the `$DEBUG$` prints** behind an environment flag.
- **Batch the motion sync**: one request for all persons per step instead of one `GetPerson` per agent, if the simulator offers it (not checked).

### D.2 What breaks first

| Scale | First limits | Basis |
|---|---|---|
| 100 → 1k | Client retry and concurrency behaviour (C.1); KV saturation on the GPU (C.2); step 0 sends about 5k input tokens per agent at once | **[MEASURED]** on 2026-10-25 |
| 1k → 10k | Local RAM: 10k agents × 1.3 MB = 13 GB of vector stores on a 15 GB machine. One event loop: ~1 ms of Python per agent-tick gives ~10 s per step. Per-event file opens and per-thought sqlite commits. Serial inboxes in the message wave | **[BENCH]** + **[EST]** |
| 10k → 100k | `write_statuses` puts all agents in one INSERT (`database.py:735`): it fails with "too many SQL variables" above 27,777 agents on this machine's SQLite (limit 250,000) and above 3,640 on a stock build (limit 32,766) **[BENCH]**, and a failed write aborts the run (`simulationengine.py:1682-1684`). 130 GB of vector stores. ~100 s of Python per step on one core. 100k gRPC calls per step | **[BENCH]** + **[EST]** |
| 100k → 1M | Everything single-process. 1.3 TB of vector stores, 3.4 h to construct them, ~1,000 s of Python per step (80 h per simulated day). Global in-process registries for antennas and home routers (`utils/antennas.py:294`, `utils/home_wifi.py:20`) | **[EST]** |

The "~1 ms per agent-tick" figure is an estimate from the micro-benchmarks (about 25 memory operations, a deepcopy each, one RPC decode). Measure it with step 4 of `02_run_and_measure.md` before trusting the last two rows.

### D.3 Layout for 100k and above

- **Shard agents over worker processes**, a few thousand agents each **[EST]**, every worker with its own HTTP client (no `LLMActor` hop). Messages already move in per-step batches through `Messager` (`pkg/message/messager.py:96-126`), which fits a driver-routed design.
- **Upstream did this before and removed it.** AgentSociety up to 1.3.x had Ray-actor agent groups with `group_size = max(100, ceil(num_agents / max_groups))`; 1.5.x dropped them (section E.1).
- **Antenna and home-router state must leave module globals.** IP leases are shared mutable state across agents; shards need a service, or a partition by area.
- **Keep inactive agents as rows, not objects.** For most agents at most times the state needed is position, current step end time, and four satisfaction floats.
- **Storage:** Parquet or Postgres written in per-step batches.

---

## 6. Section E — Architectural options for 100k–1M

The literature numbers below were collected by a research sub-agent and read through a summarising web fetch. "Verified" means read on the primary page that way; digits should be spot-checked against the cited table before they are quoted elsewhere.

### E.1 What published systems did

| System | Claimed scale and throughput | How | Mapping to this codebase |
|---|---|---|---|
| **AgentSociety** v1 paper ([2502.08691](https://arxiv.org/abs/2502.08691)) | LLM benchmark stops at 10⁴ agents: 54,075 calls per round in 459 s with 32 process groups, 430 in / 76 out tokens per call, DeepSeek API (verified, Table 4). The 10⁶ figure is environment-only: 0.168 s per step (Table 2). Authors: LLM latency is the bottleneck; use a private LLM service above 10⁴ | Ray-actor agent groups, asyncio inside each, MQTT messaging | The vendored 1.5.6 has none of this (confirmed in code here and in upstream tags). Their per-call token sizes are close to ours (483 / 57), so their 118 calls/s at 10⁴ agents is a fair target for the serving side |
| **AgentSociety 2** ([2607.11895](https://arxiv.org/abs/2607.11895)) | Up to 10,000 agents (verified, intro). No throughput or hardware numbers | Agents as stateless records driven by Ray tasks, batches of 256; adaptive LLM concurrency (AIMD) | The upstream direction. A migration, not a patch: the custom blocks here are v1 blocks |
| **OASIS** ([2411.11581](https://arxiv.org/abs/2411.11581)) | 1M agents, 60 steps, 24 A100s, "within a week"; regular users act with probability 0.01 per step, so about 10k LLM activations per step. 10k agents at activation 0.1: 15 min per step on 4 A100s (verified). Whether it used vLLM: unverified | Hourly activity-probability vector per agent; inference manager spreads requests over GPUs | Sparse activation. Ours is already sparse in effect (82.6% of agent-steps decide nothing); make it explicit (D.1) |
| **LLM archetypes / AgentTorch** ([2409.10568](https://arxiv.org/abs/2409.10568)) | 8.4M agents with about 400 LLM queries per decision round; "95% less run-time" than one call per agent (verified). No absolute cost | Agents sharing attributes form K archetypes; query the LLM K × actions times and let each agent sample | Plan generation keyed by (occupation, age band, need, hour bucket, weekday, place type): generate M plans per key, agents sample. No per-agent memory or conversation, so chat still needs its own path |
| **Affordable Generative Agents** ([2402.02053](https://arxiv.org/abs/2402.02053)) | 31–43% of baseline tokens in a 3- and 25-agent town; the policy cache alone 40% (verified). GPT-3.5, two game days, ≤ 25 agents | Lifestyle Policy: store a successful plan with its execution condition; reuse when the embedded description matches (cosine > 0.97) and the condition holds. Social Memory: a ~100-token relationship summary instead of ~2,000 tokens of retrieved events | Per-agent plan cache in front of `PlanBlock.forward` (`plan_block.py:265`). The chat prompt already trims to 10 turns; a per-peer summary would shorten it further. ***2026-11-21, after reading the paper in full and the released code: not adopted.** A per-agent cache would hit 2–11% of step intentions and 0–1% of whole plans in our runs; a population-wide one 67–70% of step intentions, which is the homogenisation O1 forbids. The published savings are with caches filled by earlier runs. Evaluation is GPT-4 believability ratings only; the paper's own finding is that agents "cease to generate new activities". Full review and replay: `06_aga_review_and_call_audit.md` section 7* |
| **OpenCity** ([2410.21286](https://arxiv.org/abs/2410.21286)) | 10,000 agents' daily activities in 1 hour; 73.7% fewer LLM requests, 45.5% fewer tokens (verified, Table 1). Most of its "600×" is concurrency against a serial baseline. API models | "Group-and-distill": cluster agents by static attributes, put one group's requests in one prompt | Batch several agents' requests of the same kind into one prompt returning a JSON array. Also reports plain archetype reuse failing on its task (JSD 0.84–0.94), a warning for the row above |
| **AgentScope** ([2407.17789](https://arxiv.org/abs/2407.17789)) | 1M agents in 12 min on 4 nodes × 8 A100-80G with vLLM and Llama3-8B; 2 short calls per agent, about 87 calls/s per GPU (derived). Dummy 1 s requests for 1M agents: 40 s with actors, 8.6 h with plain asyncio (verified) | Actor-based distributed runtime | Evidence for D.3: one asyncio process does not carry 1M agents even when the LLM is free |
| **AI Metropolis** ([2411.03519](https://arxiv.org/abs/2411.03519)) | 1.3–4.15× over step-synchronous execution, tested to 1,000 agents (verified) | Out-of-order execution: agents that cannot affect each other advance past the global step | Removes the wait for the slowest agent in each `gather`. Does not reduce LLM work |
| **APS** ([2605.27419](https://arxiv.org/abs/2605.27419)) | 10M agents, 8 rounds: 209.9k LLM calls instead of 80M; JSD 0.094 against the full-LLM run (verified). One five-option opinion task | LLM only for adaptive prototype agents, outliers and audit samples; others interpolate | Tiering (E.2). Fidelity there is measured against the LLM rollout, not against people |
| **GASim** ([2605.07692](https://arxiv.org/abs/2605.07692)), **HiSim** ([2402.16333](https://arxiv.org/abs/2402.16333)) | GASim: 10,000 agents with 100 LLM "core" agents, 9.9× faster than the non-hybrid run (verified) | LLM core agents plus conventional-model ordinary agents | Tiering (E.2) |
| **CoPB** ([2402.09836](https://arxiv.org/abs/2402.09836)) | Token cost cut 97.7% (abstract only) | LLM produces the intention; a gravity model picks the place | `PlaceSelectionBlock` already ends in a gravity model (`mobility_block.py:95-154`) after three LLM calls. Drop the calls |
| **Light Society** ([2506.12078](https://arxiv.org/abs/2506.12078)) | "Over one billion agents", but each interaction is a lookup in a precomputed table; no hardware or throughput given (verified) | Exact and semantic prompt caches, distilled small models, model routing | The same ideas as B.2 and C.5, taken to the limit |

**No published 1M-agent run makes one full LLM call per agent per step on modest hardware.** They use low activation probability, dozens of GPUs with trivial prompts, or call avoidance.

**Update 2026-11-21 — which of these mappings survive the constraint.**

- **Ruled out for now** (a decision is reused or replaced): archetype plan sharing (AgentTorch), the plan cache (AGA), dropping the place-selection calls (CoPB), prompt caches and lookup tables (Light Society), interpolated or conventional-model agents (APS, GASim) for the agents whose data we publish.
- **Unaffected** (same decisions, different execution): Ray or actor sharding (AgentSociety, AgentScope), out-of-order stepping (AI Metropolis), explicit sparse activation where the agent truly has nothing to decide (OASIS-style wake-up; our in-progress steps already make no call).
- **Needs a closer look:** group-and-distill (OpenCity) keeps one LLM decision per agent but in a shared prompt, which may correlate the answers within a group.
- None of the papers in the table reports a diversity or between-agent-variance metric for its saving.

### E.2 A hybrid design for this project **[my proposal]**

- **Tier A — LLM agents.** A sample of the population (for example 1–5%), stratified by profile, runs the current pipeline after the B.2 clean-up.
- **Tier B — policy agents.** Everyone else draws a day from a model fitted on Tier A traces: a plan library per archetype and hour, duration and trip-length distributions, site popularity, and a chat process (who messages whom, how many turns).
- **What the study needs from an agent** is a stream of events (time, antenna or home router, device, IP, site or peer). `plan_logs.jsonl`, `position_logs.jsonl` and `device_usage_logs.jsonl` already record exactly the fields a Tier B generator has to reproduce.
- **Rotation.** Re-sample which agents are Tier A each simulated day so that no agent is permanently synthetic.
- **Fidelity risks:** less between-agent diversity; no emergent contagion among Tier B agents; identifiability (the unicity curve in the evaluation note) may differ between tiers. All three are measurable with the tests the evaluation note already lists, run as Tier A against Tier B.
- **Update 2026-11-21.** Tier B agents do not decide with an LLM, so this design is outside the constraint as it stands. It remains the only route in this note to 1M agents, so it is kept as a long-term option that would have to be argued for with the diversity evidence above, and "after the B.2 clean-up" in Tier A now means the B.5 list.

### E.3 vLLM throughput data points for sizing

All third-party, read as above:

| Source | Setup | Result |
|---|---|---|
| [Databasemart](https://databasemart.com/blog/vllm-gpu-benchmark-a100-40gb), 1× A100 40GB | BF16, 100 in / 600 out, 50 concurrent | Qwen2.5-7B 2,091 output tok/s; Qwen2.5-14B 575; gemma-3-12b 402 |
| [GPUStack](https://docs.gpustack.ai/latest/performance-lab/references/the-impact-of-quantization-on-vllm-inference-performance), A100 80GB, Qwen3-8B | ShareGPT prompts | BF16 10,338 tok/s; AWQ 9,612 (unclear whether total or output tokens) |
| [Chalmers C3SE](https://www.c3se.chalmers.se/documentation/software/machine_learning/vllm/), 1× A100, Llama-3.1-8B | short requests | 1,066 output and 9,960 total tok/s |

Two points from these: on an A100, 4-bit weights did not raise tokens per second over BF16 in the one like-for-like comparison, so quantisation here buys KV-cache room rather than speed; and a 12–14B model on a 40 GB card is several times slower than a 7–8B one.

Athena has 48 nodes with 8× A100-40GB each, 384 in total ([Cyfronet docs](https://docs.hpc.cyfronet.pl/supercomputers/athena/), read through a search summary).

---

## 7. Section F — Back-of-envelope capacity model

### F.1 Inputs

| Symbol | Value | Status |
|---|---|---|
| Tokens per agent per simulated day, today | 271.8k in + 31.8k out = 303.6k | **[MEASURED]**, PLGrid run |
| Calls per agent per day, today | 563 | **[MEASURED]** |
| One A100-40GB, Bielik-11B BF16, default flags, KV-saturated (minutes 2.2–9.8 of the 2026-10-25 run) | 4,400 prompt + 610 generated ≈ 5,000 tok/s | **[MEASURED]** |
| Same card, peak one-minute generation rate (190–255 sequences running) | 2,090 output tok/s | **[MEASURED]** |
| Tuned serving (4-bit or FP8 weights, cacheable prompts, right `max-num-seqs`) | 10,000 tok/s, i.e. 2× the measured rate | **ASSUMED**, to be measured |
| Stage S1: status summary removed | 179.4k in + 15.5k out = 194.8k | **[EST]** from measured share |
| Stage S2: S1 + B.2 replacements | ~72.6k in + ~6.4k out ≈ 79k | **[EST]** |
| Stage S3: S2 + static-first prompts; cached prompt tokens counted as free | ~37k in + ~6.4k out ≈ 43k | **[EST]** |
| Stage S4: S3 + 80% of plans served from a cache | ≈ 29k | **ASSUMED** hit rate |

S2 arithmetic, per agent per day: plans 14 × (450 + 2,000) = 34.3k in and 14 × 310 = 4.3k out; chat 21 × 1,350 = 28.4k in and 1.05k out; messages 4.3 × 500 = 2.1k in and 0.2k out; emotion 13 × 600 = 7.8k in and 0.85k out.

**Update 2026-11-21.** S2 and S4 as defined are no longer planned: S2 assumed the rule and distribution replacements of B.2, S4 a plan cache. With the B.5 changes instead of S2, the per-agent-day figure is roughly S1 less a quarter of input and 30% of output tokens: about 135k in + 11k out ≈ 146k **[EST]**, so the S2 column of F.3 is about twice too optimistic. S3 comes out near its old figure, because the measured prefix hit rate (0.78–0.83) is higher than the roughly 50% assumed here: 135k × 0.22 + 11k ≈ 41k **[EST]**, if the static-first layout is kept and its behaviour shift (31% more input tokens) is resolved. S4 has no replacement. S1 has since been measured (`02_run_and_measure.md` 3.1). The table and F.3 are left as written; they need redoing from a clean full-day vLLM run.

### F.2 Required rate

Required tokens per second = agents × tokens per agent-day ÷ wall-clock seconds.

Today's workload, one simulated day in 24 h of wall time (real time):

| Agents | Tokens/s needed | Requests/s | A100s at measured 5,000 tok/s |
|---|---|---|---|
| 1,000 | 3,514 | 6.5 | 0.7 |
| 10,000 | 35,100 | 65 | 7 |
| 100,000 | 351,000 | 652 | 70 |
| 1,000,000 | 3,514,000 | 6,519 | 703 |

For one simulated day in 6 h, multiply by 4.

### F.3 A100s needed for real time, by stage

At the measured 5,000 tok/s per card; halve every figure if the assumed tuned rate holds.

| Agents | Today | S1 | S2 | S3 | S4 |
|---|---|---|---|---|---|
| 1,000 | 0.7 | 0.45 | 0.18 | 0.10 | 0.07 |
| 10,000 | 7 | 4.5 | 1.8 | 1.0 | 0.7 |
| 100,000 | 70 | 45 | 18 | 10 | 6.7 |
| 1,000,000 | 703 | 451 | 182 | 100 | 67 |

Readings:

- **10k agents in real time on one A100 is reachable** with S1–S3 and no architectural change on the LLM side.
- **100k needs about 5–10 cards** after S3–S4, plus the CPU-side sharding of section D.
- **1M does not fit per-agent LLM calls.** Even at S4 with the assumed tuned rate it is about 34 cards running for 24 h per simulated day, about 9% of Athena. With a 5% LLM tier (E.2) the LLM load is that of 50k agents: about 2–4 cards.

### F.4 Limits of this model

- **A blended tokens-per-second rate is crude.** Prefill and decode cost differently, and the mix shifts from 8.5:1 today to about 6:1 at S3, so the later columns are slightly optimistic.
- **The measured rate comes from a run that was preempting**, so it is pessimistic for a well-configured server and says nothing about the tuned one.
- **Step wall time has a floor that GPUs do not move:** the longest sequential chain in any agent × per-call latency. Fewer and merged calls (B.2, C.1) lower it.
- **The workload shape is from PLGrid at 100 agents.** Chat volume grows with the social graph; the received/sent ratio was 4.9× in that run and 47× in the paused run before the chat fix.

---

## 8. Prioritised roadmap

### Quick wins (days)

| Change | Expected gain | Effort | Fidelity risk | How to measure |
|---|---|---|---|---|
| Template `status_summary()` in `InternetAgent` — **done 2026-11-07** | Measured in steps 1–22 at 1,000 agents: −59% calls, −56% input, −65% output tokens; step wall 90 → 44 s; place selections and dispatch failures unchanged | ~10 lines | None seen | `02_run_and_measure.md` 3.1 |
| Client fixes: no retry on 4xx, pool size = semaphore, one explicit timeout, driver next to the GPU | A 1000-agent run that completes | small, in `pkg/llm/llm.py` and the job script | None | **Partly done:** `time.sleep` → `await asyncio.sleep` (2026-11-06) and `--concurrency 256`; three 1,000-agent runs completed with 0 retries. Pool/timeout/driver items still open |
| Pin vLLM; replace `guided_json` | Schema actually enforced; fewer eval retries | few lines | None | `satisfaction_eval_retry` → 0 in `guardrails.csv`. **Partly done:** the dispatcher's structured output was fixed 2026-11-06 (C.2). Still open on 2026-11-21: `guided_json` in `utils/needs_block_custom.py:217-218`, and the vLLM version pin |
| INT8 W8A8 build (not `--max-num-seqs`, see C.2) | Faster prefill and ~2× KV space; no step-0 preemptions **[EST]** | quantise + flags | Quantised weights can change behaviour: run the baseline comparison once | `vllm_preemptions`, `vllm_kv_usage_max`, server tok/s peak |
| `max_tokens` caps (**done: `--max-tokens 2000` default in `throughput_test.py`, 2026-11-07**), low temperature and choice constraints on enumeration calls, drop `reason` | Cap: 2 of 42,856 requests hit it, none reached the 8,192 context limit, longest request 267 → 175 s. Rest: fewer output tokens and fallbacks | small | Low | Output tokens per call type; guardrail counts. *2026-11-21: choice constraints and dropping `reason` still open (next two rows). Low temperature is on hold: it reduces variety in decisions, so it needs the diversity baseline first* |
| **Drop `reason` from the dispatcher schema** (*added 2026-11-21, not done*) | ~28% of all generated tokens (682k of 2.44 M at 1,000 agents × 4 h); dispatch latency 8.7 s and 5.4 s → about 1 s each **[EST]** | a few lines in `pkg/agent/dispatcher.py:103-108`, `:146` | Should be none (`block_name` is generated first) | Output tokens per dispatch; block mix per intention unchanged (`06_scripts/dispatch_consistency.py`) |
| **Fix the `Don't know` rendering of the step type in the dispatch prompt** (*added 2026-11-21, not done*) | No calls saved; the dispatcher finally sees the type it is told to follow | pass the type under a flat context key | Changes routes towards the plan (agreement is 66–77% today) | Agreement with the planner type; trips; `compare_runs.py` |
| **Diversity baseline next to every comparison** (*added 2026-11-21; script exists, baseline values recorded*) | Catches homogenisation that plan and trip counts miss | none | — | `06_scripts/diversity_baseline.py`; `06` section 8.2 |
| Gate debug prints, buffer JSONL logs, sqlite off | CPU and disk only | small | None | Step time at 1,000 agents with a fast backend |

### Medium (weeks)

| Change | Expected gain | Effort | Fidelity risk | How to measure |
|---|---|---|---|---|
| Rule dispatch at both levels — ***withdrawn 2026-11-21** (a rule in place of a decision). Replaced by the next row* | −16.5% of today's calls; two fewer calls in every chain | moderate, mostly in custom blocks | Medium (23% of routes change) | Offline replay on logged dispatch lines, then `compare_runs.py` |
| **Planner's step `type` selects the block; no top-level dispatch call** (*added 2026-11-21, not done*) | −19% of calls (8,123 of 42,856), −20% of input tokens, one link fewer in every chain. The decision stays with the LLM that wrote the plan | moderate: `InternetAgent.forward` and a mapping for the planner's fifth type `work`; dispatcher kept as fallback | Medium: 23–34% of routes change; removes the mis-routed "prepare for work" searches | A/B run; `compare_runs.py`; diversity baseline |
| Duration, radius, website, need initialisation from fitted distributions — ***withdrawn 2026-11-21** (distributions in place of decisions)* | −~13% of today's calls | moderate, needs a fitting script over `plan_logs.jsonl` | Low to medium | Plan-duration, trip-distance and top-website comparisons |
| Need evaluation as a formula — ***withdrawn 2026-11-21** (formula in place of a decision)* | −2.4% of calls; a tunable handle on the sleep problem | small | Medium | `satisfaction_before/after`; sleep-by-hour |
| Static-first prompts — **implemented 2026-11-08, measured 2026-11-11; keep-or-bisect undecided** | Prefix hit rate from 15% toward 60%+ **[EST]**. *Measured: 0.21 → 0.78 at 1,000 agents, 0.28 → 0.83 at 3,000* | prompt edits | Low (same text, new order); check once. ***Wrong: behaviour shifted.** +52% plans, −29% trips, plan targets 99 → 37 kinds, emotion word 92% "Relief"* | `vllm_prefix_hit_rate`; `05_prompt_reordering.md`; `02` 3.5–3.6; `06` 8.2 |
| Merge guidance + plan; merge emotion + chat decision | −1 call per plan, −1 per message | moderate | Low to medium | Plan-target mix; emotion distribution. *2026-11-21: not done. Emotion + chat reply saves 737 calls per 1,000 agents × 4 h and 2,099 on the 100-agent day. Do the emotion merges before guidance + plan* |
| **Emotion fields in the needs-evaluation call at plan completion** (*added 2026-11-21, not done*) | −1 call per plan (1,338 = 3.1% of calls), one link fewer in the plan-boundary chain | moderate: needs-evaluation prompt and schema, `societyagent.py:478` path | Low to medium (prompt change) | Emotion-word distribution; `satisfaction_before/after` |
| **Make consumption possible** (*added 2026-11-21, not done; a fidelity repair, saves no calls*) | Every shopping step is refused today because the monthly economy plan crashes without bank and firm agents (712 / 890 / 1,208 refusals per run) | design decision: add institutions, or set a budget at initialisation, or replace the block | Intended behaviour change | Failed-step count; time spent in economy steps |
| Sticky multi-replica serving and per-call model tiers | Linear in GPUs; small model for small calls | moderate, extends `LLM` | Small model on English prompts is untested | Tokens per second per replica; parse-fallback counts per tier |
| Event-driven wake-up; lazy or disabled stream embedding | CPU per step falls with the active share; −1.3 MB per agent | moderate, touches the vendored engine | None | Step time and RSS at 1k / 3k / 10k agents |

### Architectural (months)

| Change | Expected gain | Effort | Fidelity risk | How to measure |
|---|---|---|---|---|
| Sharded agent workers, batched storage, antenna and router state as a service | Removes the single-process ceiling (needed from about 10k–100k) | large; or migrate to AgentSociety 2 | None if done exactly | Step time against agent count; identical logs at 100 agents |
| Plan / policy cache (AGA-style) and archetype plan sharing — ***not pursued, 2026-11-21** (conflicts with O1; `06` section 7)* | Published: 31–43% of baseline tokens; 95% less run time for archetypes. *Replay on our logs: per-agent hits 2–11%, population-wide 67–70%* | large | High: homogenisation, weaker contagion | Between-agent variance ratio, coverage, Vendi score, unicity curve, all against the uncached run |
| **Maybe, low priority: per-partner relationship memory (AGA's Social Memory)** (*added 2026-11-21, not done*) | **No speed-up**: our chat prompt has no retrieved events to compress, and about 85% of it is fixed rules that the prefix cache already serves. Adds one LLM call per conversation. Possible fidelity gain: relationships that change and chats that remember earlier ones | moderate | A behaviour change; only visible in multi-day runs | Chat graph over days; `06_aga_review_and_call_audit.md` 7.1 |
| Two-tier population (E.2) — *on hold, 2026-11-21: Tier B agents do not decide with an LLM* | LLM load independent of total population | large; needs the fitted Tier B generator | High until validated | Tier A against Tier B on every test in the evaluation note's protocol |
| Out-of-order stepping | 1.3–4× on wall time at fixed LLM work (published) | large | None if dependencies are tracked correctly | Step time; identical event logs |

Suggested order: quick wins, then one clean 1,000-agent run on vLLM to replace the estimates in section F with measurements, then the medium items one at a time against the noise floor of B.4.

**Suggested order as of 2026-11-21.** (1) Decide the static-first layout: test whether the `"word": "Relief"` example causes the emotion collapse, then keep or bisect (`02` 3.6). (2) Two repeat runs of one configuration for the noise floor. (3) Drop `reason`. (4) Planner type selects the block, or the rendering fix. (5) The two emotion merges. (6) Consumption repair, as its own decision. One change per run, each with `compare_runs.py` and the diversity baseline.
