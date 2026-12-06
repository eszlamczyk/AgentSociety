# 02 — Running the vLLM + simulation setup, and how to assess performance

Written 2026-11-06 from the code and logs in this directory; section 1 and the runbook were updated the same evening after two 1,000-agent runs. The scripts on Athena are in `~/vllm-hpc/`.

## 1. Where things stand

- **Two 1,000-agent vLLM runs now have data (2026-11-06, one A100, `--concurrency 256`, 0 errors, 0 retries).** Both were stopped by hand after 23 of 48 steps.

  | Run (`logs/throughput/`) | Tokens/s overall | Step 0 | Steps 1–22 |
  |---|---|---|---|
  | `vllm_1000a_4h` (before the dispatch fix) | 6,208 | 5,221 | 6,750 |
  | `vllm_1000a_4h_dispatchfix` | 6,686 | 5,743 | 7,119 (6,193 in + 926 out) |
  | `vllm_1000a_4h_nosummary` (2026-11-07, all 48 steps, template status summary, `--max-tokens 2000`) | 6,201 | 6,768 | 6,273 (steps 23–47: 5,930) |

  The third run finished 4 simulated hours in 57 min. Removing the status-summary call cut LLM calls per agent-step in steps 1–22 from 1.69 to 0.70 and input tokens from 558 to 246, so steps 1–22 took 44 s each instead of 90 s. Tokens/s fell because the GPU now has less parallel work (48% of steps 1–22 was spent with fewer than 32 requests in flight; mean running 60). Behaviour in the same window was unchanged (1,507 vs 1,451 place selections, 20 vs 17 failed dispatches). Two requests hit the 2,000-token cap; none reached the 8,192 context limit. Cost: about 21 M tokens per 1,000 agents per 4 simulated morning hours, roughly 5–6 A100-hours per 1,000 agent-days.

  The server peaks at about 10,000 tokens/s with 160–256 requests running. Step 0 is KV-cache-bound (about 15 minutes); after it the run goes at about 3.3× real time. Section 3 has the analysis; section 4 the updated cost projection.
- **No full-day vLLM run and no fidelity comparison yet.** The last full day is still the 100-agent PLGrid LLM Lab run from 2026-10-10.
- **The two halves run in different places.** vLLM runs on one Athena A100 (40 GB). The simulation (the CPU-heavy half) runs on your local machine — 6 cores, 15 GB RAM — and talks to vLLM through an SSH tunnel.
- **`run_fullday.sh` cannot use vLLM.** It calls `internet.py`'s `main()`, which is hard-wired to `PLGRID_LLM` (`internet.py:163-165`). The only vLLM entry point is `throughput_test.py`.

## 2. Runbook

Use `hpc/`; `athena/` is the older copy of the same three scripts.

### On Athena (login node)

```bash
# hpc/ is untracked in git, so it has to be copied over if it is not there already
scp -p hpc/athena_vllm.sbatch hpc/submit_vllm.sh athena:~/vllm-hpc/      # run locally

ssh athena
cd ~/vllm-hpc
./submit_vllm.sh                 # add --prefetch if compute nodes cannot download the model
squeue --me --start
tail -f vllm-<jobid>.log         # ready when vLLM prints its startup / route list
```

What the job is (`hpc/athena_vllm.sbatch`):

| Setting | Value |
|---|---|
| Account / partition | `plggrafyllm1-gpu-a100` / `plgrid-gpu-a100` |
| Resources | 1 GPU, 16 CPUs, 120 GB RAM, 3 h 30 min walltime (override: `TIME=06:00:00 ./submit_vllm.sh`) |
| Model | `speakleash/Bielik-11B-v3.0-Instruct`, `--max-model-len 8192` |
| vLLM flags | `--gpu-memory-utilization 0.92 --enable-prefix-caching --enable-auto-tool-choice --tool-call-parser hermes` |
| Endpoint / key | written to `~/.vllm_endpoint` and `~/.vllm_api_key` on Athena |

One-time prerequisites: `hf auth login` on the login node (gated model). The venv and model cache live on `$SCRATCH`, which purges files older than 30 days; the job rebuilds them if they are gone, which makes that first start slow.

### Locally

```bash
cd ~/AgentSociety/examples/internet

# terminal 1 — tunnel (stays in the foreground; also fetches the API key into hpc/.vllm_api_key)
./hpc/tunnel.sh                  # localhost:8000 -> compute node

# terminal 2 — check the server answers
curl -s localhost:8000/v1/models -H "Authorization: Bearer $(cat hpc/.vllm_api_key)" | head -c 300

# smoke test first, with the console output kept
../../.venv/bin/python throughput_test.py --backend vllm --agents 100 --steps 2 --concurrency 256 --label smoke \
    2>&1 | tee logs/throughput/smoke.log

# report (one or more runs side by side)
../../.venv/bin/python metrics/throughput_report.py logs/throughput/smoke
```

`throughput_test.py` defaults: 1000 agents, 48 steps (four simulated hours from 06:00), `--concurrency 2000` (the runs so far used 256), `--timeout 60`, `--max-tokens 2000`. Output goes to `logs/throughput/<label>/`.

The same run against PLGrid LLM Lab for comparison (needs `PLGRID_API_KEY` in `.env`):

```bash
../../.venv/bin/python throughput_test.py --backend plgrid --agents 100 --steps 12 --label plgrid_100a
```

A full simulated day on vLLM is `--steps 288`. To get the usual plots from it:

```bash
R=logs/throughput/<label>
ln -sfn position_logs $R/positions; ln -sfn internet_logs $R/internet
for s in mobility_analysis activity_analysis traffic_analysis guardrail_analysis; do
    ../../.venv/bin/python metrics/$s.py $R
done
```

## 3. What the 1,000-agent runs show (2026-11-06/07)

All three runs: 1,000 agents, one A100 40 GB, `--concurrency 256`, 0 transport errors, 0 retries, no tracebacks. Full per-run numbers: `python metrics/throughput_report.py logs/throughput/vllm_1000a_4h_dispatchfix logs/throughput/vllm_1000a_4h_nosummary`.

### 3.1 Effect of the two changes (same 23-step window, 06:00–07:55)

| Steps 1–22, per agent-step | `dispatchfix` (11-06) | `nosummary` (11-07) |
|---|---|---|
| LLM calls | 1.69 | 0.70 |
| Input tokens | 558 | 246 |
| Output tokens | 83 | 29 |
| Wall time per step | 90 s | 44 s |
| Step 0 wall time | 910 s | 718 s |
| Place selections (steps 0–22) | 1,451 | 1,507 |
| Failed dispatches / dispatches | 17 / 4,386 | 20 / 4,631 |
| Guardrail firings (steps 0–22) | 220 | 202 |

- **Template status summary** (`internetagent.py`, `STATUS_SUMMARY_LLM=1` restores the LLM call): removed 59% of calls and 56% of input tokens in steps 1–22 with no visible change in behaviour. Expected, because the status line is written to the status table and never read by a prompt.
- **`--max-tokens 2000`** (default in `throughput_test.py`): 2 of 42,856 requests hit the cap (70 s and 40 s instead of ~250 s); none reached the 8,192-token context limit (3 did the day before, one of them stalling step 21 for 253 s). Normal outputs top out at ~470 tokens (p99 = 405), so the cap does not touch them.

### 3.2 Cost

- 4 simulated morning hours × 1,000 agents = 18.9 M input + 2.4 M output tokens in 57 GPU-minutes (3,436 s).
- Steps 23–47 (08:00–10:00) are busier than 06:00–08:00: 0.80 calls and 416 tokens per agent-step vs 0.70 and 275; 70 s per step; preemptions return (126, KV cache at 100% in bursts).
- **About 5–6 A100-hours per 1,000 agent-days** at the current token cost (section 4 has the projection).

### 3.3 Tokens/s: average vs ceiling

- Averages: 6,686 tok/s (`dispatchfix`), 6,201 (`nosummary`). The drop is not the server: the simulation generates less parallel work now. In steps 1–22 only ~157 of 1,000 agents make any LLM call (all 1,000 did when the status line was an LLM call), in chains of 4 calls at the median and 18 at the worst, and the step ends when the longest chain ends. 48% of steps 1–22 was spent with fewer than 32 requests in flight (28% the day before); mean running on the server was 60.
- **Ceiling seen so far: ~10,000 tok/s (≈8,700 prompt + 1,350 generation) whenever 160–256 requests were running.** Average-to-peak gap ≈ 1.6×, and it is pure under-feeding.
- Is ~10k the card's limit? Rough roofline **[EST]**: 11.2 B parameters × 2 FLOP/token ≈ 22 GFLOP per token; the A100's 312 TFLOPS (BF16, dense) gives ~14k tok/s at 100% utilisation. Subtracting the 21–24% of prompt tokens served from the prefix cache, the observed peak is ~8k computed tok/s ≈ 55–60% of theoretical, which is in the range vLLM reaches on prefill-bound traffic (ours is ~8 prompt tokens per generated token). So ~10k is close to the BF16 ceiling of one A100 for this model; getting past it needs cached or quantised tokens, not more concurrency.
- Levers, cheapest first (details and expected gains in `03_speedup_options.md` C.2, C.3, C.6):
  1. More agents per GPU (fills the tail; 1.6× available). The per-step tail is a fixed ~25–45 s of serial chain, so 2,000–3,000 agents should cost little extra wall time per step. Step 0 is the exception: it is KV-cache-bound (245 of the run's 380 preemptions) and grows with agent count.
  2. `--max-num-batched-tokens 16384` (in `hpc/athena_vllm.sbatch` from 2026-11-08, `MAX_BATCHED_TOKENS=` to override).
  3. Static-first prompt layout for prefix-cache hits (21–24% now).
  4. INT8 W8A8 Bielik: A100 has no FP8, but INT8 tensor cores run at 2× BF16; also halves weight memory (22 → 11 GB), roughly doubling KV space.
  5. Fewer input tokens per call (lowers GPU-hours, not tok/s).

### 3.4 The 3,000-agent run (2026-11-08, `vllm_3000a_2h_batched16k`, 9 valid steps)

Stopped after Ray's memory monitor killed the LLM actors (laptop at 95% RAM with a browser open; the killed actors use 80 MB each, so nothing was freed and every later LLM call failed — steps 10–17 are 4–7 s of guardrail fallbacks and must be ignored). `throughput_test.py` now disables that monitor and records `client_metrics.csv`. Steps 0–8 had 0 errors and are valid.

| | 1,000 agents | 3,000 agents (batched-tokens 16k) |
|---|---|---|
| Step 0 | 718 s, 245 preemptions | 2,231 s (37 min), 1,329 preemptions — 3.1×, i.e. GPU-bound and linear |
| Steps 1–8, wall per step | 31 s | 67 s (2.2× for 3× the agents) |
| Steps 1–8, tok/s | 5,556 | 8,237 |
| Server, step 1 | 11.1k tok/s, 109 running, hit rate 0.41 | 11.1k tok/s, 191 running, hit rate 0.46 |
| Best 1-minute server window | 14.9k | 19.1k |
| Gap between one agent's consecutive calls (client side), steps 1–8 | p50 0.01 s | **p50 4.9 s, p90 12.7 s** |

What the data says:

1. **The client concurrency cap (256) binds at 3,000 agents.** The LLM client measures latency inside the actor, after `asyncio.Semaphore(concurrency)` (`llm.py:419`, `:162`), so the gap between an agent's response and its next request is semaphore wait plus client CPU. At 1,000 agents it was 0.01 s; at 3,000 it was 4.9 s median and 10–17 s on the critical-path chain of steps 1–3 and 6 (the steps where server running + waiting ≈ 256). The server itself averaged 126–191 running in those steps and KV sat at 0.57–0.65, so it had room. Fix: `--concurrency 1024` at ≥3,000 agents, so the queue lives on the server and running stays at the 256 `max-num-seqs`; then consider `--max-num-seqs 512` (watch preemptions).
2. **Step 0 is one big prompt per agent.** 51.6% of step-0 input tokens are 3,000 requests of 2,000–2,249 tokens (the plan prompt: ~1,470 static tokens plus profile); 38.8% are 4.5 small 250–499-token calls per agent. The prefix-cache hit rate in step 0 was 0.27 even though those 3,000 plan prompts are nearly identical, because the variable fields come first (`03_speedup_options.md` C.3). Static-first ordering is the single biggest lever on step 0: roughly a third of its computed prompt tokens, and the shared prefix blocks also cut KV pressure, which is what drives the 1,329 preemptions.
3. **Peak throughput was understated.** The server reached 11.1k tok/s in step 1 of both runs and 15–19k in the best minute; it tracks the hit rate (0.41–0.46 in step 1 vs ~0.22 later), so the ceiling is a function of prompt layout, not a fixed 10k.
4. `--max-num-batched-tokens 16384` cannot be separated from the other differences; step 1 hit 11.1k with and without it. Left in place.
5. **Wall per step is not flat in agent count** (2.2× for 3×). Part is item 1; the rest is longer worst-case chains (max 10 calls vs 8) under higher latency. Chain length p50 is 4 either way.
6. **GPU utilisation is not measured**; `athena_vllm.sbatch` now writes `gpu-<job>.csv` (SM %, memory, power every 5 s) next to the job log, and `throughput_test.py` writes `client_metrics.csv` (RSS/CPU of the simulation and its children). Both are empty for the runs so far.

### 3.5 Static-first prompts: the 2026-11-11 runs (`vllm_1000a_4h_prefix`, `vllm_3000a_2h_conc1024`)

Prompts reordered per `05_prompt_reordering.md`; otherwise the same setup as the 11-07/11-08 runs. Client CPU/RSS (`client_metrics.csv`) and GPU (`gpu-3542189.csv`) were sampled for the first time.

**Caching works.**

| | 1,000 agents, before → after | 3,000 agents, before → after |
|---|---|---|
| Prefix-cache hit rate | 0.21 → **0.78** | 0.28 → **0.83** |
| Step 0 | 718 s → **359 s** (preemptions 245 → 735) | 2,231 s → **1,149 s** (1,329 → 2,443) |
| Server tok/s, step 1 | 11.1k → 18.5k | 11.1k → 19.3k |
| Whole run | 6.2k → 9.7k tok/s; 3,436 → 2,889 s for 48 steps | — (crashed at step 16) |
| GPU SM utilisation (nvidia-smi, 5 s) | mean 87%, p50 100%, 76% of samples ≥ 90%; power mean 315 W | mean 50% because of the stall below; 85–93% in normal steps |
| Client main process | CPU p50 11%, never ≥ 90%; RSS 2.3 GB | CPU p50 3%; RSS 5.6 GB (+5.3 GB children); system memory peaked at 93% |

Served tokens per second roughly doubled where the GPU was fed; the card is now busy ~85–90% of the time at 1,000 agents. The client CPU is not a bottleneck at either size. Memory is: 3,000 agents put a 16 GB laptop at 93% with the browser closed.

**But behaviour changed, so the fidelity check fails.** 1,000 agents, same 48 steps, `metrics/compare_runs.py` (`logs/throughput/compare_nosummary_vs_prefix/`) and the logs:

| | before | after |
|---|---|---|
| Plans generated | 1,338 | 2,039 (+52%) |
| Sim-minutes between an agent's consecutive plans (p50) | 100 | 75 |
| 6-step plans | 472 | 1,114 |
| 1-step plans | 0 | 15 |
| Plan steps typed `economy` | 857 | 2,095 |
| Dispatches → EconomyBlock (first 16 steps) | 796 | 2,231 |
| Trips | 5,744 | 4,076 (−29%) |
| Agents stationary all day | 150 | 346 |
| Device actions | 5,356 | 7,836 |
| LLM calls per agent-step, steps 1–8 | 0.48 | 1.27 |
| Guardrail firings | 299 | 504 |

The wording is unchanged, but instructions now precede the data in every prompt, and the model answers differently: plans fill to the maximum step count, lean to desk/device activities, and end sooner, so agents re-plan more often. Net effect on cost: input tokens for the 4 simulated hours went *up* 31% (18.9 M → 24.8 M) despite the cache, because there are 32% more calls. Which prompts cause which shift is not isolated. The reorders worth most for caching are the big ones (plan detail, chat, guidance, initial needs, emotion); the small per-step prompts (dispatch, time estimates, needs evaluation, sleep) are ~400 tokens each and contribute little cache benefit, so reverting them to their original order is the cheap first bisection step.

**Added 2026-11-21, from the same two runs (no new run).** Details in `05_prompt_reordering.md` ("Further shifts") and `06_aga_review_and_call_audit.md` sections 5.2, 6 and 8.2.

| | before | after |
|---|---|---|
| Emotion word at plan time, excluding first plans | Relief 18%, 3.59 bits | Relief 92%, 0.56 bits |
| Distinct plan targets | 99 | 37 |
| New plan repeats the agent's previous target | 7.8% | 33.6% |
| "Prepare for work" dispatched to MobilityBlock | 589 | 3 |
| Destination searches forced by the "home" keyword guard | 584 | 3 |

- **The reorder narrowed behaviour, not only shifted it**: fewer kinds of plan, repeated plans, one emotion word.
- **The trips row above mixes two effects.** Up to about a third of the 1,668 fewer trips are searches that the "before" run made because the dispatcher mis-routed "prepare for work" to MobilityBlock **[INFERRED]**. Those trips were not in the plans, so their loss is not a loss of fidelity.
- The dispatcher's routing of one and the same text flipped between the runs, so the top-level dispatch prompt belongs in the bisection, together with the emotion prompt.

**The 3,000-agent run died at step 16** with `IndexError: list index out of range` in `simulationengine._save` (`current_plan["steps"][index]` with a plan whose step list is shorter than its index; 1-step plans are new with these prompts). It was a bookkeeping write of statuses to sqlite, not an agent action. Guarded 2026-11-11 (`simulationengine.py`, `_save`: out-of-range index → action "Planning"); the dispatcher also now tolerates a JSON list reply (one occurrence: `'list' object has no attribute 'get'`).

**Unexplained stall.** Step 2 of the 3,000-agent run took 2,065 s with all LLM calls done after 68 s; step 3 had 226 s of the same. The wait is inside `environment.step(300)` (the Go mobility simulator, 300 barrier round-trips per step): main process at 0–1% CPU, children at ~130%, no log output, server idle (4% SM). Trip volume does not explain it (278 trips in that step vs 1,435 in step 2 of the 11-08 run, which had no stall). It coincides with system memory at 88–90% and swap in use; the 11-08 run showed a milder 54 s version at 95% memory just before it was killed. Working hypothesis: memory pressure slows the simulator's per-tick round-trips; not proven. The two-job layout (simulation on an Ares node, `hpc/ares_sim.sbatch`) removes the condition either way.

Other: `--concurrency 1024` removed the client-side queueing (gap between an agent's consecutive calls p50 4.9 s → 0.03 s at 3,000 agents). Request latency p50 rose 6 → 14 s because the queue now lives on the server (waiting up to 469), which is where it belongs.

### 3.6 Next test (not run yet)

Decide what to do about the behaviour shift first (section 3.5). Suggested bisection: revert the small per-step prompts (dispatch, time estimates, needs evaluation, sleep) to their original order, keep the large ones, and rerun 1,000 × 48 against `vllm_1000a_4h_nosummary` (plans generated, trips, dispatch mix, calls per agent-step). Then 3,000 × 24 with `--concurrency 1024` for the step-0 and GPU numbers, ideally with the simulation on an Ares node rather than the laptop.

**Update 2026-11-21 (still not run).** Three additions to this plan:

- **Before any run, test the emotion prompt in isolation** (one prompt, both layouts, 50 samples each; then with a different example word). It costs minutes and may explain the "Relief 92%" collapse with a one-word fix.
- **Run one configuration twice** to get the run-to-run spread. Every before/after table in this note compares single runs at temperature 1.
- **Report the diversity baseline with every comparison**: `python3 research_notes/scaling/06_scripts/diversity_baseline.py <run>/plan_logs.jsonl` next to `metrics/compare_runs.py`.

The call reductions to test after that are listed in `03_speedup_options.md` B.5.

```bash
# Athena: cd ~/vllm-hpc && ./submit_vllm.sh   (3 h 30 min limit)
../../.venv/bin/python throughput_test.py --backend vllm --agents 3000 --steps 24 --concurrency 1024 \
    --label vllm_3000a_2h_<variant> 2>&1 | tee logs/throughput/vllm_3000a_2h_<variant>.log
../../.venv/bin/python metrics/throughput_report.py logs/throughput/vllm_3000a_2h_conc1024 logs/throughput/vllm_3000a_2h_<variant>
```

### 3.7 The failed 2026-10-25 run (kept for the record)

From `vllm_metrics.csv` (server counters sampled every 5 s), in 2-minute buckets:

| Minute | Running (mean) | Waiting (mean) | KV cache max | Gen tok/s | Prompt tok/s | Preemptions (cum.) | Prefix-cache hit rate |
|---|---|---|---|---|---|---|---|
| 0–2 | 194 | 347 | 100% | 1462 | 5931 | 137 | 0.35 |
| 2–4 | 47 | 552 | 100% | 766 | 4360 | 172 | 0.11 |
| 4–10 | ~35 | ~550 | 100% | ~590 | ~4450 | 266 | 0.08–0.09 |
| 10–12 | 15 | 119 | 100% | 226 | 2462 | 274 | 0.08 |
| 12–49 | 0 | 0 | 0% | ~0 | ~0 | 274 | — |

Measured facts:

- **The GPU ran out of KV-cache memory.** Usage sat at 100% and vLLM preempted 274 requests. After the opening burst it could keep only about 35 requests running at once, with about 550 queued.
- **Steady-state throughput was about 590 generated and 4,450 prompt tokens per second** on the one A100 under those conditions.
- **Prefix caching barely helped**: 8–10% of prompt tokens hit the cache.
- **The client stopped sending requests after about 11 minutes** and then sat for 37 more minutes without finishing step 1. By then the server had processed 3.13 M prompt and 0.50 M generated tokens.
- For scale: step 0 of the 100-agent PLGrid run cost about 5.0 k input and 0.67 k output tokens per agent, so 1000 agents need roughly 5 M input tokens for step 0 alone. The run stalled about 60% of the way through its first step.

Why it stalled is not proven, because the console output of that run was not saved. What the code shows:

- **Retries blocked the event loop (fixed 2026-11-06, now `await asyncio.sleep`).** `LLMActor.call` is `async`, but its back-off used `time.sleep(random.random() * 2**attempt)` (`packages/agentsociety/agentsociety/llm/llm.py:220, 231, 241, 251`). Each failing request freezes its whole actor — one sixth of all LLM traffic on this machine — for up to 2^attempt seconds, across 10 attempts. Under a saturated server with timeouts this would produce exactly a client that goes quiet. This is my leading explanation, not a confirmed one.
- **Real client concurrency is about 600, not 2000.** There are `min(cpu_count, 8)` = 6 LLM actors (`llm.py:266`), each with an httpx pool of 100 connections (`llm.py:110`). The server's running + waiting count plateaus at about 600, which matches.
- **The timeout you pass may not be the one enforced.** `LLMConfig.timeout` is capped at 60 s (`llm.py:35, 81`), but each call also passes its own `timeout` (default 300 s) to the request (`llm.py:194`). I have not checked at runtime which one wins.
- Earlier notes say one agent's unhandled exception ends the whole run; exhausted retries would trigger that. I did not re-verify it today.

## 4. Baseline numbers to plan against

From `logs/2026-10-10` (100 agents, 288 steps, PLGrid LLM Lab, 0 errors):

| Quantity | Value |
|---|---|
| Wall time for one simulated day | 4.51 h |
| Tokens for the day | 27.2 M input, 3.18 M output |
| Tokens per agent per simulated day | about 269 k input, 31 k output |
| Step wall time | median 45 s, max 264 s |
| Mean throughput seen by the simulation | 1,872 tokens/s total, 196 output tokens/s |

Measured on vLLM (2026-11-07, 1,000 agents, 4 simulated morning hours, template status summary, `--max-tokens 2000`): 21.3 M tokens in 57 GPU-minutes. Extrapolated to a full day (afternoon steps are busier than 06:00–08:00, hence the range):

| Agents | A100-hours per simulated day, today | if the GPU is kept full (~10k tok/s) |
|---|---|---|
| 1,000 | about 5–6 | about 3.5 |
| 100,000 | about 550 | about 350 |
| 1,000,000 | about 5,500 | about 3,500 |

The original PLGrid-based projection was 17 / 1,700 / 17,000. With the 5,000 GPU-hour grant that is roughly 900 days of 1,000 agents or 9 days of 100,000 agents today.

Adding GPUs alone still does not reach 1 M agents in reasonable time. Tokens per agent-day has to fall further; that is the subject of `03_speedup_options.md`.

## 5. What to do to assess performance

In order; each step is cheap and tells you whether the next is worth running.

1. **Get one clean run — done 2026-11-06/07** (section 3). No PLGrid comparison at 100 × 12 has been run; the 2026-10-10 full day serves as the behaviour reference.
2. **Blocking back-off: fixed 2026-11-06.** The four `time.sleep` calls are now `await asyncio.sleep`. Three 1,000-agent runs since then completed with 0 retries, so the fix cannot be credited directly; the Oct 25 stall has not recurred.
3. **Saturation point — measured, not swept.** Server throughput is flat from ~100 running requests up to the 256 default and peaks at ~10k tok/s (section 3.3). Lowering `--max-num-seqs` is not worth it for full-day runs: step 0 is the only KV-bound phase and is ~3% of a day.
4. **Client side — not the bottleneck at 1,000 agents.** Only ~2% of run time had no LLM request in flight and the client's median turnaround in the idle tail was 0.01 s. Re-check at 3,000+ agents (step wall time with `vllm:num_requests_waiting` at 0 is the tell).
5. **Climb the ladder: 1,000 done; 3,000 next (section 3.4), then 10,000.** Record for each: output tokens/s, step wall time, tokens per agent per step, errors and guardrail firings, client CPU and memory per agent. Memory per agent is what tells you how much RAM 100 k agents need.
6. **Treat tokens per agent per simulated day as the headline metric.** It is the number that decides feasibility at 100 k–1 M.
7. **Guard fidelity.** Any change that makes a run faster gets a full-day run compared against the 2026-10-10 baseline with `metrics/compare_runs.py`.
8. **Guard diversity (added 2026-11-21).** The same change also gets the diversity indicators of `06_aga_review_and_call_audit.md` section 8.2 (distinct plan targets, repeated targets, emotion-word entropy, distinct step intentions). The plan and trip counts in section 3.5 did not show the narrowing that the static-first prompts caused; these did. Speed-ups must keep every decision with the LLM and must not reuse earlier outputs (constraint at the top of `03_speedup_options.md`).

## 6. Gaps in the tooling

- `throughput_test.py` does not save its console output; use `tee` as above.
- `requests.jsonl` and `steps.csv` are written only when a step finishes, so a run that stalls in step 0 leaves no client-side data at all.
- Client CPU/memory sampling (`client_metrics.csv`) and GPU sampling (`gpu-<job>.csv` on Athena, copy it back by hand) have data from 2026-11-11 on.
- The mobility simulator (`agentsociety-sim-oss`) runs with `-log.level warn` and writes nothing during a stall; there is no per-tick timing of `environment.step`.
- No vLLM path for `run_fullday.sh` (plots have to be generated by hand, section 2).
- `throughput_report.py` works on an incomplete run but reports zeros for all client-side figures.
- **`requests.jsonl` has no call-type label (added 2026-11-21).** Its fields are step, agent, start, latency, input tokens, output tokens, errors. Attributing requests to prompts by token size mislabelled about 5,700 top-level dispatches as emotion updates in `05_prompt_reordering.md` (corrected there). A `call_type` field written by the client would make the call mix exact. Until then: `research_notes/scaling/06_scripts/call_mix.py`, cross-checked against counts in the run log.
- **Prompts and responses are not logged**, not even as a sample, so questions like "does the model copy the example word?" cannot be answered from a finished run.
- **Analysis scripts for the call audit** live in `research_notes/scaling/06_scripts/` (call mix, active agent-steps, latency by call, dispatch consistency, plan sequences, cache replay, diversity baseline). They are not part of `metrics/`.
