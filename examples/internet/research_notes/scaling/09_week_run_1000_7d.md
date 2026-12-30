# 09 — The first week run: 1000 agents, 7 simulated days (1000_7d_2026-12-20)

Status 2026-12-29. Data: `~/thesis_runs/{ares,athena,ctrl}/1000_7d_2026-12-20/` (copied from both clusters' `$SCRATCH`, which purges files). Per-day analysis: `~/thesis_runs/analysis/1000_7d_2026-12-20/` (`findings.md`, `summary.csv`, `day_N/`, `figures/`), made with `metrics/week_drift.py`.

Tags as in the other notes: **[MEASURED]** from the run's files, **[CODE]** read in the source, **[EST]** estimate.

## 1. Run

| | |
|---|---|
| Layout | vLLM 0.32.0, Bielik-11B-v3.0-Instruct, one A100 (Athena job 3649531); simulation on Ares (job 22048636, 8 cores), ssh tunnel via the Athena login node |
| Simulated | 2016 steps of 5 min, Monday 06:00 to Monday 05:55; all steps ran, status `completed`, exit 0 |
| Wall time | 24.0 h (estimate was 39 h; `launch_run.sh` formula too pessimistic) |
| Peak RSS | 15.6 GB of 48 GB requested |
| LLM | 1,259,258 requests; median 2.8 s latency, 55 output / 522 input tokens; prefix-cache hit rate 0.71 |

## 2. Where the time goes [MEASURED]

- **Step time is waiting on the LLM.** The step's LLM span covers 98% of its wall time (median 43 s). Simulation CPU: main process ~4%.
- **Chains, not volume.** 50% of a step's requests have finished after 16 s, 90% after 36 s, 100% after 42 s. Median requests in flight is 37 (p90 139). Peaks hit vLLM's default cap of 256 with up to 50 queued → `MAX_NUM_SEQS=512` is now the default.
- **Per call:** ~20 output tokens/s per request.
- **Follow-up:** speculative decoding (`SPEC=ngram`) is being A/B tested.

## 3. Bug: 42 agents frozen [MEASURED, CODE]

`PlanBlock` accepts a plan with `"steps": []`, because its validation only loops over the steps. The vendored `check_and_update_step` (`pkg/cityagent/societyagent.py:442`) then raises IndexError on every tick before a new plan can be made.

- 42 agents frozen; 31,529 aborted agent-ticks = 1.6% of agent-steps.
- Errors per day rose from 8 (day 0) to 8,689 (day 6), which also accounts for most of the rising guardrail count.
- Fixed 2026-12-20 in `internetagent.py` `check_and_update_step`: an unusable plan is dropped and a new one generated in the same tick.

## 4. Behaviour over the week [MEASURED]

958 agents (frozen ones excluded). Day 0 = Monday 06:00, so days 5-6 are the weekend.

- **No collapse.**
  - Weekdays 1-4 are flat: plans 0.48/agent-hour, distinct sites 435-441, plan-target entropy 3.11-3.13 bits.
  - No agent repeats the previous day's plan sequence (0% every day).
  - Day-to-day overlap: plan targets ~0.6 Jaccard, sites ~0.16.
- **Emotion diversity grows.** "Relief" goes from 70% to 45% of plans; emotion entropy from 1.5 to 2.3 bits.
- **Chat messages:** 97-98% distinct. Distinct-2 (share of distinct word pairs) drifts 0.142→0.125.
- **Weekend effect.** Fewer plans (0.48→0.42), trips (0.27→0.22/agent-hour) and work share (3.4%→2.8%). Agents see the weekday in their prompt (`internetagent.py:297`).
- **Mild weekday trend.** Trips 0.30→0.27/agent-hour and distinct plan targets 65→56 (days 1-4). Watch in a 3-week run.
- **Night activity is too high** (not "no sleep"; see section 5).

## 5. Sleep and night activity (investigated 2026-12-29) [MEASURED, CODE]

**Correction:** the first pass said "agents barely sleep". That was a labelling artifact. The status `action` is the step *intention*, not the block that ran it.
- All sleep-like steps go to OtherBlock ("Prepare for sleep" 5,492×, "Sleep" 5,739×, "Prepare for bed" 1,206×). Its LLM sub-dispatch then picks SleepBlock or OtherNoneBlock.
- Whichever step the LLM routes to SleepBlock gets a full night from `TIME_AWARE_SLEEP_PROMPT` (6-9 h, `utils/prompts.py:220`). Often that is the "Prepare for …" step, and the "Sleep" step that follows at 08:35 lasts 5 min.
- Counting the longest unbroken step per agent-night (days 1-5): median 8.9 h; durations p10/p50/p90 6.0/8.9/9.0 h. They sit at the prompt's 6-9 h range.

**Real problem: bedtimes spread widely, and early sleepers wake at night.**
- Bedtime p10/p25/p50/p75/p90 = 19:48 / 21:42 / 23:30 / 01:18 / 03:24. Wake time p10/p50/p90 = 02:12 / 07:54 / 11:24.
- Agent-nights (5,000): 54% wake 05-10, 22% wake before 05:00, 17% wake after 10:00, 7% have no block of ≥3 h.
- Plans started 01:00-05:00 (days 1-6, 3,981 plans, 851 agents): needs hungry 25%, safe 22%, whatever 21%, social 21%, tired 11%. Targets: Eat at home 913, Contact with friends 817, Work 562, Sleep at home 451.

**Mechanism [CODE]**
- **Bedtime comes from a threshold, not the clock.** The current need is chosen by a fixed rule, `pkg/cityagent/blocks/needs_block.py:337` `determine_current_need`: hungry > tired > need_work > safe > social. Satisfaction values decay at constant hourly rates (hunger 0.15/h, energy 0.08/h, safety 0.05/h, social 0.1/h) with no time of day. "tired" (energy ≤ 0.2) is the only path to a sleep plan.
- **The sleep prompt asks for a duration in minutes.** So a 20:00 bedtime gives a 02:00-05:00 wake-up.
- **Waking agents are hungry.** Hunger has decayed by 0.15/h through the night, so the first need is "hungry", then "safe" / "social".
- **The LLM cannot choose to go back to sleep.** The guidance step only offers the options of the selected need; sleep is not among them unless the need is "tired".
- **Sleep steps inside other plans are unprotected.** When the plan's need is "whatever"/"safe", a hunger/energy threshold crossing can interrupt the plan at the next step boundary. Only hungry/tired plans are protected.

**Fix options (each decision stays with the LLM):**
1. Sleep prompt asks for a *wake-up clock time* (with weekday, occupation and bedtime in context) instead of minutes. Duration = wake − now. Smallest change, and targets the 22% early wake-ups.
2. At night (e.g. 23:00-05:00), offer "Sleep at home" among the guidance options for every need, so a woken agent may choose to go back to sleep.
3. Circadian decay (energy faster in the evening, hunger slower while asleep). A model-parameter change; needs a citation for the rates.
4. Analysis: classify sleep by the block that ran the step (log the sub-dispatch) rather than by the intention text.

**Speed-up from fixing nights [EST]:**
- 00:00-06:00 is 16% of wall time. Night steps take 27 s with ~230 calls; day steps take 55 s with ~950 calls.
- A night step is bounded by the longest per-agent call chain (median 9 calls, 18 s summed latency), not by the call count.
- Cutting night-awake agents from ~25% to ~8% would save maybe 6-10 s per night step: ~1 h per simulated week (~4-5%).
- Worth doing for fidelity; it is not the lever for the 2× target.

**Decision 2026-12-29:** the night behaviour is accepted as is. The spread of bedtimes and night wakers gives diversity, nobody wakes at an implausible hour like 20:30, and waking up hungry is reasonable. Fixes 1 and 2 are rejected as too invasive.

### 5.1 Energy model check (for the "16 hours awake" idea) [MEASURED]

- **Awake time already averages about 16 h.** Measured from the end of one night's main sleep (longest block ≥3 h starting 18:00-12:00) to the start of the next: p10/p25/p50/p75/p90 = 11.1 / 12.9 / **15.8** / 18.4 / 21.7 h (n = 5,142). Shares: 17% under 12 h, 54% 12-18 h, 29% 18 h or more.
- **Why the fixed decay alone would give less.** Decay alone would give (1.0 − 0.2) / 0.08 = 10 h. The LLM satisfaction evaluator rewrites energy after every plan, by a median of −0.067 per plan that is not a sleep plan (p10 −0.19, p90 +0.06), and that changes the arithmetic.
- **Energy after a "tired" plan:** median 1.0, but p10 0.07. About 10% of sleep plans leave energy unrestored, so the next "tired" comes almost at once.
- **Conclusion.** Changing `alpha_D` (0.08/h, hard-coded in `needs_block.py:158`) would move the mean, which is already about right. The spread comes from the per-plan LLM evaluation, not the decay rate. If the spread becomes a problem, look first at the ~10% of sleeps that do not restore energy.

### 5.2 For discussion with the thesis supervisor

- **Circadian need decay.** Make the decay rates follow the time of day, e.g. hunger falling more slowly during sleep and energy falling faster late in the evening. The rates are model parameters, not LLM decisions, so the thesis would need a literature source for them. The current values (0.15 / 0.08 / 0.05 / 0.1 per hour, thresholds 0.2 / 0.2 / 0.2 / 0.3) are the AgentSociety defaults, and no source for them is given in the code.
