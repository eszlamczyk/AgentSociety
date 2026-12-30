# 10. Speculative decoding A/B (ngram), 1,000 agents, 4 h

Date: 2026-12-30. Data: `~/thesis_runs/{ares,athena}/1000_4h_2026-12-29` (B,
`SPEC=ngram`) and `1000_4h_2026-12-30` (A, no speculation). Both use
`MAX_NUM_SEQS=512`, the same code (commit 888e67e plus the same uncommitted
diff, including the frozen-agent fix from note 09) and 48 steps from 06:00. Reference: the
first 48 steps of `1000_7d_2026-12-20` (no speculation, max-num-seqs 256).
Analysis: `~/thesis_runs/analysis/ab_spec_2026-12-30/` (`metrics/ab_compare.py`).

The first A run (`1000_4h_2026-12-29_2`) never ran: its GPU job queued 17 h on
Athena and the simulation job hit its 13:23 h walltime while waiting. The rerun
used `SIM_TIME=36:00:00`.

## 1. Speed

| | ref (week, steps 0-47) | A: off | B: ngram |
|---|---|---|---|
| step 0 (s) | 374 | 356 | 376 |
| steps 1-47, sum (s) | 2,376 | 2,316 | 2,204 |
| steps 1-47, mean / p90 (s) | 50.6 / 70.8 | 49.3 / 66.4 | 46.9 / 62.0 |
| request latency p50 / p90 (s) | 3.50 / 8.94 | 3.40 / 8.65 | 4.65 / 12.27 |
| running requests, median | n/a | 52 | 101 |

- ngram makes steps 1-47 **4.8% faster** than A, which is about 1.2 h on a 24 h week.
- max-num-seqs 512 alone (A vs ref) gives 2.5%. Part of that may be run-to-run
  noise.
- Acceptance is low: 18.1% of draft tokens are accepted, which is 0.69
  tokens per draft, or about 1.7 tokens per forward pass instead of 1.
- The gain is uneven, as latency by output length shows:

| output tokens | A p50 (s) | B p50 (s) |
|---|---|---|
| < 30 | 1.00 | 0.98 |
| 30-60 | 4.07 | 6.89 |
| 60-120 | 6.13 | 8.68 |
| 120-250 | 6.64 | 9.70 |
| >= 250 | 14.12 | 10.05 |

Long generations, which sit on the critical path at the end of a step, get
faster. Everything mid-length gets slower, because checking drafts costs GPU
compute while about 100 requests share the batch. Per-request latency rises
37%, but step time falls because a step waits for its longest chain.

## 2. Diversity: no measurable effect

`rejection_sample_method: standard` is lossless in theory (the output
distribution equals the target model's). Measured on 06:00-10:00, A vs B
differs no more than A vs the reference run, which is plain run-to-run noise at
temperature 1:

| Jensen-Shannon distance | ref vs A | ref vs B | A vs B |
|---|---|---|---|
| plan target | 0.116 | 0.119 | 0.118 |
| need | 0.020 | 0.017 | 0.022 |
| emotion | 0.055 | 0.055 | 0.050 |
| plan length (n_steps) | 0.045 | 0.049 | 0.061 |
| website | 0.150 | 0.148 | 0.144 |
| activity group | 0.022 | 0.016 | 0.023 |
| output length | 0.015 | 0.015 | 0.018 |
| same first plan target (share of agents) | 0.597 | 0.588 | 0.590 |

The scalars (distinct targets and sites, entropies, message distinct-2, output
tokens p50/p90 = 46/122 in all three) are within the same spread.

The one outlier is device type (B 0.033 against both others, against
0.004 between them). It is not caused by the LLM. Device ownership is drawn at
start-up with unseeded `random` (`utils/ict_devices.py:206`), and B's agents
happened to own 430 desktops and 57 tablets, against 482 and 37 in A. If
runs must be comparable on device mix, seed that draw.

Two method pitfalls, both handled in `ab_compare.py`:

- A plan is logged when it finishes, stamped with its start time. A 4 h run
  never logs plans still running at 10:00, while a longer run does. Counting the
  reference naively gave 0.76 plans per agent-hour against 0.50, a gap that is
  purely a logging artefact. Plans are now counted only if logged before the
  window's last step ended.
- The frozen-agent fix works: neither A/B run printed a `tick aborted` line
  or a `dropping unusable plan` line in 48 steps. The week run had 42 frozen
  agents by then, which are excluded from the reference.

## 3. Next: speculate only on small batches

vLLM 0.32 supports `num_speculative_tokens_per_batch_size`. The scheduler picks
the number of draft tokens from the current batch size, independent of the draft
method; this is `scheduler.py:1486` in the installed version. Athena uses the V2
model runner, so full CUDA graphs stay on. The vLLM docs list only Eagle, Eagle-3
and DFlash as tested, so ngram needs a run to confirm.

`SPEC=ngram_dyn` in `athena_vllm.sbatch` uses `[[1,32,4],[33,96,2],[97,512,0]]`,
which means 4 drafts at 32 or fewer running requests, 2 at 33-96, and none above
96. Expected result: the same long-request gain without the mid-length slowdown.
Run it as `1000_4h` and compare with A, using the same `ab_compare.py` diversity
check.

Result in section 4: 14.5%, not single digits. That still leaves the week at
about 20 h, so the 12 h/week target also needs the call merges (note 06).

## 4. Result: `SPEC=ngram_dyn` (run C, `1000_4h_2026-12-30_2`)

Same code and settings as A and B. The vLLM log confirms the config, the V2
model runner, and FULL plus PIECEWISE CUDA graphs (no override). No frozen agents. Analysis:
`~/thesis_runs/analysis/ab_spec_dyn_2026-12-30/`.

| | A: off | B: ngram | C: ngram_dyn |
|---|---|---|---|
| steps 1-47, sum (s) | 2,316 | 2,204 (-4.8%) | **1,981 (-14.5%)** |
| steps 1-47, mean / p90 (s) | 49.3 / 66.4 | 46.9 / 62.0 | 42.1 / 49.1 |
| request latency p50 / p90 (s) | 3.40 / 8.65 | 4.65 / 12.27 | 3.55 / 8.71 |
| running requests, median | 52 | 101 | 60 |
| draft acceptance | n/a | 18.1% | 29.2% |
| p50 latency, 30-60 output tokens (s) | 4.07 | 6.89 | 4.22 |
| p50 latency, >= 250 output tokens (s) | 14.11 | 10.05 | 10.98 |

The schedule does what it was meant to do. Mid-length requests are back to
their speed without speculation, most of the long-request gain remains, and
the p90 step time falls by 26%. Night steps run with smaller batches, so
speculation is active more often there. The gain over a full week is
probably at least this large, but that is not yet measured.

Diversity is unchanged. C is not narrower on any scalar: it has 48 distinct
plan targets (A 40, B 47), the same entropies, message distinct-2 of 0.269
(A 0.250), and output tokens p50/p90 of 46/122. Its Jensen-Shannon distance on plan
targets is a little higher (0.13-0.14, against 0.12 for the other pairs). The
top targets all sit within the A-B spread (Work 0.585, against 0.554-0.578), so
the extra distance comes from the tail of rare targets, which is noisy at about 2,000
plans per run. Need shares match A to within 0.01.

Caveat: there is one run per configuration. A second seed of A would put a
number on the noise.

## 5. Follow-ups made 2026-12-31

- `SPEC=ngram_dyn` is now the default in `launch_run.sh`. Pass `SPEC=` (empty)
  to turn speculation off.
- Device ownership is seeded per agent: `random.Random("devices:<DEVICE_SEED>:<id>")`,
  with `DEVICE_SEED` defaulting to 0. Runs started from 2026-12-31 have the same
  device mix; runs before that do not.
- The walltime estimate is now 10 s + 30 s per 1,000 agents per step, x1.25.
  That gives 28.5 h for 1000 x 7d, where the old formula gave 39 h. The simulation
  job's queue slack went from 12 h to 24 h.
