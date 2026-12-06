# 07 — A decision-model tier: "LLM-as-Jev" on Bielik, then a smaller trained model

Written 2026-11-29. Planning note only: nothing is implemented, no run was made. Evidence tags as in `03_speedup_options.md`. `pkg/` means `packages/agentsociety/agentsociety/`.

## Status and order

**This is the next performance step after the 3,000-agent run.** Two stages, one at a time:

1. **Stage 1 — LLM-as-Jev on the model we already serve (Bielik-11B on vLLM).** No training. The LLM still makes every decision, so the constraint of `06` §2 is kept.
2. **Stage 2 — a smaller model trained for this.** Only after stage 1 is measured. Train it on Bielik's own stage-1 answers, and accept it with the same comparison as stage 1.

## Idea

Many in-loop calls are only a pick from a fixed set (call mix in `06` §4). For these, do what typed decision models such as TypeSafe AI's Jev do: number the options, ask for **one output token**, read the probability for each option from the logprobs, and **sample** from that distribution. Do not take the argmax, because sampling keeps variety between agents (O1).

- Jev itself is closed (hosted API only, architecture not public), so we do not use it. For the thesis the whole route has to be open-weight and reproducible.
- **Most of the gain is in the harness, not in the weights [INFERRED]:**
  - one token instead of 11–59 (latency is ~155 ms per output token, `06` §4);
  - fixed options, so no parse failures and no fallback paths;
  - a compact state block, which shortens input and is friendly to the prefix cache;
  - several questions asked about one state, which shortens the sequential chain.
- **Why no fine-tuning in stage 1:** today Bielik generates e.g. `{"category": "park"}`, and the choice is made at the token where the option appears. Reading that next-token distribution directly is the same decision, without the surrounding tokens. At temperature 1, sampling from it is what the simulation already does. "Good" here means "matches Bielik's current choices", not a benchmark score. Fine-tuning would change behaviour and tends to narrow output (Kirk et al. 2310.06452; Xiao et al. 2604.24698).

## Candidate calls (counts from `vllm_1000a_4h_nosummary`)

| Call | Share of calls | Output tokens now | Notes |
|---|---|---|---|
| Place analysis, place category, sub-category, website, radius | 35% | 11 | First target. Category and sub-category could be scored as one flattened choice (one chain link fewer) |
| Sub-dispatch | 13.8% | 58 (mostly `reason`) | Good fit |
| Duration | 7.7% | 9 | Score over bins; check the duration distribution |
| Top-level dispatch | 19% | 59 | Not here: B2 in `06` §5.2 removes the call |
| Plan, guidance, chat reply, emotion | — | — | Stay generative |

## Implementation sketch

- A helper next to `atext_request` in `pkg/llm/llm.py`, roughly `achoice(dialog, options) -> probs`. It sends `max_tokens=1` with `logprobs` / `top_logprobs`, both supported by the vLLM chat endpoint, then normalises over the option tokens and samples.
- The call sites switch one at a time (`utils/mobility_block_custom.py`, `utils/other_block_custom.py`, `pkg/agent/dispatcher.py`).
- Stage 2 points the same helper at a second vLLM instance or a small encoder. The call sites do not change.

## Pitfalls to check before trusting it

1. **Text before the choice.** If a prompt lets the model write anything before the choice field, cutting that text changes the decision. Dispatch is fine (`block_name` comes first); check the others.
2. **Tokenisation.** Every option needs a single, distinct token in Bielik's tokenizer. Check two-digit numbers, or use letters. Multi-token labels need sequence scoring.
3. **Format shift.** A bare number instead of JSON can move preferences; `05` showed that layout moves behaviour.
4. **Labels and order.** Jev-style models follow the option's label more than its definition (2609.26758, 2610.02586) and show order effects (2610.19619). Use descriptive labels and shuffle the options per call.
5. **Calibration.** Raw probabilities may need a temperature per question type. A reported example for Laya: calibration error 0.47 → 0.08 (LinkedIn post, unverified).

## Acceptance test (per call type)

Prompts are not logged today (`06`), so turn on prompt logging for a short run first.

- Take about 200 real prompts per call type.
- For each prompt, sample the current generative path about 20 times, and read the `achoice` probabilities once.
- Compare the two: how often the top option agrees, and total variation distance between the distributions.
- Verdict per call type:
  - close: switch;
  - off: fix prompt, labels or tokens (pitfalls 1–4);
  - still off: stay generative.
- Then run the simulation with each switched call type, one per run, checked with `metrics/compare_runs.py` and `06_scripts/diversity_baseline.py` against the noise floor.

Stage 2 uses the same test, with stage-1 Bielik as the reference.

## Stage-2 candidates (open weights; from secondary sources, verify before use)

- **Laya**: a non-generative decision model, Apache-2.0. Based on ModernBERT-large (~421M); there is also a multilingual mmBERT checkpoint (~322M). Not servable through the vLLM chat endpoint.
- **Kev**: Qwen3.5, 0.8B / 4B / 9B.
- **Nimble** (Bespoke Labs): Qwen3.5-9B with a LoRA adapter; recipe and data are open.
- A small Qwen or Bielik model, distilled from Bielik's own stage-1 answers.
- Risk: smaller and fine-tuned models narrow behaviour. 2609.16454 reports that diversity is held only with ≥3k fine-tuning examples (search snippet only).

## Reading list

- Li & Wagle 2026, "LLM-as-Jev", arXiv:2610.02076: training-free option logprobs, plus a LoRA variant. Reported 81.4% → 84.0% on JevBench for Qwen3.5-4B (secondary summary).
- "Evaluating and Benchmarking the System One Model Jev", arXiv:2609.37647.
- "Type-Safe Is Not Error-Free", arXiv:2609.26758; "Labels Override Definitions in Jev-Style Typed Decision Models", arXiv:2610.02586.
- "Are AI Decision Models Biased? A Case Study of Jev", arXiv:2610.19619.
- "Decision Models as Scalable Economic Surrogates that Capture Human Variation", arXiv:2611.05553: decision models closer to human variation than LLMs, which is relevant for O1. The author attribution is unverified.
- J. Li 2026, "Fast Models, Slow Evidence", arXiv:2610.02267: Jev vs Laya at 11 agent decision points; a cost saving corrected from 23.9% to 4.3%. Not opened.
- Ramírez et al., "Cache & Distil", arXiv:2310.13561; Stogiannidis et al., OCaTS, arXiv:2310.13395: student models with defer-when-uncertain, for stage 2.
- Ye et al., "Speculative Actions", arXiv:2510.04371: a lossless alternative, where a fast guess is verified by the LLM.
