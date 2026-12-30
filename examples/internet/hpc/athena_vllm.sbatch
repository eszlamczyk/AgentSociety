#!/bin/bash
# vLLM OpenAI-compatible server for Bielik on one Athena A100 (40 GB).
# Submit with ./submit_vllm.sh (creates the API key, optional model prefetch),
# or let launch_run.sh (two-job layout) submit it with RUN_DIR and CTRL_DIR set.
#
# Optional environment (launch_run.sh sets them):
#   RUN_DIR          write GPU samples here instead of the cwd (Athena $SCRATCH)
#   CTRL_DIR         control dir on group storage (/net/pr2), visible from Ares:
#                    we write endpoint, api_key, vllm_ready and, on exit,
#                    gpu_ended; the simulation writes sim_done, which stops us
#   CLIENT_WAIT_MIN  stop if no prompt token was served this long after the
#                    server is ready (the simulation never came; default 90)
#   IDLE_MIN         stop if no new prompt token for this long after the first
#                    one (the simulation died without cancelling us; default 60)
#   0 disables either watchdog.
#SBATCH --account=plggrafyllm1-gpu-a100
#SBATCH -p plgrid-gpu-a100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
# Sized for throughput_test.py's default (1000 agents x 48 steps took 58 min on
# 2026-11-07) or 3000 agents x 24 steps (est. ~1.5 h incl. a ~35 min step 0),
# plus startup. Longer runs: TIME=HH:MM:SS ./submit_vllm.sh
#SBATCH -t 03:30:00
#SBATCH -J vllm-bielik
#SBATCH -o vllm-%j.log
set -euo pipefail

CTRL_DIR=${CTRL_DIR:-}
VLLM=
on_exit() {
    rc=$?
    if [ -n "$VLLM" ]; then kill "$VLLM" 2>/dev/null || true; wait "$VLLM" 2>/dev/null || true; fi
    [ -n "$CTRL_DIR" ] && echo "exit $rc $(date -Is)" > "$CTRL_DIR/gpu_ended"
}
trap on_exit EXIT
trap 'exit 143' TERM INT
if [ -n "$CTRL_DIR" ]; then
    mkdir -p "$CTRL_DIR" && chmod 700 "$CTRL_DIR"
    # The simulation reads the key here (group storage; the dir is ours only).
    (umask 077; cp "$HOME/.vllm_api_key" "$CTRL_DIR/api_key")
fi

MODEL=${MODEL:-speakleash/Bielik-11B-v3.0-Instruct}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-8192}
# Scheduler token budget per step. The traffic is ~8 prompt tokens per generated
# token and the card sat at ~10k tok/s with 160-256 requests running, so this
# is the first knob to try for prefill throughput (vLLM docs: >8192 for
# throughput). Under test from 2026-11-08; MAX_BATCHED_TOKENS=2048 for the
# documented default. The run's value is recorded in the log line below.
MAX_BATCHED_TOKENS=${MAX_BATCHED_TOKENS:-16384}
# Cap on requests in flight. vLLM 0.32's default (256 on A100) was hit in the
# 1000_7d_2026-12-20 peaks with up to 50 requests queued; median load was 37.
MAX_NUM_SEQS=${MAX_NUM_SEQS:-512}
# Speculative decoding, off unless set. SPEC=ngram uses prompt lookup; the
# standard rejection sampler keeps the output distribution (vLLM docs,
# "Lossless guarantees"), pinned explicitly so a changed default cannot relax
# it. SPEC_CONFIG overrides with raw JSON.
SPEC=${SPEC:-}
case "$SPEC" in
    "") SPEC_CONFIG=${SPEC_CONFIG:-} ;;
    ngram) SPEC_CONFIG=${SPEC_CONFIG:-'{"method":"ngram","num_speculative_tokens":4,"prompt_lookup_min":2,"prompt_lookup_max":5,"rejection_sample_method":"standard"}'} ;;
    # ngram only when the batch is small (the end-of-step tail, where long
    # generations sit on the critical path). 1000_4h_2026-12-29: static ngram
    # cut long requests 14.1 -> 10.1 s but slowed 30-60-token ones 4.1 -> 6.9 s
    # at ~100 running. The schedule is applied by the scheduler, so any method.
    ngram_dyn) SPEC_CONFIG=${SPEC_CONFIG:-'{"method":"ngram","num_speculative_tokens":4,"prompt_lookup_min":2,"prompt_lookup_max":5,"rejection_sample_method":"standard","num_speculative_tokens_per_batch_size":[[1,32,4],[33,96,2],[97,512,0]]}'} ;;
    *) echo "unknown SPEC=$SPEC" >&2; exit 2 ;;
esac
SPEC_ARGS=()
[ -n "$SPEC_CONFIG" ] && SPEC_ARGS=(--speculative-config "$SPEC_CONFIG")
# Pinned: every benchmark so far (2026-11-06..11) ran on 0.32.0. A mismatching
# venv (e.g. re-created after a $SCRATCH purge) is rebuilt with this version.
VLLM_SPEC=${VLLM_SPEC:-vllm==0.32.0}
CLIENT_WAIT_MIN=${CLIENT_WAIT_MIN:-90}
IDLE_MIN=${IDLE_MIN:-60}
BASE=$SCRATCH/vllm-bielik

# Everything heavy lives on $SCRATCH ($HOME is 10 GB). $SCRATCH purges files
# older than 30 days, so both steps below are idempotent re-creates.
export HF_HUB_CACHE=$BASE/hf-cache
export UV_CACHE_DIR=$BASE/uv-cache
export UV_PYTHON_INSTALL_DIR=$BASE/uv-python
export VLLM_CACHE_ROOT=$BASE/vllm-cache
export XDG_CACHE_HOME=$BASE/xdg-cache
# XDG_CACHE_HOME also moves the default HF token path; keep reading the one in $HOME.
export HF_TOKEN_PATH=$HOME/.cache/huggingface/token
mkdir -p "$BASE"

if ! command -v uv >/dev/null; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH=$HOME/.local/bin:$PATH
fi
WANT=${VLLM_SPEC#*==}
HAVE=$("$BASE/venv/bin/python" -c 'import importlib.metadata as m; print(m.version("vllm"))' 2>/dev/null || true)
if [ ! -x "$BASE/venv/bin/vllm" ] || { [ "$WANT" != "$VLLM_SPEC" ] && [ "$HAVE" != "$WANT" ]; }; then
    echo "[setup] installing $VLLM_SPEC (found: ${HAVE:-none})"
    rm -rf "$BASE/venv"
    uv venv --python 3.12 "$BASE/venv"
    uv pip install --python "$BASE/venv/bin/python" "$VLLM_SPEC"
fi
source "$BASE/venv/bin/activate"
# A PATH dir on the compute nodes is not searchable, so a lookup of any missing
# tool fails with PermissionError instead of FileNotFoundError, which torch and
# FlashInfer don't handle. Keep only searchable dirs, and put the CUDA toolkit
# that the vLLM wheels ship first (torch.compile runs `nvcc --version`).
P=; for d in ${PATH//:/ }; do [ -x "$d" ] && P=${P:+$P:}$d; done
export CUDA_HOME=$(ls -d "$BASE"/venv/lib/python3*/site-packages/nvidia/cu13)
export PATH=$CUDA_HOME/bin:$P
# FlashInfer's sampler JIT-builds with ninja, which isn't installed; use vLLM's own.
export VLLM_USE_FLASHINFER_SAMPLER=0

# No-op when the snapshot is already complete (e.g. prefetched by submit_vllm.sh).
# Gated repo: needs `hf auth login` once on the login node (token in $HF_TOKEN_PATH).
hf download "$MODEL"

PORT=$(( 8000 + RANDOM % 2000 ))
NODE_IP=$(hostname -i | awk '{print $1}')
OUT=${RUN_DIR:-.}
mkdir -p "$OUT"
ENDPOINT_FILE=${CTRL_DIR:+$CTRL_DIR/endpoint}
ENDPOINT_FILE=${ENDPOINT_FILE:-$HOME/.vllm_endpoint}
echo "$NODE_IP $PORT $SLURM_JOB_ID" > "$ENDPOINT_FILE"
echo "[endpoint] $(hostname) $NODE_IP:$PORT  (job $SLURM_JOB_ID) -> $ENDPOINT_FILE"
echo "[config] vllm=$("$BASE/venv/bin/python" -c 'import vllm; print(vllm.__version__)') max_model_len=$MAX_MODEL_LEN max_num_batched_tokens=$MAX_BATCHED_TOKENS max_num_seqs=$MAX_NUM_SEQS spec_config=${SPEC_CONFIG:-none}"

export HF_HUB_OFFLINE=1
# SM utilisation, memory and power every 5 s, next to the job log. vLLM's own
# /metrics only give proxies (running requests, KV usage, token counters).
nvidia-smi --query-gpu=timestamp,utilization.gpu,utilization.memory,memory.used,power.draw \
    --format=csv,noheader,nounits -l 5 > "$OUT/gpu-$SLURM_JOB_ID.csv" &
# Agents force named tool calls (tool_choice={"type":"function",...}); vLLM
# rejects those with HTTP 400 unless a tool-call parser is set. Bielik's
# template is plain ChatML with no tool tokens, and for named calls vLLM
# constrains the arguments to the schema, so the parser choice barely matters.
vllm serve "$MODEL" --served-model-name "$MODEL" \
    --host "$NODE_IP" --port "$PORT" \
    --api-key "$(cat "$HOME/.vllm_api_key")" \
    --max-model-len "$MAX_MODEL_LEN" \
    --max-num-batched-tokens "$MAX_BATCHED_TOKENS" \
    --max-num-seqs "$MAX_NUM_SEQS" "${SPEC_ARGS[@]}" \
    --gpu-memory-utilization 0.92 \
    --enable-prefix-caching \
    --enable-auto-tool-choice --tool-call-parser hermes &
VLLM=$!

# Readiness marker for the simulation job, then the watchdogs, so a simulation
# that finished, never started, or died silently doesn't burn GPU hours.
URL=http://$NODE_IP:$PORT
AUTH="Authorization: Bearer $(cat "$HOME/.vllm_api_key")"
until curl -sf -o /dev/null -H "$AUTH" "$URL/v1/models"; do
    kill -0 $VLLM 2>/dev/null || { echo "[watchdog] vllm exited before becoming ready"; exit 1; }
    sleep 10
done
echo "[ready] $(date -Is)"
[ -n "$CTRL_DIR" ] && date -Is > "$CTRL_DIR/vllm_ready"
prompt_tokens() {
    local m; m=$(curl -sf -m 20 -H "$AUTH" "$URL/metrics") || return 1
    awk '/^vllm:prompt_tokens_total/ {s+=$NF} END {printf "%d", s}' <<<"$m"
}
last=0; last_change=$(date +%s); ready_at=$last_change
while kill -0 $VLLM 2>/dev/null; do
    sleep 60
    if [ -n "$CTRL_DIR" ] && [ -f "$CTRL_DIR/sim_done" ]; then
        echo "[watchdog] simulation finished ($(cat "$CTRL_DIR/sim_done")); stopping"; exit 0
    fi
    now=$(date +%s); cur=$(prompt_tokens || echo "$last")
    if [ "${cur:-0}" -gt "$last" ]; then last=$cur; last_change=$now; continue; fi
    if [ "$last" -eq 0 ] && [ "$CLIENT_WAIT_MIN" -gt 0 ] && [ $(( now - ready_at )) -ge $(( CLIENT_WAIT_MIN * 60 )) ]; then
        echo "[watchdog] no request in ${CLIENT_WAIT_MIN} min since ready; stopping"; exit 3
    fi
    if [ "$last" -gt 0 ] && [ "$IDLE_MIN" -gt 0 ] && [ $(( now - last_change )) -ge $(( IDLE_MIN * 60 )) ]; then
        echo "[watchdog] no new prompt tokens for ${IDLE_MIN} min; stopping"; exit 4
    fi
done
wait $VLLM
