#!/bin/bash
# vLLM OpenAI-compatible server for Bielik on one Athena A100 (40 GB).
# Submit with ./submit_vllm.sh (creates the API key, optional model prefetch).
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

MODEL=${MODEL:-speakleash/Bielik-11B-v3.0-Instruct}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-8192}
# Scheduler token budget per step. The traffic is ~8 prompt tokens per generated
# token and the card sat at ~10k tok/s with 160-256 requests running, so this
# is the first knob to try for prefill throughput (vLLM docs: >8192 for
# throughput). Under test from 2026-11-08; MAX_BATCHED_TOKENS=2048 for the
# documented default. The run's value is recorded in the log line below.
MAX_BATCHED_TOKENS=${MAX_BATCHED_TOKENS:-16384}
VLLM_SPEC=${VLLM_SPEC:-vllm}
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
if [ ! -x "$BASE/venv/bin/vllm" ]; then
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
echo "$NODE_IP $PORT $SLURM_JOB_ID" > "$HOME/.vllm_endpoint"
echo "[endpoint] $(hostname) $NODE_IP:$PORT  (job $SLURM_JOB_ID)"
echo "[config] max_model_len=$MAX_MODEL_LEN max_num_batched_tokens=$MAX_BATCHED_TOKENS"

export HF_HUB_OFFLINE=1
# SM utilisation, memory and power every 5 s, next to the job log. vLLM's own
# /metrics only give proxies (running requests, KV usage, token counters).
nvidia-smi --query-gpu=timestamp,utilization.gpu,utilization.memory,memory.used,power.draw \
    --format=csv,noheader,nounits -l 5 > "gpu-$SLURM_JOB_ID.csv" &
# Agents force named tool calls (tool_choice={"type":"function",...}); vLLM
# rejects those with HTTP 400 unless a tool-call parser is set. Bielik's
# template is plain ChatML with no tool tokens, and for named calls vLLM
# constrains the arguments to the schema, so the parser choice barely matters.
exec vllm serve "$MODEL" --served-model-name "$MODEL" \
    --host "$NODE_IP" --port "$PORT" \
    --api-key "$(cat "$HOME/.vllm_api_key")" \
    --max-model-len "$MAX_MODEL_LEN" \
    --max-num-batched-tokens "$MAX_BATCHED_TOKENS" \
    --gpu-memory-utilization 0.92 \
    --enable-prefix-caching \
    --enable-auto-tool-choice --tool-call-parser hermes
