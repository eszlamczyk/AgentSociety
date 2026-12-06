#!/bin/bash
# Run on the Athena login node:  ./submit_vllm.sh [--prefetch]
#   --prefetch  download the model here first (use if compute nodes have no
#               internet; the login node kills memory-heavy processes, so the
#               default is to download inside the job).
# Account defaults to the one in athena_vllm.sbatch; override: ACCOUNT=<x>-gpu-a100 ./submit_vllm.sh
# Walltime defaults to the one in athena_vllm.sbatch; override: TIME=06:00:00 ./submit_vllm.sh
set -euo pipefail
cd "$(dirname "$0")"
ACCOUNT=${ACCOUNT:-$(sed -n 's/^#SBATCH --account=//p' athena_vllm.sbatch)}
MODEL=${MODEL:-speakleash/Bielik-11B-v3.0-Instruct}

if ! sacctmgr -nP show assoc user="$USER" format=account | grep -qx "$ACCOUNT"; then
    echo "account '$ACCOUNT' is not yours; valid ones:"; sacctmgr -nP show assoc user="$USER" format=account
    exit 1
fi
sbatch -A "$ACCOUNT" --test-only athena_vllm.sbatch >/dev/null 2>&1 \
    || { echo "sbatch rejects athena_vllm.sbatch:"; sbatch -A "$ACCOUNT" --test-only athena_vllm.sbatch; exit 1; }

if [ ! -s "$HOME/.vllm_api_key" ]; then
    (umask 077; openssl rand -hex 24 > "$HOME/.vllm_api_key")
fi

if [ "${1:-}" = "--prefetch" ]; then
    # Lightweight single-stream download to stay under the login-node memory cap.
    export HF_HUB_CACHE=$SCRATCH/vllm-bielik/hf-cache HF_HUB_DISABLE_XET=1
    command -v hf >/dev/null || { echo "need 'hf' (pip install --user huggingface_hub)"; exit 1; }
    hf download "$MODEL" --max-workers 1
fi

rm -f "$HOME/.vllm_endpoint"
sbatch -A "$ACCOUNT" ${TIME:+-t "$TIME"} --export=ALL,MODEL="$MODEL" athena_vllm.sbatch
echo "watch: squeue --me --start ; tail -f $(pwd)/vllm-<jobid>.log"
