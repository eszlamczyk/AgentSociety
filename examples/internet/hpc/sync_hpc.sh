#!/bin/bash
# Run locally: push the code to Ares (simulation) and the vLLM scripts to
# Athena. Uses the `ares` / `athena` aliases from ~/.ssh/config.
#   hpc/sync_hpc.sh
# Run outputs, real data, secrets (.env, API key) and the local venv are not
# sent. The remote ~/AgentSociety is replaced as a whole, so this refuses to
# run while a simulation job is queued or running on Ares.
set -euo pipefail
REPO=$(cd "$(dirname "$0")/../../.." && pwd)
ARES=${ARES:-ares}
ATHENA=${ATHENA:-athena}

busy=$(ssh "$ARES" 'squeue --me -h -o "%i %j %T" | grep " sim-" || true')
[ -z "$busy" ] || { echo "simulation job(s) on Ares, not syncing:"; echo "$busy"; exit 1; }

EI=./examples/internet
tar -C "$REPO" -czf - \
    --exclude=./.git --exclude=./.venv --exclude=./frontend --exclude=./docs --exclude=./cache \
    --exclude='__pycache__' --exclude='.env' --exclude=$EI/hpc/.vllm_api_key \
    --exclude=$EI/logs --exclude=$EI/archive --exclude=$EI/real_data --exclude="$EI/part1_archive*" \
    --exclude=$EI/internet_logs --exclude=$EI/plan_logs --exclude=$EI/position_logs \
    --exclude=$EI/agentsociety_data/sqlite.db --exclude=$EI/agentsociety_data/exps \
    --exclude=$EI/metrics/output \
    . | ssh "$ARES" 'set -e; rm -rf AgentSociety.new; mkdir AgentSociety.new; tar -xzf - -C AgentSociety.new
                     rm -rf AgentSociety; mv AgentSociety.new AgentSociety'

# Which code a run used: launch_run.sh copies these into the run dir.
{
    echo "commit=$(git -C "$REPO" rev-parse HEAD)"
    echo "dirty=$(git -C "$REPO" diff --quiet HEAD && echo false || echo true)"
    echo "synced_at=$(date -Is)"
} | ssh "$ARES" 'cat > AgentSociety/examples/internet/hpc/SYNCED_FROM'
git -C "$REPO" diff HEAD | ssh "$ARES" 'cat > AgentSociety/examples/internet/hpc/SYNCED_FROM.diff'

ssh "$ATHENA" 'mkdir -p vllm-hpc'
tar -C "$REPO/examples/internet/hpc" -cf - athena_vllm.sbatch submit_vllm.sh | ssh "$ATHENA" 'tar -xf - -C vllm-hpc'
echo "synced: $ARES:~/AgentSociety ($(ssh "$ARES" 'du -sh AgentSociety | cut -f1')), $ATHENA:~/vllm-hpc"
