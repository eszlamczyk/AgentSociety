#!/bin/bash
# CPU half of the two-job layout: the simulation on one Ares node, talking to
# the vLLM job on Athena (athena_vllm.sbatch) through an SSH tunnel via the
# Athena login node. Athena itself is GPU-only ("workloads not using GPUs will
# result in account suspension"), so this must not be submitted there.
#
# UNTESTED. Assumptions to confirm on the first run (the job fails fast with a
# message if one does not hold):
#   - the grant has a -cpu allocation on Ares (check: hpc-grants)
#   - an Ares compute node can ssh to the Athena login node without a prompt
#   - the repo and its .venv exist on Ares at $REPO
#
# Submit on the Ares login node, after the Athena job is serving:
#   sbatch ares_sim.sbatch
#   AGENTS=100 STEPS=2 sbatch -t 00:30:00 ares_sim.sbatch      # smoke test
#SBATCH --account=plggrafyllm1-cpu
#SBATCH -p plgrid
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --mem=184800M
#SBATCH -t 04:00:00
#SBATCH -J sim-internet
#SBATCH -o sim-%j.log
set -euo pipefail

REPO=${REPO:-$HOME/AgentSociety}
ATHENA=${ATHENA:-athena.cyfronet.pl}
AGENTS=${AGENTS:-1000}
STEPS=${STEPS:-48}
CONCURRENCY=${CONCURRENCY:-256}
SIM=$REPO/examples/internet
PY=$REPO/.venv/bin/python
SSH=(ssh -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=60)

[ -x "$PY" ] || { echo "no venv at $PY; set REPO=<checkout with .venv>"; exit 1; }
"${SSH[@]}" "$ATHENA" true \
    || { echo "cannot ssh from $(hostname) to $ATHENA without a prompt"; exit 1; }

read -r NODE_IP PORT JOB < <("${SSH[@]}" "$ATHENA" 'cat ~/.vllm_endpoint 2>/dev/null') || true
[ -n "${PORT:-}" ] || { echo "no ~/.vllm_endpoint on $ATHENA; is the vLLM job running?"; exit 1; }
# throughput_test.py --backend vllm reads the key from here.
(umask 077; "${SSH[@]}" "$ATHENA" 'cat ~/.vllm_api_key' > "$SIM/hpc/.vllm_api_key")

# The node may be shared, so don't assume 8000 is free.
LOCAL_PORT=$(( 20000 + RANDOM % 20000 ))
"${SSH[@]}" -o ExitOnForwardFailure=yes -N -L "$LOCAL_PORT:$NODE_IP:$PORT" "$ATHENA" &
TUNNEL=$!
trap 'kill $TUNNEL 2>/dev/null' EXIT
BASE_URL=http://localhost:$LOCAL_PORT/v1
for _ in $(seq 30); do
    curl -sf -o /dev/null -H "Authorization: Bearer $(cat "$SIM/hpc/.vllm_api_key")" "$BASE_URL/models" && break
    kill -0 $TUNNEL 2>/dev/null || { echo "tunnel to $ATHENA exited"; exit 1; }
    sleep 1
done
echo "[tunnel] $(hostname):$LOCAL_PORT -> $ATHENA -> $NODE_IP:$PORT (Athena job $JOB)"

cd "$SIM"
"$PY" throughput_test.py --backend vllm --base-url "$BASE_URL" \
    --agents "$AGENTS" --steps "$STEPS" --concurrency "$CONCURRENCY" \
    --label "$(date +%Y-%m-%d_%H%M)_ares_${AGENTS}a"
