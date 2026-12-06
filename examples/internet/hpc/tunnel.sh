#!/bin/bash
# Run locally:  ./tunnel.sh [local_port]
# Forwards localhost:<local_port> -> <compute node>:<port> through the login node.
# Uses the `athena` host alias from ~/.ssh/config (user + IdentityFile live there);
# override with SSH_HOST=<alias or user@host>.
set -euo pipefail
SSH_HOST=${SSH_HOST:-athena}
LOCAL_PORT=${1:-8000}

# One authenticated connection, reused by the three ssh calls below.
CTL=$(mktemp -u /tmp/vllm-tunnel-XXXXXX)
SSH=(ssh -o ControlPath="$CTL")
ssh -o ControlMaster=yes -o ControlPersist=yes -o ControlPath="$CTL" \
    -o ServerAliveInterval=60 -fN "$SSH_HOST"
trap '"${SSH[@]}" -O exit "$SSH_HOST" 2>/dev/null' EXIT

read -r NODE_IP PORT JOB < <("${SSH[@]}" "$SSH_HOST" 'cat ~/.vllm_endpoint 2>/dev/null') || true
[ -n "${PORT:-}" ] || { echo "no endpoint yet; is the job running? (squeue --me)"; exit 1; }
# throughput_test.py --backend vllm reads the key from here.
(umask 077; "${SSH[@]}" "$SSH_HOST" 'cat ~/.vllm_api_key' > "$(dirname "$0")/.vllm_api_key")
echo "job $JOB -> $NODE_IP:$PORT, serving at http://localhost:$LOCAL_PORT/v1 (Ctrl-C to close)"
"${SSH[@]}" -O forward -L "$LOCAL_PORT:$NODE_IP:$PORT" "$SSH_HOST"
# Stay up while the master connection lives; Ctrl-C runs the EXIT trap.
while "${SSH[@]}" -O check "$SSH_HOST" 2>/dev/null; do sleep 5; done
echo "ssh connection to $SSH_HOST dropped"
