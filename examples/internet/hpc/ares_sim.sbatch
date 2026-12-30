#!/bin/bash
# CPU half of the two-job layout: the simulation on one Ares node, talking to
# the vLLM job on Athena (athena_vllm.sbatch). Athena itself is GPU-only, so
# this must not be submitted there.
#
# Submitted by launch_run.sh together with the Athena job; it sets:
#   RUN_DIR    output dir on Ares ($SCRATCH/thesis_runs/<name>)
#   CTRL_DIR   control dir on group storage (/net/pr2), shared with Athena:
#              endpoint, api_key, vllm_ready, gpu_ended come from the GPU job;
#              we write sim_done when we end, which stops the GPU job
#   GPU_JOB    Athena job id (also cancelled over ssh on exit, best effort)
#   AGENTS, DURATION, START, CONCURRENCY
#
# If this job starts first it waits for vllm_ready, for as long as it takes:
# the cost is this job's cores, not GPU hours.
#
# Route to the server, chosen per run and recorded in run_meta.json (llm_route):
#   direct  Ares compute node -> Athena compute node over TCP, if it connects
#           (Ares login -> Athena internal IPs does not, 2026-12-20)
#   tunnel  ssh -L through the Athena login node; needs a key on Ares that
#           Athena accepts; restarted if it drops
#SBATCH --account=plgsymagentllm2-cpu
#SBATCH -p plgrid
#SBATCH -N 1
#SBATCH --ntasks=1
# Measured 2026-11-11: ~1 core; at 1,000 agents 2.3 GB main + 4.8 GB Ray/sim
# children, main growing ~0.2 GB per 4 sim hours (=> ~16 GB after a week);
# ~11 GB at 3,000 agents after 1 h. 48 GB is billed as 13 cores on Ares
# (3850 MB per core); raise for 3,000+ agents or longer runs.
#SBATCH --cpus-per-task=8
#SBATCH --mem=48000M
#SBATCH -t 04:00:00
#SBATCH -J sim-internet
#SBATCH -o sim-%j.log
set -euo pipefail

REPO=${REPO:-$HOME/AgentSociety}
ATHENA=${ATHENA:-athena.cyfronet.pl}
AGENTS=${AGENTS:-1000}
DURATION=${DURATION:-4h}
START=${START:-06:00}
CONCURRENCY=${CONCURRENCY:-1024}
RUN_DIR=${RUN_DIR:?set by launch_run.sh}
CTRL_DIR=${CTRL_DIR:?set by launch_run.sh}
GPU_JOB=${GPU_JOB:-}
SIM=$REPO/examples/internet
PY=${PY:-$SCRATCH/agentsociety-venv/bin/python}
SSH=(ssh -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=30 -o ServerAliveCountMax=4)
mkdir -p "$RUN_DIR"

TUNNEL_LOOP=
STARTED=0
cleanup() {
    rc=$?
    [ -n "${RAY_TMPDIR:-}" ] && rm -rf "$RAY_TMPDIR"
    if [ -n "$TUNNEL_LOOP" ]; then pkill -P "$TUNNEL_LOOP" 2>/dev/null || true; kill "$TUNNEL_LOOP" 2>/dev/null || true; fi
    # The GPU job polls for this every 60 s and stops; no ssh needed.
    echo "exit $rc $(date -Is) ares job ${SLURM_JOB_ID:-?}" > "$CTRL_DIR/sim_done"
    if [ "$STARTED" = 1 ] && [ -n "$GPU_JOB" ]; then
        "${SSH[@]}" "$ATHENA" "scancel $GPU_JOB" 2>/dev/null && echo "[cleanup] cancelled Athena job $GPU_JOB" || true
    fi
    echo "[done] exit $rc at $(date -Is)"
}
trap cleanup EXIT
trap 'exit 143' TERM INT

[ -x "$PY" ] || { echo "no python at $PY; run hpc/setup_ares.sh on the Ares login node first"; exit 1; }

echo "[wait] for vLLM job ${GPU_JOB:-?} ($(date -Is))"
until [ -f "$CTRL_DIR/vllm_ready" ]; do
    [ -f "$CTRL_DIR/gpu_ended" ] && { echo "[wait] GPU job ended before the server was ready: $(cat "$CTRL_DIR/gpu_ended")"; exit 1; }
    sleep 30
done
STARTED=1
echo "[wait] server ready ($(date -Is))"
read -r NODE_IP PORT JOB < "$CTRL_DIR/endpoint"
GPU_JOB=${GPU_JOB:-$JOB}
# throughput_test.py --backend vllm reads the key from here.
(umask 077; cp "$CTRL_DIR/api_key" "$SIM/hpc/.vllm_api_key")
KEY=$(cat "$SIM/hpc/.vllm_api_key")
probe() { curl -sf -m 10 -o /dev/null -H "Authorization: Bearer $KEY" "$1/models"; }

if probe "http://$NODE_IP:$PORT/v1"; then
    LLM_ROUTE=direct
    BASE_URL=http://$NODE_IP:$PORT/v1
else
    LLM_ROUTE=tunnel
    "${SSH[@]}" "$ATHENA" true \
        || { echo "no direct route to $NODE_IP:$PORT and no ssh from $(hostname) to $ATHENA (key not accepted?)"; exit 1; }
    LOCAL_PORT=$(( 20000 + RANDOM % 20000 ))   # the node may be shared
    ( while true; do
          "${SSH[@]}" -o ExitOnForwardFailure=yes -N -L "127.0.0.1:$LOCAL_PORT:$NODE_IP:$PORT" "$ATHENA" || true
          echo "[tunnel] dropped at $(date -Is); reconnecting"
          sleep 5
      done ) &
    TUNNEL_LOOP=$!
    BASE_URL=http://127.0.0.1:$LOCAL_PORT/v1
    for _ in $(seq 60); do probe "$BASE_URL" && break; sleep 1; done
    probe "$BASE_URL" || { echo "server not reachable through the tunnel either"; exit 1; }
fi
echo "[route] $LLM_ROUTE: $(hostname) -> $NODE_IP:$PORT (Athena job $GPU_JOB) via $BASE_URL"

export LLM_ROUTE GPU_JOB
# Ray's session dir holds unix sockets, whose path must be < 108 bytes. Ares's
# per-job $TMPDIR (/net/afscra/.../slurm_jobdir/<job>/tmp.<node>/) is too long
# (run 100_2h_2026-12-20 died on it), so use node-local /dev/shm, which Ray
# uses for its object store anyway; it counts against this job's memory and
# is removed on exit.
export RAY_TMPDIR=/dev/shm/r${SLURM_JOB_ID:-$$}
mkdir -p "$RAY_TMPDIR"
cd "$SIM"
"$PY" throughput_test.py --backend vllm --base-url "$BASE_URL" \
    --agents "$AGENTS" --duration "$DURATION" --start "$START" --concurrency "$CONCURRENCY" \
    --label "$(basename "$RUN_DIR")" --out-dir "$RUN_DIR" &
wait $!
