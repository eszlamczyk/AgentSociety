#!/bin/bash
# Launch one simulation run as two jobs: vLLM on Athena (GPU), the simulation
# on Ares (CPU). Run locally, after hpc/sync_hpc.sh (uses the `ares` and
# `athena` aliases from ~/.ssh/config):
#
#   hpc/launch_run.sh <agents> <duration> [start HH:MM]
#   hpc/launch_run.sh 100 2h 23:00          # smoke test across midnight
#   hpc/launch_run.sh 1000 7d               # one simulated week from 06:00
#
# Both jobs are queued at once and this script exits. They coordinate through
# a control dir on group storage (/net/pr2 is mounted on both clusters):
# the Ares job waits for the server for as long as it takes (cheap: its cores);
# the GPU job waits at most CLIENT_WAIT_MIN for the first request, and stops
# within a minute once the simulation writes sim_done (on any exit).
#
# Output: $SCRATCH/thesis_runs/<agents>_<duration>_<date>[_<n>]/ on Ares (the
# simulation's logs), the same path on Athena (vLLM log, GPU samples), and the
# control files in $CTRL_ROOT/<name>/. $SCRATCH is purged; copy finished runs.
#
# Environment overrides:
#   GPU_TIME / SIM_TIME   walltimes (default: estimated from agents x steps)
#   SIM_ACCOUNT           Ares account (default: the one in ares_sim.sbatch)
#   CONCURRENCY           client request cap (default 1024)
#   CLIENT_WAIT_MIN       GPU job's wait for the first request (default 180)
#   MAX_NUM_SEQS          vLLM cap on requests in flight (default 512)
#   SPEC                  speculative decoding (default ngram_dyn: ngram only
#                         while <= 96 requests run; note 10), ngram, or
#                         SPEC= (empty) for off
#   CTRL_ROOT             group-storage dir for control files
#   ARES / ATHENA         ssh aliases (default ares / athena)
#   MAIL_USER             Slurm email notifications to this address (default:
#                         hpc/.mail_user, gitignored); empty = no mail. Sent:
#                         Athena job BEGIN (GPU up) and FAIL; Ares job BEGIN
#                         (queued job started, may still wait for the GPU),
#                         END and FAIL (run finished / crashed)
#   DRY_RUN=1             check and print, submit nothing
#   FORCE=1               submit even if the estimate exceeds Athena's 48 h
set -euo pipefail
HPC=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HPC/../../.." && pwd)

AGENTS=${1:?usage: launch_run.sh <agents> <duration e.g. 7d|36h|90m> [start HH:MM]}
DURATION=${2:?usage: launch_run.sh <agents> <duration e.g. 7d|36h|90m> [start HH:MM]}
START=${3:-06:00}
ARES=${ARES:-ares}
ATHENA=${ATHENA:-athena}
CONCURRENCY=${CONCURRENCY:-1024}
CLIENT_WAIT_MIN=${CLIENT_WAIT_MIN:-180}
MAX_NUM_SEQS=${MAX_NUM_SEQS:-512}
SPEC=${SPEC-ngram_dyn}
CTRL_ROOT=${CTRL_ROOT:-/net/pr2/projects/plgrid/plgggrafyllm2026/plgeszlamczy_runs}
SIM_ACCOUNT=${SIM_ACCOUNT:-$(sed -n 's/^#SBATCH --account=//p' "$HPC/ares_sim.sbatch")}
MAIL_USER=${MAIL_USER-$(cat "$HPC/.mail_user" 2>/dev/null || true)}
GPU_MAIL=; SIM_MAIL=
if [ -n "$MAIL_USER" ]; then
    GPU_MAIL="--mail-type=BEGIN,FAIL --mail-user=$MAIL_USER"
    SIM_MAIL="--mail-type=BEGIN,END,FAIL --mail-user=$MAIL_USER"
fi
SSH=(ssh -o BatchMode=yes -o ConnectTimeout=15 -o LogLevel=ERROR)
on_ares()   { "${SSH[@]}" "$ARES" "$@"; }
on_athena() { "${SSH[@]}" "$ATHENA" "$@"; }

[[ $AGENTS =~ ^[0-9]+$ ]] || { echo "agents must be a number"; exit 1; }
[[ $DURATION =~ ^([0-9]+d)?([0-9]+h)?([0-9]+m)?$ && -n $DURATION ]] || { echo "duration: use e.g. 7d, 36h, 1d12h, 90m"; exit 1; }
[[ $START =~ ^[0-2][0-9]:[0-5][0-9]$ ]] || { echo "start: HH:MM"; exit 1; }
d=0 h=0 m=0
[[ $DURATION =~ ([0-9]+)d ]] && d=${BASH_REMATCH[1]}
[[ $DURATION =~ ([0-9]+)h ]] && h=${BASH_REMATCH[1]}
[[ $DURATION =~ ([0-9]+)m ]] && m=${BASH_REMATCH[1]}
MINUTES=$(( d * 1440 + h * 60 + m ))
(( MINUTES % 5 == 0 && MINUTES > 0 )) || { echo "duration must be a positive multiple of 5 minutes"; exit 1; }
STEPS=$(( MINUTES / 5 ))

# Walltime estimate. Measured at 1,000 agents on one A100: the 7-day run
# 1000_7d_2026-12-20 (no speculation) averaged 43 s/step over day and night;
# with ngram_dyn the 06-10 window ran 42 s/step against 49 s without (note 10).
# Step 0 ~360 s (0.4 s per agent). 3,000 agents was ~80 s/step on 2026-11-11.
# Modelled as 10 s + 30 s per 1,000 agents per step (1k: 40 s, 3k: 100 s),
# x1.25 margin, + 20 min startup. There is no checkpointing yet, so a run that
# hits the walltime is lost: keep the margin.
EST=$(( (STEPS * (10000 + 30 * AGENTS) / 1000 + AGENTS * 4 / 10) * 5 / 4 + 1200 ))
hms() { printf '%02d:%02d:00' $(( $1 / 3600 )) $(( $1 % 3600 / 60 )); }
GPU_LIMIT=$(( 48 * 3600 )); SIM_LIMIT=$(( 72 * 3600 ))
GPU_SEC=$(( EST + 3600 )); (( GPU_SEC > GPU_LIMIT )) && GPU_SEC=$GPU_LIMIT
# The Ares job may wait for the GPU queue first; give it up to 24 h for that
# (1000_4h_2026-12-29_2 timed out after a 17 h GPU queue wait with 12 h).
SIM_SEC=$(( EST + 24 * 3600 )); (( SIM_SEC > SIM_LIMIT )) && SIM_SEC=$SIM_LIMIT
GPU_TIME=${GPU_TIME:-$(hms $GPU_SEC)}
SIM_TIME=${SIM_TIME:-$(hms $SIM_SEC)}
echo "[plan] $AGENTS agents, $DURATION from $START = $STEPS steps; estimate $(hms $EST) wall"
echo "[plan] walltime: GPU $GPU_TIME (Athena max 48h), sim $SIM_TIME (Ares max 72h); Ares account $SIM_ACCOUNT"
if (( EST + 1800 > GPU_LIMIT )) && [ "${FORCE:-0}" != 1 ]; then
    echo "[plan] the estimate does not fit Athena's 48 h limit; vLLM would stop mid-run."
    echo "       Shorten the run, use fewer agents, or FORCE=1 to try anyway."
    exit 1
fi

# Preflight: code synced, venv present, both schedulers accept the jobs
# (account, partition, walltime). --test-only submits nothing.
on_ares "test -x \$SCRATCH/agentsociety-venv/bin/python && test -f AgentSociety/examples/internet/hpc/ares_sim.sbatch" \
    || { echo "Ares: code or venv missing; run hpc/sync_hpc.sh, then hpc/setup_ares.sh on Ares"; exit 1; }
on_ares "cmp -s - AgentSociety/examples/internet/hpc/ares_sim.sbatch" < "$HPC/ares_sim.sbatch" \
    || { echo "Ares has a different ares_sim.sbatch than this checkout; run hpc/sync_hpc.sh"; exit 1; }
on_athena "cmp -s - vllm-hpc/athena_vllm.sbatch && test -s .vllm_api_key" < "$HPC/athena_vllm.sbatch" \
    || { echo "Athena: athena_vllm.sbatch differs or ~/.vllm_api_key missing; run hpc/sync_hpc.sh (and submit_vllm.sh once for the key)"; exit 1; }
on_athena "cd vllm-hpc && sbatch --test-only -t $GPU_TIME athena_vllm.sbatch" >/dev/null 2>&1 \
    || { echo "Athena rejects the vLLM job:"; on_athena "cd vllm-hpc && sbatch --test-only -t $GPU_TIME athena_vllm.sbatch"; exit 1; }
on_ares "sbatch --test-only -A $SIM_ACCOUNT -t $SIM_TIME AgentSociety/examples/internet/hpc/ares_sim.sbatch" >/dev/null 2>&1 \
    || { echo "Ares rejects the simulation job (account $SIM_ACCOUNT; see hpc-grants):"; on_ares "sbatch --test-only -A $SIM_ACCOUNT -t $SIM_TIME AgentSociety/examples/internet/hpc/ares_sim.sbatch"; exit 1; }

# Run name: <agents>_<duration>_<date>, then _2, _3 ... for repeats that day.
BASE_NAME=${AGENTS}_${DURATION}_$(date +%Y-%m-%d)
NAME=$(on_ares "n=1; name=$BASE_NAME; while [ -e \$SCRATCH/thesis_runs/\$name ] || [ -e $CTRL_ROOT/\$name ]; do n=\$((n+1)); name=${BASE_NAME}_\$n; done; echo \$name")
RUN_DIR=$(on_ares 'echo $SCRATCH')/thesis_runs/$NAME
ATHENA_RUN_DIR=$(on_athena 'echo $SCRATCH')/thesis_runs/$NAME
CTRL_DIR=$CTRL_ROOT/$NAME
echo "[run] $NAME"
echo "[run] Ares:    $RUN_DIR"
echo "[run] Athena:  $ATHENA_RUN_DIR"
echo "[run] control: $CTRL_DIR"
echo "[run] mail:    ${MAIL_USER:-none}"

GPU_CMD="mkdir -p $ATHENA_RUN_DIR && cd vllm-hpc && sbatch --parsable $GPU_MAIL -t $GPU_TIME -J vllm-$NAME -o $ATHENA_RUN_DIR/vllm-%j.log --export=ALL,RUN_DIR=$ATHENA_RUN_DIR,CTRL_DIR=$CTRL_DIR,CLIENT_WAIT_MIN=$CLIENT_WAIT_MIN,MAX_NUM_SEQS=$MAX_NUM_SEQS,SPEC=$SPEC athena_vllm.sbatch"
SIM_EXPORT="ALL,RUN_DIR=$RUN_DIR,CTRL_DIR=$CTRL_DIR,AGENTS=$AGENTS,DURATION=$DURATION,START=$START,CONCURRENCY=$CONCURRENCY"
SIM_CMD="sbatch --parsable $SIM_MAIL -A $SIM_ACCOUNT -t $SIM_TIME -J sim-$NAME -o $RUN_DIR/sim-%j.log"
if [ "${DRY_RUN:-0}" = 1 ]; then
    echo "[dry-run] athena: $GPU_CMD"
    echo "[dry-run] ares:   $SIM_CMD --export=$SIM_EXPORT,GPU_JOB=<id> AgentSociety/examples/internet/hpc/ares_sim.sbatch"
    exit 0
fi

on_ares "mkdir -p $RUN_DIR $CTRL_DIR && chmod 700 $CTRL_DIR"
GPU_JOB=$(on_athena "$GPU_CMD")
[[ $GPU_JOB =~ ^[0-9]+$ ]] || { echo "Athena sbatch failed: $GPU_JOB"; exit 1; }
echo "[athena] vLLM job $GPU_JOB"
SIM_JOB=$(on_ares "$SIM_CMD --export=$SIM_EXPORT,GPU_JOB=$GPU_JOB AgentSociety/examples/internet/hpc/ares_sim.sbatch") \
    || { echo "Ares sbatch failed; cancelling $GPU_JOB"; on_athena "scancel $GPU_JOB"; exit 1; }
[[ $SIM_JOB =~ ^[0-9]+$ ]] || { echo "Ares sbatch failed: $SIM_JOB; cancelling $GPU_JOB"; on_athena "scancel $GPU_JOB"; exit 1; }
echo "[ares] simulation job $SIM_JOB"

on_ares "cat > $RUN_DIR/launch.json; cp AgentSociety/examples/internet/hpc/SYNCED_FROM.diff $RUN_DIR/code.diff 2>/dev/null || true" <<EOF
{"name": "$NAME", "agents": $AGENTS, "duration": "$DURATION", "steps": $STEPS, "start": "$START",
 "concurrency": $CONCURRENCY, "max_num_seqs": $MAX_NUM_SEQS, "spec": "$SPEC", "sim_account": "$SIM_ACCOUNT", "estimate_s": $EST,
 "gpu_time": "$GPU_TIME", "sim_time": "$SIM_TIME", "gpu_job": "$GPU_JOB", "sim_job": "$SIM_JOB",
 "athena_run_dir": "$ATHENA_RUN_DIR", "ctrl_dir": "$CTRL_DIR",
 "code": "$(on_ares 'tr "\n" " " < AgentSociety/examples/internet/hpc/SYNCED_FROM' 2>/dev/null || echo unknown)",
 "launched_at": "$(date -Is)"}
EOF
echo
echo "watch:  ssh $ARES squeue --me;  ssh $ATHENA squeue --me"
echo "        ssh $ARES tail -f $RUN_DIR/sim-$SIM_JOB.log"
echo "        ssh $ATHENA tail -f $ATHENA_RUN_DIR/vllm-$GPU_JOB.log"
echo "stop:   ssh $ARES scancel $SIM_JOB   (the GPU job stops within a minute)"
