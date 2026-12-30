#!/bin/bash
# Run once on the Ares login node after hpc/sync_hpc.sh (and again if $SCRATCH
# was purged): builds the simulation's venv from requirements-sim.txt on $SCRATCH (Lustre;
# the docs advise against venvs on the NFS $HOME), then checks that this node
# can reach Athena without a prompt, which the jobs need.
set -euo pipefail
REPO=${REPO:-$HOME/AgentSociety}
VENV=${VENV:-$SCRATCH/agentsociety-venv}
export UV_CACHE_DIR=${UV_CACHE_DIR:-$SCRATCH/uv-cache}
export UV_PYTHON_INSTALL_DIR=${UV_PYTHON_INSTALL_DIR:-$SCRATCH/uv-python}

if ! command -v uv >/dev/null; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH=$HOME/.local/bin:$PATH
fi
cd "$REPO"
# Same versions as the local venv the benchmarks ran on (not uv.lock, which
# the local venv has drifted from: openai 2.36 vs 1.86, ray 2.55 vs 2.46, ...).
rm -rf "$VENV"
uv venv --python 3.11 "$VENV"
# --no-deps: an exact copy, including the local venv's one known conflict
# (casdoor wants setuptools>=82, the venv has 81), which a resolver would refuse.
uv pip install --python "$VENV/bin/python" --no-deps -r examples/internet/hpc/requirements-sim.txt
uv pip install --python "$VENV/bin/python" --no-deps -e packages/agentsociety
"$VENV/bin/python" -c 'import agentsociety, ray; print("agentsociety", agentsociety.__file__, "ray", ray.__version__)'

# accept-new: record Athena's host key on first contact (jobs run with BatchMode)
ssh -o BatchMode=yes -o StrictHostKeyChecking=accept-new -o ConnectTimeout=15 athena.cyfronet.pl true \
    && echo "ssh to Athena: ok" \
    || echo "ssh to Athena: FAILED (create a key here and add it to Athena's ~/.ssh/authorized_keys)"
echo "venv: $VENV"
