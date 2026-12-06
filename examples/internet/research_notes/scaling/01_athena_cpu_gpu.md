# Running the CPU-heavy simulation and the GPU-heavy vLLM server together on Athena / PLGrid

Researched 2026-11-06. Write-up only; nothing here has been run on the cluster.

## 1. Summary

**Does the documentation answer the question? Partially.**

What the docs do answer:

- **The ratio is fixed and published.** On Athena one GPU "comes with" 16 CPU cores and 128000 MB of RAM (a node is 128 cores / 1024 GB / 8x A100 40 GB).
- **Asking for more CPUs than the ratio is priced, not described as forbidden.** GPU jobs are billed `max(gpus, ceil(cpus/16), ceil(mem/128000 MB))` GPU-hours per hour. So 1 GPU + 64 cores costs 4 GPU-hours per hour. Whether Slurm also enforces a hard cap is not stated.
- **Athena has no CPU partition and CPU-only work there is against policy.** The docs say non-GPU workloads "will result in account suspension". The CPU half therefore cannot run on Athena as its own job.
- **The sanctioned way to reach a service on a compute node is an SSH `-L` tunnel through the login node.** This is exactly what `hpc/tunnel.sh` does; the docs show the same command for CryoSPARC on Athena and for VNC on Ares.
- **There is an official hosted inference service, PLGrid Forge (`llmlab.plgrid.pl`)**, OpenAI-compatible and billed in credits. The project already uses it as the `plgrid` backend.

What the docs do not answer: any recommendation for mixed CPU+GPU workloads, heterogeneous jobs, compute-node networking between partitions or clusters, outbound internet from compute nodes, self-hosted inference servers (vLLM/Ollama/TGI), or Forge rate limits. Those are in section 4 and in the helpdesk draft in section 5.

**Direct answer for this project.** The only fully documented way to give the simulation more cores on Athena is to pay for them in GPU-hours, either by taking more GPUs (16 cores each) or by over-requesting cores. Since 100k-1M agents will need many GPUs anyway, the practical first step is to co-locate vLLM and the simulation in one Athena job and measure how many cores per GPU the simulation actually needs. If that number is well above 16, Helios is the better documented fit: 72 cores per GPU on the GPU partition (ARM), plus large x86 CPU partitions in the same Slurm cluster.

### Current setup (from `hpc/` and `athena/`)

| Item | Value |
|---|---|
| Partition / account | `plgrid-gpu-a100` / `plggrafyllm1-gpu-a100` |
| Request | `--gres=gpu:1 --cpus-per-task=16 --mem=120G`, walltime 4 h (`hpc/`), 12 h in the older `athena/` script |
| Billing of that request | 1 GPU-hour per hour (16 cores = ratio; 120G = 122880 MiB, under 128000) |
| Server | `vllm serve speakleash/Bielik-11B-v3.0-Instruct`, bound to the node IP on a random port 8000-9999, API key from `$HOME/.vllm_api_key` |
| Discovery | job writes `<node IP> <port> <job id>` to `$HOME/.vllm_endpoint` |
| Client path | `tunnel.sh` on the local machine: `ssh -L <local>:<node IP>:<port>` via `athena.cyfronet.pl`; the simulation runs off-cluster against `http://localhost:8000/v1` |
| Alternative backend | `PLGRID_LLM` in `internet.py` (PLGrid LLM Lab / Forge, same model) |

So today the CPU half does not run on the cluster at all. The question is where to put it when it no longer fits on a workstation.

Side note: the older `athena/athena_vllm.sbatch` has `#SBATCH -account=...` (single dash); the `hpc/` version has the correct `--account=`.

## 2. Findings

Labels: **[Quote]** = text taken from the page; **[Inference]** = my reading or arithmetic; **[Unverified]** = could not be confirmed from a primary source.

### Source availability

| Source | Status |
|---|---|
| `docs.hpc.cyfronet.pl` (current Cyfronet docs) | Read in full via its `.md` endpoints. Pages dated 2026-08-28 to 2026-10-27. Note: the server sends an incomplete TLS chain, so some clients refuse it; I verified it against the GEANT/HARICA intermediate. |
| `guide.plgrid.pl` (PLGrid guide) | Read. Pages last updated 2026-10-20 to 2026-10-29. |
| `docs.cyfronet.pl` (old Confluence docs, still linked from guide.plgrid.pl) | **Unreachable** (connection refused / timeout on every attempt). Contents not used. This includes the "Job configuration" page linked from Best practices. |
| `web.archive.org` copies of the above | Not fetchable from this environment. |
| `llmlab.plgrid.pl/models`, `/api/v1/models` | Require login / API key (HTTP 403). Model list not verified. |
| PLGrid Helpdesk knowledge base | No public knowledge base found; the helpdesk is a ticket form behind login. |
| `slurm.schedmd.com` | Read (heterogeneous jobs, sbatch). |

### 2.1 Athena hardware and the per-GPU ratio

Source: https://docs.hpc.cyfronet.pl/supercomputers/athena

- **[Quote]** Node table: partition `plgrid-gpu-a100`, 48 nodes, "128 cores, 2x AMD EPYC 7742 64-Core Processor @ 2.25 GHz", RAM 1024 GB, "RAM available for job allocations" 1024000 MB, "Proportional RAM for one GPU" 128000 MB, "Proportional CPU for one GPU" 16, "8x NVIDIA A100-SXM4-40GB".
- **[Quote]** Partition table: `plgrid-gpu-a100`, time limit 48 h, account suffix `-gpu-a100`. It is the only partition listed.
- **[Quote]** "Please use Athena only for GPU-enabled jobs. Running extensive workloads not using GPUs will result in account suspension."
- **[Quote]** "Please note that Athena is a GPU cluster, so please submit only jobs using GPUs!"
- **[Inference]** There is no CPU-only partition for general use and no documented recommendation for mixed workloads.
- **[Quote, different page]** https://docs.hpc.cyfronet.pl/software/cryosparc mentions a second partition: `cryosparc_master` "should be started on `plgrid-services` partition as a Slurm batch job". **[Unverified]** whether `plgrid-services` is usable outside CryoSPARC; it is not in the Athena partition table.

### 2.2 Billing when CPUs or RAM exceed the ratio

Source: https://docs.hpc.cyfronet.pl/environment/batch-system/billing

- **[Quote]** "The same principle is applied to GPU resources, where the GPU-hour is a billing unit, and there are proportional memory per GPU and proportional CPUs per GPU defined."
- **[Quote]** Formula for GPU jobs:
  - `cost_gpu = job_gpus_used * job_duration`
  - `cost_cpu = ceil( job_cpus_used / cpus_per_gpu ) * job_duration`
  - `cost_memory = ceil( job_memory_used / memory_per_gpu ) * job_duration`
  - `final_cost = max( cost_gpu, cost_cpu, cost_memory )`
- **[Quote]** "Remember that in Slurm memory is defined by default in Mebibytes. For example --mem=120GB allocates 120 * 1024 MiB, and --mem=120000 means 120000 MiB."
- **[Quote]** https://docs.hpc.cyfronet.pl/software/cryosparc: "Be aware that on the Athena cluster, all jobs are billed for GPU hours, even when they do not use GPUs. CPU-only jobs are billed according to the CPU per GPU and RAM per GPU ratios on the compute node."
- **[Inference]** The formula only makes sense if requests above the ratio are accepted, so `--cpus-per-task` above 16 per GPU is very likely allowed and simply billed as extra GPUs. **[Unverified]** whether a QOS limit or submit plugin rejects it. `sbatch --test-only` (already used in `hpc/submit_vllm.sh`) will show this without spending anything.
- **[Unverified]** `--cpus-per-gpu` and `--mem-per-gpu` are standard Slurm options (https://slurm.schedmd.com/sbatch.html: "Request that ncpus processors be allocated per allocated GPU. Not compatible with the --cpus-per-task option.") but the Cyfronet docs never use them; their examples use `--gres=gpu[:n]` with `--cpus-per-task` and `--mem`.

Worked examples for Athena (**[Inference]**, arithmetic from the formula):

| Request | GPU-hours billed per hour |
|---|---|
| 1 GPU, 16 cores, `--mem=120G` (current script) | 1 |
| 1 GPU, 32 cores, `--mem=120G` | 2 |
| 1 GPU, 64 cores, `--mem=500G` | 4 |
| 1 GPU, 128 cores (whole node's cores) | 8, same price as taking all 8 GPUs |
| 8 GPUs, 128 cores, `--mem=1000G` (whole node) | 8 |

The last two rows are the key point: cores above the ratio cost exactly as much as the GPUs they strand, so over-requesting cores is never cheaper than taking the GPUs with them.

### 2.3 Helios

Sources: https://docs.hpc.cyfronet.pl/supercomputers/helios, https://docs.hpc.cyfronet.pl/supercomputers/gpu, https://guide.plgrid.pl/en/infrastructure/resources/supercomputers/helios

- **[Quote]** "Helios is a hybrid cluster. CPU nodes use x86_64 CPUs, while the GPU partition is based on GH200 superchips, which include an NVIDIA Grace - ARM CPU and NVIDIA Hopper GPU. HPE Slingshot is used as an interconnect."
- **[Quote]** Node table:

| Partition | Nodes | CPU | RAM for jobs | Proportional RAM | CPUs per GPU | Accelerator |
|---|---|---|---|---|---|---|
| `plgrid` (incl. `plgrid-long`) | 272 | 192 cores, x86_64, 2x AMD EPYC 9654 | 384000 MB | 2000 MB per CPU | n/a | none |
| `plgrid-bigmem` | 240 | 192 cores, x86_64, 2x AMD EPYC 9654 | 773170 MB | 4000 MB per CPU | n/a | none |
| `plgrid-gpu-gh200` | 110 | 288 cores, aarch64, 4x NVIDIA Grace 72-core | 489600 MB | 120000 MB per GPU | 72 | 4x NVIDIA GH200 96 GB |

- **[Quote]** Time limits: `plgrid` 72 h (`-cpu`), `plgrid-long` 166 h (needs a grant with 168 h runtime), `plgrid-bigmem` 72 h (`-cpu-bigmem`), `plgrid-gpu-gh200` 48 h (`-gpu-gh200`).
- **[Quote]** "Modules for ARM and x86 CPUs are not interchangeable". "Anaconda should NOT be used for virtual environment management" on GH200 nodes; use `venv`, load `ML-bundle/25.10` first, and install from the Helios pip repository (`$PIP_EXTRA_INDEX_URL`).
- **[Quote]** guide.plgrid.pl: Helios also lists "24 NVIDIA H100 94 GB accelerators", and resources are allocated under the EuroHPC PL regulations: the grant "must have a completed section Related projects" and "Co-ops from HPC center must be indicated in the application".
- **[Inference]** Helios is the better structural fit for running both halves in one system: 4.5x more cores per GPU than Athena (72 vs 16), 96 GB GPU memory instead of 40 GB, and real CPU partitions billed in CPU-hours inside the same Slurm cluster.
- **[Inference]** Costs of that fit: the GPU-node cores are aarch64, so vLLM, Ray and every compiled dependency of the simulation must exist for ARM; proportional RAM per GPU is lower (120000 MB vs 128000 MB), and `--mem=120G` (122880 MiB) would be billed as 2 GPUs there, so use `--mem=120000M`.
- **[Unverified]** whether vLLM runs on GH200 with `ML-bundle`; how to access the H100 nodes (no partition is listed for them); whether Helios shares any filesystem with Athena.

### 2.4 Ares

Source: https://docs.hpc.cyfronet.pl/supercomputers/ares

- **[Quote]** `plgrid`: 532 (+256) nodes, 48 cores (2x Xeon Platinum 8268), 184800 MB for jobs, 3850 MB per CPU, 72 h. `plgrid-now`: 12 h, "Intended for interactive jobs, limited to 1 running or queued job, 1 node maximum, the highest priority." `plgrid-long`: 168 h. `plgrid-gpu-v100`: 9 nodes, 8x V100, 4 CPUs and 46000 MB per GPU, 48 h.
- **[Quote]** https://docs.hpc.cyfronet.pl/software/cryosparc: "Athena shares the same group storage (pr2) with Ares, and access to it can be obtained through the PLGrid grant system (ACK Cyfronet HPC Storage - STORAGE-01 resource)."
- **[Inference]** Ares is the natural home for a CPU-only simulation job, and the shared group storage could carry the endpoint file between an Athena job and an Ares job. `$HOME` and `$SCRATCH` being shared across clusters is **[Unverified]**.

### 2.5 Reaching services on compute nodes; cross-cluster networking

- **[Quote]** https://docs.hpc.cyfronet.pl/software/cryosparc (Athena): the job log prints "Copy/Paste this in your local terminal to ssh tunnel with remote" followed by `ssh -o ServerAliveInterval=300 -N -L 40100:172.20.68.193:40100 plgusername@athena.cyfronet.pl`.
- **[Quote]** https://docs.hpc.cyfronet.pl/software/pro-viz (Ares): "Use the following command to forward VNC port to your local computer: `ssh <put_your_username_here>@ares.cyfronet.pl -L5901:ac0078:5901`".
- **[Inference]** A user-started TCP service on a compute node, reached by SSH local forwarding through the login node, is an officially documented pattern. `hpc/tunnel.sh` matches it.
- **[Quote]** https://docs.hpc.cyfronet.pl/environment/general-rules: "Any computations launched on the access host will be killed without notice." and "The access host imposes a memory limit for all processes belonging to the current user."
- **[Inference]** The documented tunnels are for one user's interactive UI traffic. Pushing the whole simulation's inference traffic through a login node is a different load and is not covered by the docs.
- **Not documented anywhere I could read:** whether compute nodes of different clusters (Ares to Athena) or different Helios partitions can open TCP connections to each other; firewall rules or allowed port ranges on compute nodes; outbound internet from compute nodes. The current sbatch script downloads `uv` and the model inside the job, which suggests outbound HTTPS works on Athena compute nodes, but that is **[Unverified]** here.

### 2.6 Heterogeneous jobs

- **Cyfronet / PLGrid docs: no mention found.** The `docs.hpc.cyfronet.pl` site search returns zero hits for "heterogeneous", "hetjob" and "het-job", and none of the supercomputer, batch-system, environment or PLGrid computing/grant pages I downloaded contain those terms. The old `docs.cyfronet.pl` pages could not be checked.
- **[Quote]** https://slurm.schedmd.com/heterogeneous_jobs.html: "Slurm version 17.11 and later supports the ability to submit and manage heterogeneous jobs"; each component can have "virtually all job options available including partition, account and QOS"; in batch scripts "Each component should be separated by a line containing the line \"#SBATCH hetjob\""; "By default, an application is launched only on component number zero" (use `srun --het-group=N`).
- **[Quote]** Same page, limits: "In a federation of clusters, a heterogeneous job will execute entirely on the cluster from which the job is submitted."; "Heterogeneous jobs are only scheduled by the backfill scheduler plugin."; "Job arrays of heterogeneous jobs are not supported."
- **[Inference]** A het job cannot span Athena and Ares. On Athena it gains nothing, since there is one partition and one billing rule. On Helios it could in principle pair a `plgrid` (`-cpu`) component with a `plgrid-gpu-gh200` (`-gpu-gh200`) component so both start together. **[Unverified]** whether Cyfronet's Slurm configuration permits it.

### 2.7 Grants and accounting

- **[Quote]** https://docs.hpc.cyfronet.pl/environment/batch-system/accounts-and-grants: account names are `grantname-cpu`, `grantname-cpu-bigmem`, `grantname-gpu-gh200` (Helios), `grantname-gpu-a100` (Athena). "`sbatch -A grantname` won't work on its own." Check with `hpc-grants`.
- **[Quote]** https://docs.hpc.cyfronet.pl/environment/batch-system/billing: "Jobs on CPU partitions are always billed in CPU hours." CPU jobs are billed `max(cpus, ceil(mem / memory_per_cpu))`.
- **[Quote]** https://guide.plgrid.pl/en/portal-for-science/grants/plgrid/proper/renegotiation: "you can apply for additional computing resources within the same allocation, or add completely new type of resource to your grant." "The processing time for a resource renegotiation application is up to 5 working days." A grant's duration cannot be extended.
- **[Quote]** https://guide.plgrid.pl/en/portal-for-science/grants/plgrid: pilot grants give "1000 computing hours and 10 GB of disk space" with "a maximum task execution time of 72 hours".
- **[Quote]** https://docs.hpc.cyfronet.pl/environment/batch-system/overview: a GPU grant "should not be used to run any other types of computational tasks."
- **[Inference]** CPU-hours and GPU-hours are separate allocations with separate Slurm accounts. Running the simulation on Ares or the Helios CPU partition needs a `-cpu` allocation, which can be added to the existing grant by renegotiation. **[Unverified]** whether allocations on several clusters can sit under one grant ID (the suffix scheme suggests yes).

### 2.8 Inference servers, walltime, service-style jobs

- **No documentation found for self-hosted vLLM, Ollama or TGI** on any Cyfronet cluster (site search: zero hits for "vllm" and "ollama").
- **[Quote]** Cyfronet's own inference course (https://docs.hpc.cyfronet.pl/courses/list/inference) points users to the hosted service instead: "The training will be held on PLGrid infrastructure, namely the PLGrid LLM Forge. It is an LLM inference service deployed on Cyfronet supercomputers." Target audience: "PLGrid users who want to start using LLMs without the complicated setup."
- **[Quote]** https://guide.plgrid.pl/en/integrated-platforms/plgrid_forge: "PLGrid Forge is a service for inference, management of credits and API keys, and access to models within a specific grant using PLGrid supercomputers. The service is hosted at https://llmlab.plgrid.pl". It offers "full compatibility with the OpenAI API" and "public API endpoints"; "Tokens generated by a given model during inference are converted into credits. Their cost depends on the model size." Credits are requested like any other grant resource, or added by renegotiation. Models tagged `FC` support function calling.
- **[Inference]** Forge is the officially supported way to get inference without holding a GPU job. The project's `PLGRID_LLM` config shows Bielik-11B-v3.0-Instruct is served there (taken from the repo, not from the docs; the public model list needs login).
- **Not documented:** request-rate or concurrency limits for Forge, and whether a dedicated model instance can be arranged. The only limits described are credit quotas per grant, key and team member.
- **[Quote]** Walltime limits: Athena 48 h; Helios GPU 48 h; CPU partitions 72 h; `plgrid-long` 166-168 h with a suitable grant.
- **[Quote]** https://docs.hpc.cyfronet.pl/environment/batch-system/overview: "As a general guideline, keeping job runtime from 1 hour to 3 days maximum is best."
- **[Inference]** There is no documented service-style or persistent job class for user inference servers. The closest precedents are CryoSPARC's master job (batch job, graceful signal before the time limit), JupyterHubHPC and pro-viz. A vLLM server must be resubmitted at least every 48 h.
- **[Quote]** Interactive use: `srun -p <partition> -N 1 --ntasks-per-node=1 -n 1 -A <grant_id> --pty /bin/bash -l` (https://docs.hpc.cyfronet.pl/environment/batch-system/sample-scripts). Athena has no testing or interactive partition; Ares has `plgrid-testing` (1 h) and `plgrid-now` (12 h).

## 3. Options for this project, ranked by practicality

All snippets are **untested**. They are assembled from the documented partitions, ratios and option styles; check each with `sbatch --test-only` first.

### Option 1: co-locate on Athena, scale by whole GPU shares (recommended first step)

Run vLLM and the simulation in the same job and talk over `127.0.0.1`. Request cores and RAM at the proportional ratio, and scale by adding GPUs. Each extra GPU brings 16 cores and 128000 MB, and it also raises inference capacity, which is what limits throughput at large agent counts.

- Docs support: ratio table, billing formula, GPU-enabled job. No tunnel, no cross-node networking, one account.
- Cost: N GPU-hours per hour for N GPUs with 16N cores.
- Limits: one node tops out at 8 GPUs / 128 cores / about 1000 GB. Walltime 48 h.
- To measure first: how many cores the simulation needs per GPU's worth of inference. If it is at most 16, the CPU starvation problem does not exist at scale.

```bash
#!/bin/bash -l
# UNTESTED. 2 GPUs with their proportional share: 32 cores, 2 x 128000 MB.
#SBATCH --account=<grant>-gpu-a100
#SBATCH -p plgrid-gpu-a100
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=32
#SBATCH --mem=256000M
#SBATCH -t 48:00:00

PORT=$(( 8000 + RANDOM % 2000 ))
# ... same environment setup as hpc/athena_vllm.sbatch ...
vllm serve "$MODEL" --host 127.0.0.1 --port "$PORT" \
    --api-key "$(cat "$HOME/.vllm_api_key")" &   # one server per GPU is also possible
until curl -sf "http://127.0.0.1:$PORT/health" >/dev/null; do sleep 5; done
# throughput_test.py reads the key from hpc/.vllm_api_key, so that file must exist on the cluster
python throughput_test.py --backend vllm --base-url "http://127.0.0.1:$PORT/v1"
```

Variant 1b, over-request cores on fewer GPUs. Supported by the billing formula, but it strands GPUs that other users cannot use, and it costs the same as taking those GPUs. Only sensible if the extra GPUs truly cannot be used.

```bash
# UNTESTED. Billed as ceil(64/16) = 4 GPU-hours per hour although 1 GPU is used.
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=64
#SBATCH --mem=500G
```

### Option 2: PLGrid Forge for inference, simulation on a CPU partition or off-cluster

Drop the GPU job. Point the simulation at `https://llmlab.plgrid.pl/api/v1` (already wired as `--backend plgrid`) and run it on Ares `plgrid`, Helios `plgrid`, or the workstation.

- Docs support: Forge is documented and public; CPU partitions are documented and billed in CPU-hours.
- Cost: Forge credits per token plus CPU-hours. Needs a `-cpu` allocation and credits (both obtainable by renegotiation).
- Unknowns: Forge throughput and rate limits at 100k-1M agents; outbound HTTPS from CPU compute nodes. The existing `throughput_test.py` comparison is the way to settle the first one.

```bash
#!/bin/bash -l
# UNTESTED. One full Ares node for the simulation; inference via PLGrid Forge.
#SBATCH --account=<grant>-cpu
#SBATCH -p plgrid
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --mem=184000M
#SBATCH -t 72:00:00

python throughput_test.py --backend plgrid
```

### Option 3: move both halves to Helios

Three shapes, in order of how much the docs back them:

- **3a. Co-locate on a GH200 node.** 72 ARM cores and 120000 MB per GPU at 1 GPU-hour per hour; a whole node is 4 GPUs / 288 cores. Documented ratios and example scripts exist. Requires an aarch64 build of the whole stack.
- **3b. Two jobs in one cluster.** vLLM on `plgrid-gpu-gh200`, simulation on `plgrid` (192 x86 cores per node, CPU-hours), endpoint passed through a file on shared storage as today. Requires TCP between nodes of the two partitions (undocumented) and coordinating two queue waits.
- **3c. One heterogeneous job** with both components, so they start together. Standard Slurm, not mentioned by Cyfronet.

Needs a Helios grant under the EuroHPC PL rules with both `-gpu-gh200` and `-cpu` allocations.

```bash
#!/bin/bash -l
# UNTESTED, and het jobs are NOT documented by Cyfronet. Ask before relying on it.
#SBATCH --account=<grant>-gpu-gh200 --partition=plgrid-gpu-gh200
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=72 --mem=120000M --gres=gpu:1
#SBATCH --time=48:00:00
#SBATCH hetjob
#SBATCH --account=<grant>-cpu --partition=plgrid
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=192 --mem=384000M
#SBATCH --time=48:00:00

srun --het-group=0 ./start_vllm.sh &          # writes its IP and port to shared storage
srun --het-group=1 ./run_simulation.sh        # reads the endpoint, connects over the cluster network
```

### Option 4: split across clusters (vLLM on Athena, simulation on Ares)

- Docs support: both partitions exist; group storage `pr2` is shared between Ares and Athena, so the endpoint file can be shared.
- Gap: the network path. Direct node-to-node TCP between clusters is undocumented. The only documented path is `ssh -L` through `athena.cyfronet.pl`, and running that from an Ares job would put all inference traffic through a login node.
- Also needs two queue waits to line up and two allocations.

Do not build this before the helpdesk answers questions 3 and 4 below.

### Option 5: keep the current layout (simulation off-cluster, tunnel to Athena)

Matches a documented pattern and works now. It is fine for development and throughput probes. It does not scale, because the workstation's cores and the single SSH connection through the login node become the limit.

## 4. Open questions the docs do not answer

1. Is there a hard limit on CPUs or RAM per GPU on `plgrid-gpu-a100`, or is over-requesting only billed? Is a job with 1 GPU and many cores acceptable under the "GPU-enabled jobs only" rule?
2. What do the admins recommend for a mixed workload: co-location in one GPU job, or a split?
3. Can compute nodes reach each other over TCP across clusters (Ares to Athena) and across Helios partitions (`plgrid` to `plgrid-gpu-gh200`)? Any allowed port range or firewall policy for user services on compute nodes?
4. Is an SSH tunnel through a login node acceptable for sustained programmatic traffic, and if not, what replaces it?
5. Are heterogeneous jobs enabled on Helios (and Athena)?
6. Do compute nodes on Ares, Helios and Athena have outbound internet (HTTPS to `llmlab.plgrid.pl`, `huggingface.co`)?
7. PLGrid Forge: request-rate and concurrency limits per key or grant; whether a dedicated instance is possible for a large run.
8. Helios: does vLLM work on GH200 with `ML-bundle`; how are the H100 nodes accessed; is any storage shared with Athena?
9. Can CPU allocations on Ares or Helios be added to the existing Athena grant, or is a separate grant needed?
10. Is there a sanctioned way to keep an inference server running past 48 h (service partition such as `plgrid-services`, reservation), or is resubmission the expected approach?
11. Which filesystems (`$HOME`, `$SCRATCH`, `$PLG_GROUPS_STORAGE`) are shared between Athena, Ares and Helios?

## 5. Helpdesk message (Polish, ready to send)

Send through https://helpdesk.plgrid.pl (or `operator@plgrid.pl` without a portal account). The docs answer the ratio and billing questions, so this draft is narrowed to the open points above. Fill in the placeholders in angle brackets. The grant ID is taken from the account name in `hpc/athena_vllm.sbatch`.

---

**Temat:** Athena: obciążenie mieszane CPU + GPU (serwer vLLM i wieloprocesowa symulacja agentowa) – prośba o zalecenia

Szanowni Państwo,

w ramach grantu `plggrafyllm1` (konto Slurm `plggrafyllm1-gpu-a100`, klaster Athena, login `<login PLGrid>`) prowadzę symulację agentową sterowaną dużym modelem językowym (framework AgentSociety, oparty na Ray). Proszę o pomoc w dobraniu właściwej konfiguracji zadań, ponieważ obciążenie składa się z dwóch części o różnych wymaganiach:

- **część GPU:** serwer inferencji vLLM (API zgodne z OpenAI) z modelem `speakleash/Bielik-11B-v3.0-Instruct`,
- **część CPU:** wieloprocesowa symulacja w Pythonie (agenci, środowisko, obsługa wiadomości, metryki), która komunikuje się z serwerem wyłącznie po HTTP.

Docelowa skala to 100 tys. – 1 mln agentów, więc część CPU potrzebuje znacznie więcej rdzeni niż 16 przypadających na jedno GPU.

**Co działa obecnie**

- Zadanie na partycji `plgrid-gpu-a100`: `--gres=gpu:1 --cpus-per-task=16 --mem=120G`, czas 4 h (wcześniej 12 h). Przykładowe ID zadania: `<ID zadania>`.
- vLLM nasłuchuje na adresie IP węzła obliczeniowego, na losowym porcie z zakresu 8000–9999, i jest zabezpieczony kluczem API. Adres i port zadanie zapisuje do pliku w `$HOME`.
- Symulacja działa na razie poza klastrem i łączy się przez tunel SSH (`ssh -L`) przez `athena.cyfronet.pl`, analogicznie do opisu w dokumentacji CryoSPARC.
- Dla porównania korzystam też z usługi PLGrid Forge (`llmlab.plgrid.pl`) z tym samym modelem.

Z dokumentacji (docs.hpc.cyfronet.pl) wiem, że na Athenie na jedno GPU przypada 16 rdzeni i 128000 MB RAM, że przekroczenie tych proporcji jest rozliczane jak użycie dodatkowych GPU oraz że Athena jest przeznaczona wyłącznie dla zadań korzystających z GPU. Nie znalazłem natomiast odpowiedzi na poniższe pytania.

**Pytania**

1. Czy na partycji `plgrid-gpu-a100` obowiązuje twardy limit rdzeni lub pamięci na GPU, czy też zadanie typu `--gres=gpu:1 --cpus-per-task=64` zostanie przyjęte i jedynie rozliczone jako 4 GPU-godziny na godzinę? Czy takie zadanie jest zgodne z zasadą „tylko zadania korzystające z GPU”?
2. Jaką konfigurację zalecają Państwo dla takiego obciążenia: jedno zadanie na Athenie z serwerem i symulacją na tym samym węźle (z proporcjonalną liczbą GPU), czy rozdzielenie części CPU na inny klaster lub partycję?
3. Czy węzły obliczeniowe mogą łączyć się ze sobą bezpośrednio po TCP: (a) Ares → Athena, (b) na Heliosie między partycjami `plgrid` i `plgrid-gpu-gh200`? Czy dla usług uruchamianych przez użytkownika na węzłach obliczeniowych obowiązuje określony zakres portów lub inne ograniczenia?
4. Jeżeli bezpośrednie połączenie nie jest możliwe: czy tunel SSH przez węzeł dostępowy jest dopuszczalny dla stałego ruchu programowego (szacunkowo `<liczba zapytań/s>` zapytań HTTP na sekundę przez `<liczba godzin>` h), czy powinienem użyć innego mechanizmu?
5. Czy zadania heterogeniczne Slurm (`#SBATCH hetjob`) są obsługiwane na Heliosie, tak aby jeden komponent działał na `plgrid-gpu-gh200` (konto `-gpu-gh200`), a drugi na `plgrid` (konto `-cpu`)? Czy są obsługiwane na Athenie?
6. Czy węzły obliczeniowe Aresa, Heliosa i Atheny mają wychodzący dostęp do Internetu (HTTPS do `llmlab.plgrid.pl` oraz `huggingface.co`)?
7. PLGrid Forge: czy obowiązują limity liczby zapytań lub równoległych połączeń na klucz albo grant? Czy przy tej skali możliwe jest uzyskanie dedykowanej instancji modelu?
8. Helios: czy vLLM działa na węzłach GH200 (aarch64) z modułem `ML-bundle`? Czy Helios współdzieli z Atheną jakąś przestrzeń dyskową (`$PLG_GROUPS_STORAGE`, `$SCRATCH`)? W jaki sposób dostępne są karty H100?
9. Czy do istniejącego grantu mogę w drodze renegocjacji dodać alokację CPU na Aresie lub Heliosie (oraz GPU na Heliosie), czy potrzebny jest osobny grant?
10. Czy istnieje zalecany sposób utrzymania serwera inferencji dłużej niż 48 h (np. partycja usługowa w rodzaju `plgrid-services` wspomnianej w dokumentacji CryoSPARC albo rezerwacja), czy należy po prostu cyklicznie wznawiać zadanie?

W razie potrzeby prześlę skrypty sbatch oraz logi zadań.

Z góry dziękuję za pomoc.

Z poważaniem,
`<imię i nazwisko>`
`<jednostka / afiliacja>`
