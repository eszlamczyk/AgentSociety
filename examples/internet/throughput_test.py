"""
LLM throughput benchmark: the same simulation against PLGrid LLM Lab or a
self-hosted vLLM (one Athena A100, see hpc/), measured from the client side.

Usage:
    python throughput_test.py --backend plgrid
    python throughput_test.py --backend vllm            # tunnel from hpc/tunnel.sh must be up
    python throughput_test.py --backend vllm --agents 100 --steps 2 --label smoke
    python throughput_test.py --backend vllm --agents 1000 --duration 7d --out-dir $SCRATCH/thesis_runs/<name>

Defaults: 1000 agents, 48 steps (= 4 sim hours at 5 min/step, starting 06:00).

Writes everything to logs/throughput/<label>/ (or --out-dir):
    metrics_output/{steps,agents,guardrails}.csv   the usual MetricsCollector output
    requests.jsonl      one line per successful LLM call (start, latency, tokens, retries)
    vllm_metrics.csv    vLLM-only: server queue/KV-cache/token counters sampled every 5 s
    client_metrics.csv  RSS and CPU of this process and its descendants (Ray workers, sim-oss) every 5 s
    run_meta.json       backend, model, agent/step counts, wall-clock timestamps
    agentsociety_home/  sqlite.db of this run (only with --out-dir)
Compare runs with: python metrics/throughput_report.py logs/throughput/<a> logs/throughput/<b>
"""

import argparse
import asyncio
import json
import os
import re
import time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
VLLM_KEY_FILE = HERE / "hpc" / ".vllm_api_key"   # written by hpc/tunnel.sh
VLLM_SAMPLE_EVERY_S = 5
VLLM_GAUGES = {
    "vllm:num_requests_running", "vllm:num_requests_waiting",
    "vllm:kv_cache_usage_perc", "vllm:gpu_cache_usage_perc",   # name changed across versions
    "vllm:prompt_tokens_total", "vllm:generation_tokens_total",
    "vllm:num_preemptions_total",
    "vllm:prefix_cache_queries_total", "vllm:prefix_cache_hits_total",
    "vllm:spec_decode_num_drafts_total", "vllm:spec_decode_num_draft_tokens_total",
    "vllm:spec_decode_num_accepted_tokens_total",
}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--backend", choices=["plgrid", "vllm"], required=True)
    p.add_argument("--agents", type=int, default=1000)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--steps", type=int, default=None, help="default 48 (4 sim hours)")
    g.add_argument("--duration", default=None,
                   help="sim length instead of --steps, e.g. 7d, 36h, 1d12h, 90m (5 sim min per step)")
    p.add_argument("--start", default="06:00", help="sim clock at step 0, HH:MM (default 06:00)")
    p.add_argument("--base-url", default="http://localhost:8000/v1", help="vLLM only")
    p.add_argument("--concurrency", type=int, default=2000)
    p.add_argument("--timeout", type=int, default=60)
    p.add_argument("--max-tokens", type=int, default=2000,
                   help="cap for calls without their own max_tokens; 0 = no cap")
    p.add_argument("--label", default=None, help="default: <date>_<backend>_<agents>a")
    p.add_argument("--out-dir", default=None,
                   help="write here instead of logs/throughput/<label>; also holds this run's sqlite.db")
    args = p.parse_args()
    if args.duration is not None:
        args.steps = duration_to_steps(args.duration)
    elif args.steps is None:
        args.steps = 48
    hh, mm = args.start.split(":")
    args.start_tick = int(hh) * 3600 + int(mm) * 60
    return args


def duration_to_steps(text: str) -> int:
    """'7d' / '36h' / '1d12h' / '90m' -> number of 5-minute steps."""
    parts = re.fullmatch(r"(?:(\d+)d)?(?:(\d+)h)?(?:(\d+)m)?", text.strip())
    if not parts or not any(parts.groups()):
        raise SystemExit(f"--duration: cannot parse {text!r} (use e.g. 7d, 36h, 1d12h, 90m)")
    d, h, m = (int(x or 0) for x in parts.groups())
    minutes = d * 1440 + h * 60 + m
    if minutes % 5:
        raise SystemExit(f"--duration {text}: must be a multiple of 5 minutes")
    return minutes // 5


def prepare_home(home: Path) -> str:
    """A per-run AgentSociety home (sqlite.db lives here), reusing the mobility
    binary and HF cache from ./agentsociety_data so nothing is downloaded."""
    home.mkdir(parents=True, exist_ok=True)
    shared = HERE / "agentsociety_data"
    for name in ("agentsociety-sim-oss", "huggingface_cache"):
        src, dst = shared / name, home / name
        if src.exists() and not dst.exists():
            dst.symlink_to(src)
    return str(home)


def server_version(base_url: str, api_key: str) -> str | None:
    """vLLM's /version, recorded so every run says which server produced it."""
    import httpx
    try:
        r = httpx.get(base_url.rstrip("/").removesuffix("/v1") + "/version", timeout=10,
                      headers={"Authorization": f"Bearer {api_key}"})
        return r.json().get("version")
    except Exception as e:
        print(f"[throughput] could not read server version: {e}")
        return None


def parse_prometheus(text: str) -> dict[str, float]:
    """Sum each wanted metric over its label sets."""
    out: dict[str, float] = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        name_part, _, value = line.rpartition(" ")
        name = name_part.split("{", 1)[0]
        if name in VLLM_GAUGES:
            out[name] = out.get(name, 0.0) + float(value)
    return out


async def sample_vllm_metrics(metrics_url: str, api_key: str, out_path: Path, stop: asyncio.Event):
    import httpx
    cols = sorted(VLLM_GAUGES)
    with open(out_path, "w") as f:
        f.write(",".join(["ts"] + cols) + "\n")
        async with httpx.AsyncClient(timeout=5, headers={"Authorization": f"Bearer {api_key}"}) as client:
            while not stop.is_set():
                try:
                    vals = parse_prometheus((await client.get(metrics_url)).text)
                    f.write(",".join([f"{time.time():.2f}"] + [str(vals.get(c, "")) for c in cols]) + "\n")
                    f.flush()
                except Exception as e:   # a dropped tunnel must not kill the benchmark
                    print(f"[vllm-metrics] sample failed: {e}")
                try:
                    await asyncio.wait_for(stop.wait(), VLLM_SAMPLE_EVERY_S)
                except asyncio.TimeoutError:
                    pass


CLK = os.sysconf("SC_CLK_TCK")
PAGE = os.sysconf("SC_PAGE_SIZE")


def _proc_tree():
    """{pid: (ppid, rss_bytes, cpu_ticks)} for every process (psutil is not installed)."""
    out = {}
    for d in os.listdir("/proc"):
        if not d.isdigit():
            continue
        try:
            with open(f"/proc/{d}/stat") as f:
                rest = f.read().rsplit(")", 1)[1].split()
            with open(f"/proc/{d}/statm") as f:
                rss = int(f.read().split()[1]) * PAGE
        except OSError:
            continue
        out[int(d)] = (int(rest[1]), rss, int(rest[11]) + int(rest[12]))
    return out


async def sample_client(out_path: Path, stop: asyncio.Event):
    """RSS and CPU of this process and its descendants (Ray workers, sim-oss) every 5 s."""
    me = os.getpid()
    prev = {}
    prev_t = time.time()
    with open(out_path, "w") as f:
        f.write("ts,main_rss_gb,children_rss_gb,main_cpu_pct,children_cpu_pct,n_children,sys_mem_used_pct\n")
        while not stop.is_set():
            try:
                tree = _proc_tree()
                kids = set()
                frontier = [me]
                while frontier:
                    pid = frontier.pop()
                    new = [c for c, (pp, _, _) in tree.items() if pp == pid and c not in kids]
                    kids.update(new)
                    frontier.extend(new)
                now = time.time()
                dt = max(now - prev_t, 1e-6)
                def cpu(pids):
                    return sum(tree[p][2] - prev.get(p, tree[p][2]) for p in pids if p in tree) / CLK / dt * 100
                with open("/proc/meminfo") as mf:
                    mi = {l.split(":")[0]: int(l.split()[1]) for l in mf}
                f.write(f"{now:.2f},{tree[me][1]/1e9:.3f},{sum(tree[p][1] for p in kids if p in tree)/1e9:.3f},"
                        f"{cpu([me]):.0f},{cpu(kids):.0f},{len(kids)},"
                        f"{100 * (1 - mi['MemAvailable'] / mi['MemTotal']):.0f}\n")
                f.flush()
                prev = {p: v[2] for p, v in tree.items()}
                prev_t = now
            except Exception as e:
                print(f"[client-metrics] sample failed: {e}")
            try:
                await asyncio.wait_for(stop.wait(), VLLM_SAMPLE_EVERY_S)
            except asyncio.TimeoutError:
                pass


async def main():
    args = parse_args()
    label = args.label or f"{datetime.now():%Y-%m-%d_%H%M}_{args.backend}_{args.agents}a"
    out = Path(args.out_dir).resolve() if args.out_dir else HERE / "logs" / "throughput" / label
    out.mkdir(parents=True, exist_ok=True)
    home_dir = prepare_home(out / "agentsociety_home") if args.out_dir else None

    # The simulation's own loggers read their dirs at import time.
    os.environ["PLAN_LOG_DIR"] = str(out / "plan_logs")
    os.environ["INTERNET_LOG_DIR"] = str(out / "internet_logs")
    os.environ["POSITION_LOG_DIR"] = str(out / "position_logs")
    os.environ["CLEAR_LOGS_ON_START"] = "1"
    # Ray's memory monitor kills a worker when the *whole machine* passes 95%
    # RAM, whoever is using it. The only Ray workers here are the LLM actors
    # (~80 MB each), so killing one frees nothing and every LLM call routed to
    # it fails for the rest of the run (3,000-agent run, 2026-11-08: steps of
    # 4 s made entirely of guardrail fallbacks). Let the kernel decide instead.
    os.environ.setdefault("RAY_memory_monitor_refresh_ms", "0")
    os.chdir(HERE)   # map path in build_config is relative

    from agentsociety.llm import LLMProviderType
    from agentsociety.configs import LLMConfig
    import internet

    if args.backend == "plgrid":
        llm = internet.PLGRID_LLM.model_copy(update={"concurrency": args.concurrency, "timeout": args.timeout,
                                                     "max_tokens": args.max_tokens or None})
        api_key = llm.api_key
    else:
        if not VLLM_KEY_FILE.exists():
            raise SystemExit(f"{VLLM_KEY_FILE} missing; start hpc/tunnel.sh first")
        api_key = VLLM_KEY_FILE.read_text().strip()
        llm = LLMConfig(
            provider=LLMProviderType.VLLM,
            base_url=args.base_url,
            api_key=api_key,
            model=internet.PLGRID_LLM.model,
            concurrency=args.concurrency,
            timeout=args.timeout,
            max_tokens=args.max_tokens or None,
        )

    config = internet.build_config(llm, args.agents,
                                   f"throughput {args.backend} - {args.agents} agents, {args.steps} steps",
                                   start_tick=args.start_tick, home_dir=home_dir)
    meta = {"label": label, "backend": args.backend, "base_url": llm.base_url, "model": llm.model,
            "agents": args.agents, "steps": args.steps, "duration": args.duration, "start": args.start,
            "server_version": server_version(args.base_url, api_key) if args.backend == "vllm" else None,
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "gpu_job_id": os.environ.get("GPU_JOB"),
            "llm_route": os.environ.get("LLM_ROUTE"), "concurrency": args.concurrency,
            "timeout": args.timeout, "max_tokens": args.max_tokens or None,
            "status_summary_llm": os.environ.get("STATUS_SUMMARY_LLM", "0") == "1",
            "client_cpu_count": os.cpu_count(), "started_at": time.time()}

    (out / "run_meta.json").write_text(json.dumps(meta, indent=2))   # rewritten at the end
    req_f = open(out / "requests.jsonl", "w")

    def on_step(step, tick, wall, llm_log):
        for e in llm_log:
            req_f.write(json.dumps({
                "step": step, "agent_id": e.get("agent_id"),
                "start": e["request_time"], "latency_s": e.get("consumption"),
                "input_tokens": e["input_tokens"], "output_tokens": e["output_tokens"],
                "errors": e.get("total_errors", 0),
            }) + "\n")
        req_f.flush()

    stop = asyncio.Event()
    client_sampler = asyncio.create_task(sample_client(out / "client_metrics.csv", stop))
    sampler = None
    if args.backend == "vllm":
        metrics_url = args.base_url.rstrip("/").removesuffix("/v1") + "/metrics"
        sampler = asyncio.create_task(sample_vllm_metrics(metrics_url, api_key, out / "vllm_metrics.csv", stop))

    try:
        await internet.run(config, args.steps, str(out / "metrics_output"), on_step=on_step)
        meta["status"] = "completed"
    except BaseException as e:
        meta["status"] = f"failed: {type(e).__name__}: {e}"
        raise
    finally:
        meta["finished_at"] = time.time()
        (out / "run_meta.json").write_text(json.dumps(meta, indent=2))
        req_f.close()
        stop.set()
        await client_sampler
        if sampler is not None:
            await sampler
        print(f"[throughput] results in {out}")


if __name__ == "__main__":
    asyncio.run(main())
