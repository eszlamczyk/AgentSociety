"""
Throughput comparison for runs written by throughput_test.py.

Usage:
    python metrics/throughput_report.py logs/throughput/<run_a> [logs/throughput/<run_b> ...] [--out DIR]

All rates are over the summed step wall time (agent init is excluded), so
they measure what the simulation actually got from the backend, not the
backend's peak. Retried requests count once, with their retry time folded
into latency.

Outputs (in --out, default logs/throughput/report_<labels>):
    throughput_summary.csv   one row per run
    throughput_by_step.png   total tokens/s per step, runs overlaid
"""

import argparse
import csv
import json
import statistics
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _pct(values, q):
    if not values:
        return float("nan")
    values = sorted(values)
    return values[min(len(values) - 1, int(q / 100 * len(values)))]


def _read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def summarize(run_dir: Path) -> tuple[dict, list[float]]:
    meta = json.loads((run_dir / "run_meta.json").read_text())
    steps = _read_csv(run_dir / "metrics_output" / "steps.csv")
    reqs = [json.loads(l) for l in open(run_dir / "requests.jsonl")]

    wall = sum(float(s["wall_time_s"]) for s in steps)
    tok_in = sum(int(s["input_tokens"]) for s in steps)
    tok_out = sum(int(s["output_tokens"]) for s in steps)
    latencies = [r["latency_s"] for r in reqs if r["latency_s"] is not None]
    per_step_tps = [(int(s["input_tokens"]) + int(s["output_tokens"])) / float(s["wall_time_s"])
                    for s in steps if float(s["wall_time_s"]) > 0]

    row = {
        "label": meta["label"], "backend": meta["backend"], "agents": meta["agents"],
        "steps_done": f"{len(steps)}/{meta['steps']}",
        "sim_wall_s": round(wall, 1),
        "requests": len(reqs),
        "input_tokens": tok_in, "output_tokens": tok_out,
        "total_tok_per_s": round((tok_in + tok_out) / wall, 1) if wall else 0,
        "output_tok_per_s": round(tok_out / wall, 1) if wall else 0,
        "req_per_s": round(len(reqs) / wall, 2) if wall else 0,
        "latency_p50_s": round(_pct(latencies, 50), 2),
        "latency_p95_s": round(_pct(latencies, 95), 2),
        "latency_p99_s": round(_pct(latencies, 99), 2),
        "mean_in_flight": round(sum(latencies) / wall, 1) if wall else 0,
        "retried_requests": sum(1 for r in reqs if r["errors"]),
        "transport_errors": sum(int(s["total_errors"]) for s in steps),
        "guardrail_firings": sum(int(s["guardrail_firings"]) for s in steps),
    }

    vm_path = run_dir / "vllm_metrics.csv"
    if vm_path.exists():
        vm = _read_csv(vm_path)

        def col(name):
            return [float(r[name]) for r in vm if r.get(name)]

        running, waiting = col("vllm:num_requests_running"), col("vllm:num_requests_waiting")
        kv = col("vllm:kv_cache_usage_perc") or col("vllm:gpu_cache_usage_perc")
        gen, ts = col("vllm:generation_tokens_total"), [float(r["ts"]) for r in vm]
        hits, queries = col("vllm:prefix_cache_hits_total"), col("vllm:prefix_cache_queries_total")
        pre = col("vllm:num_preemptions_total")
        row.update({
            "vllm_running_mean": round(statistics.mean(running), 1) if running else "",
            "vllm_running_max": max(running) if running else "",
            "vllm_waiting_max": max(waiting) if waiting else "",
            "vllm_kv_usage_max": round(max(kv), 3) if kv else "",
            "vllm_preemptions": pre[-1] - pre[0] if len(pre) > 1 else "",
            "vllm_server_gen_tok_per_s": round((gen[-1] - gen[0]) / (ts[-1] - ts[0]), 1)
                if len(gen) > 1 and ts[-1] > ts[0] else "",
            "vllm_prefix_hit_rate": round((hits[-1] - hits[0]) / (queries[-1] - queries[0]), 3)
                if len(hits) > 1 and queries[-1] > queries[0] else "",
        })
    return row, per_step_tps


def main():
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+", type=Path)
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()

    results = [summarize(r) for r in args.runs]
    rows = [r for r, _ in results]
    out = args.out or Path("logs/throughput") / ("report_" + "_vs_".join(r["label"] for r in rows))
    out.mkdir(parents=True, exist_ok=True)

    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(out / "throughput_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    width = max(len(k) for k in fields)
    for k in fields:
        print(f"{k:<{width}}  " + "  ".join(f"{str(r.get(k, '')):>22}" for r in rows))

    fig, ax = plt.subplots(figsize=(9, 4.5))
    for row, tps in results:
        ax.plot(range(1, len(tps) + 1), tps, marker="o", label=f"{row['label']} ({row['backend']})")
    ax.set_xlabel("step (5 sim-min each)")
    ax.set_ylabel("total tokens / wall-second")
    ax.set_title("LLM throughput per simulation step")
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "throughput_by_step.png", dpi=130)
    print(f"\n[report] wrote {out}")


if __name__ == "__main__":
    main()
