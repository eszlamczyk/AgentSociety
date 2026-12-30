"""Compare behaviour diversity of runs over the same simulated window.

Question: does a serving change (e.g. speculative decoding) change what the
agents do? Every metric is computed on the same window (default: day 0,
06:00-10:00) of each run (plans: only those finished by the window's end). Pass a reference run done without the change, e.g.
the first 48 steps of an earlier run, so that A vs reference shows the normal
run-to-run noise at temperature 1. The change matters only if B vs A is
clearly larger than A vs reference.

    python metrics/ab_compare.py --out ~/thesis_runs/analysis/ab_spec_2026-12-30 \
        ref=~/thesis_runs/ares/1000_7d_2026-12-20 \
        A=~/thesis_runs/ares/1000_4h_2026-12-30 \
        B=~/thesis_runs/ares/1000_4h_2026-12-29

Writes <out>/scalars.csv (one column per run), <out>/divergence.csv (Jensen-
Shannon distance between the distributions of each pair of runs) and
<out>/summary.md.
"""
from __future__ import annotations

import argparse
import collections
import csv
import datetime
import glob
import itertools
import json
import math
import re
import sqlite3
from pathlib import Path

from week_drift import distinct_n, entropy, group_of, jsonl, parse_sim_time


def in_window(sim_time: str, day: int, h0: int, h1: int) -> bool:
    d, h = parse_sim_time(sim_time)
    return d == day and h0 <= h < h1


def frozen_agents(run: Path) -> set[int]:
    out = set()
    for log in glob.glob(str(run / "sim-*.log")):
        with open(log, errors="replace") as f:
            for line in f:
                m = re.search(r"InternetAgent_(\d+): tick aborted", line)
                if m:
                    out.add(int(m[1]))
    return out


def window_end_wall(run: Path, steps: int) -> float:
    """Wall-clock time (epoch s) at which step `steps - 1` ended."""
    meta = json.loads((run / "run_meta.json").read_text())
    with open(run / "metrics_output" / "steps.csv") as f:
        walls = [float(r["wall_time_s"]) for r in csv.DictReader(f)][:steps]
    return meta["started_at"] + sum(walls)


def collect(run: Path, day: int, h0: int, h1: int, steps: int):
    excl = frozen_agents(run)
    # A plan is logged when it finishes, stamped with its start sim_time. A run
    # that stops at h1 never logs the plans still running then; a longer run
    # does. Count only plans logged before the window's last step ended, so a
    # long reference run is cut the same way as a short one.
    cutoff = window_end_wall(run, steps) + 60
    dist = collections.defaultdict(collections.Counter)
    first_target = {}
    plan_targets_by_agent = collections.defaultdict(set)
    sat = collections.defaultdict(list)
    for r in jsonl(run / "plan_logs" / "plan_logs.jsonl"):
        if r["agent_id"] in excl or not in_window(r["sim_time"], day, h0, h1):
            continue
        if datetime.datetime.fromisoformat(r["timestamp"]).timestamp() > cutoff:
            continue
        aid = r["agent_id"]
        dist["plan_target"][r.get("plan_target")] += 1
        dist["need"][r.get("need")] += 1
        dist["emotion"][r.get("emotion")] += 1
        dist["n_steps"][r.get("n_steps")] += 1
        dist["plan_has_mobility"][bool(r.get("has_any_mobility"))] += 1
        first_target.setdefault(aid, r.get("plan_target"))
        plan_targets_by_agent[aid].add(r.get("plan_target"))
        for k, v in (r.get("satisfaction_after") or {}).items():
            sat[k].append(v)
    trips = 0
    for r in jsonl(run / "position_logs" / "position_logs.jsonl"):
        if r["agent_id"] not in excl and in_window(r["sim_time"], day, h0, h1):
            trips += 1
    sites_by_agent = collections.defaultdict(set)
    for r in jsonl(run / "internet_logs" / "device_usage_logs.jsonl"):
        if r["agent_id"] in excl or not in_window(r["sim_time"], day, h0, h1):
            continue
        site = r.get("website") or "(none)"
        dist["site"][site] += 1
        dist["device_type"][r.get("device_type")] += 1
        dist["internet_action"][r.get("action_type")] += 1
        sites_by_agent[r["agent_id"]].add(site)
    db = sqlite3.connect(run / "agentsociety_home" / "sqlite.db")
    prefix = db.execute("select name from sqlite_master where name like '%_agent_status'").fetchone()[0][: -len("agent_status")]
    n_total = db.execute(f"select count(*) from {prefix}agent_profile").fetchone()[0]
    for aid, d, t, action in db.execute(f"select id, day, t, action from {prefix}agent_status"):
        if aid not in excl and d == day and h0 * 3600 <= t < h1 * 3600:
            dist["activity_group"][group_of(action)] += 1
    msgs, thoughts = [], []
    for aid, d, t, typ, content in db.execute(f"select id, day, t, type, content from {prefix}agent_dialog"):
        if aid not in excl and d == day and h0 * 3600 <= t < h1 * 3600:
            (msgs if typ == 1 else thoughts).append(content or "")
    out_tok = []
    for r in jsonl(run / "requests.jsonl"):
        if r["step"] < steps and not r.get("errors"):
            out_tok.append(r["output_tokens"])
    out_tok.sort()

    n = n_total - len(excl)
    hours = h1 - h0
    np_ = sum(dist["plan_target"].values())
    nv = sum(dist["site"].values())
    s = {
        "agents_analysed": n,
        "plans_per_agent_hour": np_ / n / hours,
        "distinct_plan_targets": len(dist["plan_target"]),
        "plan_target_entropy_bits": entropy(dist["plan_target"]),
        "mean_distinct_targets_per_agent": sum(map(len, plan_targets_by_agent.values())) / n,
        "mean_plan_steps": sum(k * c for k, c in dist["n_steps"].items() if k is not None) / np_,
        "share_plans_with_mobility": dist["plan_has_mobility"][True] / np_,
        "emotion_entropy_bits": entropy(dist["emotion"]),
        "top_emotion_share": dist["emotion"].most_common(1)[0][1] / np_,
        "need_entropy_bits": entropy(dist["need"]),
        **{f"mean_{k}": sum(v) / len(v) for k, v in sorted(sat.items())},
        "trips_per_agent_hour": trips / n / hours,
        "visits_per_agent_hour": nv / n / hours,
        "distinct_sites": len(dist["site"]),
        "site_entropy_bits": entropy(dist["site"]),
        "mean_distinct_sites_per_agent": sum(map(len, sites_by_agent.values())) / n,
        "activity_group_entropy_bits": entropy(dist["activity_group"]),
        "messages_per_agent_hour": len(msgs) / n / hours,
        "distinct_message_ratio": len(set(msgs)) / len(msgs) if msgs else None,
        "message_distinct2": distinct_n(msgs, 2) if msgs else None,
        "thought_distinct2": distinct_n(thoughts, 2) if thoughts else None,
        "requests": len(out_tok),
        "output_tokens_mean": sum(out_tok) / len(out_tok),
        "output_tokens_p50": out_tok[len(out_tok) // 2],
        "output_tokens_p90": out_tok[int(len(out_tok) * 0.9)],
    }
    dist["output_tokens_bucket"] = collections.Counter(min(t // 10, 30) for t in out_tok)
    return s, dist, first_target, excl


def js_distance(a: collections.Counter, b: collections.Counter) -> float:
    na, nb = sum(a.values()), sum(b.values())
    d = 0.0
    for k in set(a) | set(b):
        p, q = a[k] / na, b[k] / nb
        m = (p + q) / 2
        if p:
            d += p / 2 * math.log2(p / m)
        if q:
            d += q / 2 * math.log2(q / m)
    return math.sqrt(max(d, 0.0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="label=path, e.g. A=~/thesis_runs/ares/<run>")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--day", type=int, default=0)
    ap.add_argument("--hours", default="6-10", help="sim-hour window [h0, h1)")
    args = ap.parse_args()
    h0, h1 = map(int, args.hours.split("-"))
    steps = (h1 - h0) * 12
    out = args.out.expanduser()
    out.mkdir(parents=True, exist_ok=True)

    runs = {}
    for spec in args.runs:
        label, path = spec.split("=", 1)
        runs[label] = (Path(path).expanduser(), *collect(Path(path).expanduser(), args.day, h0, h1, steps))
    labels = list(runs)

    keys = list(dict.fromkeys(k for _, s, *_ in runs.values() for k in s))
    with open(out / "scalars.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["metric"] + labels)
        for k in keys:
            w.writerow([k] + [runs[l][1].get(k) for l in labels])

    pairs = list(itertools.combinations(labels, 2))
    feats = list(dict.fromkeys(k for _, _, d, *_ in runs.values() for k in d))
    div = {}
    for a, b in pairs:
        for k in feats:
            div[(a, b, k)] = js_distance(runs[a][2][k], runs[b][2][k])
        common = set(runs[a][3]) & set(runs[b][3])
        div[(a, b, "same_first_plan_target_share")] = sum(runs[a][3][x] == runs[b][3][x] for x in common) / len(common)
    feats.append("same_first_plan_target_share")
    with open(out / "divergence.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["feature"] + [f"{a} vs {b}" for a, b in pairs])
        for k in feats:
            w.writerow([k] + [round(div[(a, b, k)], 4) for a, b in pairs])

    fmt = lambda v: "" if v is None else (f"{v:.4g}" if isinstance(v, float) else str(v))  # noqa: E731
    with open(out / "summary.md", "w") as f:
        f.write(f"# Run comparison, day {args.day} {h0:02d}:00-{h1:02d}:00\n\n")
        for l in labels:
            f.write(f"- **{l}**: {runs[l][0].name} ({len(runs[l][4])} frozen agents excluded)\n")
        f.write("\n## Scalars\n\n| metric | " + " | ".join(labels) + " |\n|---|" + "---|" * len(labels) + "\n")
        for k in keys:
            f.write(f"| {k} | " + " | ".join(fmt(runs[l][1].get(k)) for l in labels) + " |\n")
        f.write("\n## Distribution distance (Jensen-Shannon, 0 = identical, 1 = disjoint)\n\n"
                "`same_first_plan_target_share` is the share of agents whose first plan has the same target "
                "in both runs (higher = more alike).\n\n| feature | "
                + " | ".join(f"{a} vs {b}" for a, b in pairs) + " |\n|---|" + "---|" * len(pairs) + "\n")
        for k in feats:
            f.write(f"| {k} | " + " | ".join(f"{div[(a, b, k)]:.4f}" for a, b in pairs) + " |\n")
    (out / "analysis_meta.json").write_text(json.dumps(
        {"runs": {l: str(runs[l][0]) for l in labels}, "day": args.day, "hours": [h0, h1],
         "excluded": {l: sorted(runs[l][4]) for l in labels}}, indent=1))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
