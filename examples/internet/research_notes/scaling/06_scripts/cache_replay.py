"""Replay of an exact-match cache over plan_logs.jsonl (keys lower-cased, with
punctuation stripped): how often a step intention, plan target or whole plan
was seen before, across all agents and within the same agent. Used to judge
AGA-style reuse; see 06_aga_review_and_call_audit.md section 7.

Usage: python3 cache_replay.py logs/<run>/plan_logs/plan_logs.jsonl [more ...]
"""
import json, sys, re, collections

def norm(s):
    return re.sub(r"[^a-z0-9 ]+", "", s.lower()).strip()

def analyse(path):
    rows = []
    for l in open(path):
        try:
            rows.append(json.loads(l))
        except Exception:
            pass
    rows.sort(key=lambda d: d["timestamp"])
    agents = len({d["agent_id"] for d in rows})
    print(f"== {path}\n plans={len(rows)} agents={agents}")
    for label, items in (
        ("step intention", [(d["agent_id"], norm(s["intention"]), d["sim_time"]) for d in rows for s in d["steps"]]),
        ("step (intention,type)", [(d["agent_id"], (norm(s["intention"]), s.get("type")), d["sim_time"]) for d in rows for s in d["steps"]]),
        ("plan target", [(d["agent_id"], norm(d["plan_target"]), d["sim_time"]) for d in rows]),
        ("plan (need,target)", [(d["agent_id"], (d["need"], norm(d["plan_target"])), d["sim_time"]) for d in rows]),
        ("whole plan (target+steps)", [(d["agent_id"], (norm(d["plan_target"]), tuple(norm(s["intention"]) for s in d["steps"])), d["sim_time"]) for d in rows]),
    ):
        seen_g, seen_a = set(), set()
        hit_g = hit_a = 0
        for a, k, _ in items:
            hit_g += k in seen_g
            hit_a += (a, k) in seen_a
            seen_g.add(k)
            seen_a.add((a, k))
        n = len(items)
        cnt = collections.Counter(k for _, k, _ in items)
        top = sum(v for _, v in cnt.most_common(50))
        print(f" {label:28s} n={n:6d} distinct={len(cnt):5d} | hit global={hit_g/n:5.1%} per-agent={hit_a/n:5.1%} | top-50 keys cover {top/n:5.1%}")
    # new distinct intentions per quarter of the run (saturation curve)
    items = [norm(s["intention"]) for d in rows for s in d["steps"]]
    q = max(1, len(items) // 8)
    seen = set(); out = []
    for i in range(0, len(items), q):
        chunk = items[i:i+q]
        new = sum(1 for k in chunk if k not in seen and not seen.add(k))
        out.append(f"{new/len(chunk):.0%}")
    print(" share of step intentions never seen before, by eighth of run:", " ".join(out))
    cnt = collections.Counter(items)
    print(" top intentions:", cnt.most_common(12))

for p in sys.argv[1:]:
    analyse(p)
