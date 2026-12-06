"""Cheap diversity indicators from plan_logs.jsonl, for before/after checks of
any change to prompts or call structure (06_aga_review_and_call_audit.md
section 8.2). Text keys are lower-cased with punctuation stripped.

The emotion word is the one stored when the plan was generated; an agent's
first plan always carries the default "Relief", so it is reported for plans
#2+ only.

Usage: python3 diversity_baseline.py logs/<run>/plan_logs/plan_logs.jsonl [more ...]
"""
import collections
import json
import math
import re
import sys


def norm(s):
    return re.sub(r"[^a-z0-9 ]+", "", str(s).lower()).strip()


def entropy(counter):
    n = sum(counter.values())
    return -sum(v / n * math.log2(v / n) for v in counter.values()) if n else 0.0


def summarise(path):
    rows = [json.loads(line) for line in open(path)]
    rows.sort(key=lambda d: d["timestamp"])
    by_agent = collections.defaultdict(list)
    for d in rows:
        by_agent[d["agent_id"]].append(d)
    targets = collections.Counter(norm(d["plan_target"]) for d in rows)
    intentions = collections.Counter(norm(s["intention"]) for d in rows for s in d["steps"])
    whole = collections.Counter(
        (norm(d["plan_target"]), tuple(norm(s["intention"]) for s in d["steps"])) for d in rows
    )
    later = [d for v in by_agent.values() for d in v[1:]]
    emotions = collections.Counter(d.get("emotion") for d in later)
    pairs = [(p, q) for v in by_agent.values() for p, q in zip(v, v[1:])]
    same_target = sum(norm(p["plan_target"]) == norm(q["plan_target"]) for p, q in pairs)
    n_steps = collections.Counter(d.get("n_steps") for d in rows)
    top_emotion = emotions.most_common(1)[0] if emotions else (None, 0)
    print(f"== {path}")
    print(f" plans {len(rows)}, agents with a plan {len(by_agent)}")
    print(f" plan targets: {len(targets)} distinct, entropy {entropy(targets):.2f} bits")
    print(f" step intentions: {sum(intentions.values())} total, {len(intentions)} distinct "
          f"({len(intentions) / sum(intentions.values()):.0%}), entropy {entropy(intentions):.2f} bits")
    print(f" whole plans distinct: {len(whole) / len(rows):.0%}")
    print(f" new plan repeats the agent's previous target: {same_target / max(1, len(pairs)):.1%} of {len(pairs)} pairs")
    print(f" plans at the maximum of 6 steps: {n_steps.get(6, 0) / len(rows):.0%}")
    print(f" emotion word, plans #2+: {len(emotions)} distinct, entropy {entropy(emotions):.2f} bits, "
          f"top {top_emotion[0]} {top_emotion[1] / max(1, len(later)):.0%}")


for p in sys.argv[1:]:
    summarise(p)
