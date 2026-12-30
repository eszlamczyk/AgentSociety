"""Day-by-day drift analysis of a multi-day run.

Question: does agent behaviour stay stable from simulated day to day, or does
it collapse / drift (fewer distinct plans, sites, emotions; agents repeating
yesterday exactly)? Reads only the run directory; writes to a separate output
directory:

    <out>/summary.csv, summary.md     one row per simulated day
    <out>/day_N/*.csv                 per-day distributions and hourly profiles
    <out>/figures/*.png               small multiples, one measure per panel

Agents in --exclude (or auto-detected from "tick aborted" lines in sim-*.log)
are dropped from every metric.

    python metrics/week_drift.py ~/thesis_runs/ares/1000_7d_2026-12-20 \
        --out ~/thesis_runs/analysis/1000_7d_2026-12-20
"""
from __future__ import annotations

import argparse
import collections
import csv
import glob
import json
import math
import re
import sqlite3
from pathlib import Path

STEP_S = 300

# Coarse activity groups for the status "action" strings (a step intention).
# First match wins; order matters ("Prepare for work commute" -> travel).
GROUPS = [
    ("planning", r"^planning$"),
    ("travel", r"\b(go|going|return|returning|commute|walk|drive|head|travel|leave)\b"),
    ("sleep", r"\b(sleep|bed|nap|rest)\b"),
    ("meal", r"\b(meal|cook|eat|breakfast|lunch|dinner|snack|food)\b"),
    ("work", r"\b(work|email|meeting|project|office|task|report|class|lesson|teach|study)\b"),
    ("shopping", r"\b(shop|shopping|grocery|groceries|buy|purchase|store)\b"),
    ("social", r"\b(friend|chat|call|message|family|social|visit|talk)\b"),
    ("leisure", r"\b(movie|stream|relax|read|watch|game|music|tv|hobby|unwind|exercise|gym|park)\b"),
]
GROUP_RE = [(g, re.compile(p, re.I)) for g, p in GROUPS]


def group_of(action: str) -> str:
    for g, rx in GROUP_RE:
        if rx.search(action or ""):
            return g
    return "other"


def parse_sim_time(s: str) -> tuple[int, int]:
    """'day3 14:05:01' -> (3, hour 14)."""
    m = re.match(r"day(\d+) (\d+):", s)
    return int(m[1]), int(m[2])


def entropy(counter: collections.Counter) -> float:
    n = sum(counter.values())
    return -sum(c / n * math.log2(c / n) for c in counter.values() if c) if n else 0.0


def jaccard(a: set, b: set) -> float | None:
    if not a and not b:
        return None
    return len(a & b) / len(a | b)


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def distinct_n(texts, n=2) -> float | None:
    grams = total = 0
    seen = set()
    for t in texts:
        w = t.lower().split()
        for i in range(len(w) - n + 1):
            seen.add(tuple(w[i:i + n]))
            total += 1
    return len(seen) / total if total else None


def jsonl(path):
    with open(path) as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def write_counter(path: Path, counter: collections.Counter, key: str, top: int | None = None):
    n = sum(counter.values())
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([key, "count", "share"])
        for k, c in counter.most_common(top):
            w.writerow([k, c, round(c / n, 5) if n else 0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--exclude", default="auto", help="comma-separated agent ids, 'auto' or 'none'")
    args = ap.parse_args()
    run, out = args.run.expanduser(), args.out.expanduser()
    out.mkdir(parents=True, exist_ok=True)

    if args.exclude == "auto":
        excl = set()
        for log in glob.glob(str(run / "sim-*.log")):
            with open(log, errors="replace") as f:
                for line in f:
                    m = re.search(r"InternetAgent_(\d+): tick aborted", line)
                    if m:
                        excl.add(int(m[1]))
    elif args.exclude == "none":
        excl = set()
    else:
        excl = {int(x) for x in args.exclude.split(",")}

    db = sqlite3.connect(run / "agentsociety_home" / "sqlite.db")
    prefix = db.execute("select name from sqlite_master where name like '%_agent_status'").fetchone()[0][: -len("agent_status")]
    n_agents_total = db.execute(f"select count(*) from {prefix}agent_profile").fetchone()[0]
    n_agents = n_agents_total - len(excl)

    days = collections.defaultdict(lambda: collections.defaultdict(collections.Counter))
    hourly = collections.defaultdict(lambda: collections.defaultdict(collections.Counter))  # day -> hour -> key
    steps_per_day = collections.Counter()
    scalars = collections.defaultdict(dict)

    # --- A. activity mix from per-step status -------------------------------
    per_agent_day_actions = collections.defaultdict(set)
    for aid, day, t, action in db.execute(f"select id, day, t, action from {prefix}agent_status"):
        if aid in excl:
            continue
        g = group_of(action)
        days[day]["action"][action] += 1
        days[day]["group"][g] += 1
        hourly[day][int(t) // 3600]["act_" + g] += 1
        per_agent_day_actions[(aid, day)].add(action)
    for day, t in db.execute(f"select day, t from {prefix}agent_status where id = (select min(id) from {prefix}agent_profile)"):
        steps_per_day[day] += 1
    for (aid, day), acts in per_agent_day_actions.items():
        days[day]["_agent_distinct_actions"][aid] = len(acts)

    # --- B. plans -----------------------------------------------------------
    plan_seq = collections.defaultdict(list)  # (aid, day) -> [target,...]
    sat = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in jsonl(run / "plan_logs" / "plan_logs.jsonl"):
        aid = r["agent_id"]
        if aid in excl:
            continue
        day, hour = parse_sim_time(r["sim_time"])
        d = days[day]
        d["plan_target"][r.get("plan_target")] += 1
        d["need"][r.get("need")] += 1
        d["emotion"][r.get("emotion")] += 1
        d["n_steps"][r.get("n_steps")] += 1
        d["_plans_mobility"][bool(r.get("has_any_mobility"))] += 1
        hourly[day][hour]["plans"] += 1
        plan_seq[(aid, day)].append(r.get("plan_target"))
        for k, v in (r.get("satisfaction_after") or {}).items():
            sat[day][k].append(v)

    # --- C. trips -----------------------------------------------------------
    trip_dist = collections.defaultdict(list)
    trip_agents = collections.defaultdict(set)
    for r in jsonl(run / "position_logs" / "position_logs.jsonl"):
        aid = r["agent_id"]
        if aid in excl:
            continue
        day, hour = parse_sim_time(r["sim_time"])
        trip_dist[day].append(r.get("distance") or 0)
        trip_agents[day].add(aid)
        hourly[day][hour]["trips"] += 1

    # --- D. internet --------------------------------------------------------
    site_sets = collections.defaultdict(set)  # (aid, day) -> sites
    for r in jsonl(run / "internet_logs" / "device_usage_logs.jsonl"):
        aid = r["agent_id"]
        if aid in excl:
            continue
        day, hour = parse_sim_time(r["sim_time"])
        d = days[day]
        site = r.get("website") or "(none)"
        d["site"][site] += 1
        d["device_type"][r.get("device_type")] += 1
        d["action_type"][r.get("action_type")] += 1
        d["_visit_success"][bool(r.get("success"))] += 1
        hourly[day][hour]["visits"] += 1
        site_sets[(aid, day)].add(site)

    # --- E. chats and thoughts ---------------------------------------------
    texts = collections.defaultdict(lambda: collections.defaultdict(list))
    for aid, day, t, typ, content in db.execute(f"select id, day, t, type, content from {prefix}agent_dialog"):
        if aid in excl:
            continue
        kind = "message" if typ == 1 else "thought"
        texts[day][kind].append(content or "")
        if typ == 1:
            hourly[day][int(t) // 3600]["messages"] += 1

    # --- per-day scalars ----------------------------------------------------
    all_days = sorted(steps_per_day)
    for day in all_days:
        d, s = days[day], scalars[day]
        hours = steps_per_day[day] * STEP_S / 3600
        s["day"] = day
        s["sim_hours"] = round(hours, 2)
        s["partial_day"] = steps_per_day[day] < 288
        per_ah = lambda n: round(n / n_agents / hours, 4) if hours else None  # noqa: E731
        # activities
        s["distinct_actions"] = len(d["action"])
        s["action_entropy_bits"] = round(entropy(d["action"]), 3)
        s["mean_distinct_actions_per_agent"] = round(mean(list(d["_agent_distinct_actions"].values())) or 0, 2)
        tot = sum(d["group"].values())
        for g, _ in GROUPS + [("other", None)]:
            s[f"share_{g}"] = round(d["group"][g] / tot, 4) if tot else None
        # plans
        np_ = sum(d["plan_target"].values())
        s["plans_per_agent_hour"] = per_ah(np_)
        s["distinct_plan_targets"] = len(d["plan_target"])
        s["plan_target_entropy_bits"] = round(entropy(d["plan_target"]), 3)
        s["mean_plan_steps"] = round(sum(k * c for k, c in d["n_steps"].items() if k is not None) / np_, 3) if np_ else None
        s["share_plans_with_mobility"] = round(d["_plans_mobility"][True] / np_, 4) if np_ else None
        s["distinct_emotions"] = len(d["emotion"])
        s["emotion_entropy_bits"] = round(entropy(d["emotion"]), 3)
        top_emo = d["emotion"].most_common(1)
        s["top_emotion"] = top_emo[0][0] if top_emo else None
        s["top_emotion_share"] = round(top_emo[0][1] / np_, 4) if top_emo else None
        s["need_entropy_bits"] = round(entropy(d["need"]), 3)
        for k, v in sorted(sat[day].items()):
            s[f"mean_{k}"] = round(mean(v), 4)
        # trips
        s["trips_per_agent_hour"] = per_ah(len(trip_dist[day]))
        s["share_agents_with_trip"] = round(len(trip_agents[day]) / n_agents, 4)
        s["mean_trip_km"] = round(mean(trip_dist[day]) / 1000, 3) if trip_dist[day] else None
        # internet
        nv = sum(d["site"].values())
        s["visits_per_agent_hour"] = per_ah(nv)
        s["distinct_sites"] = len(d["site"])
        s["site_entropy_bits"] = round(entropy(d["site"]), 3)
        s["top10_site_share"] = round(sum(c for _, c in d["site"].most_common(10)) / nv, 4) if nv else None
        s["visit_success_rate"] = round(d["_visit_success"][True] / nv, 4) if nv else None
        # chats / thoughts
        msgs, th = texts[day]["message"], texts[day]["thought"]
        s["messages_per_agent_hour"] = per_ah(len(msgs))
        s["distinct_message_ratio"] = round(len(set(msgs)) / len(msgs), 4) if msgs else None
        s["message_distinct2"] = round(distinct_n(msgs, 2), 4) if msgs else None
        s["distinct_thought_ratio"] = round(len(set(th)) / len(th), 4) if th else None
        # routine repetition vs the previous day
        if day - 1 in steps_per_day:
            jt, js, same = [], [], []
            aids = {a for (a, dd) in plan_seq if dd in (day, day - 1)} | {a for (a, dd) in site_sets if dd in (day, day - 1)}
            for a in aids:
                p0, p1 = plan_seq.get((a, day - 1), []), plan_seq.get((a, day), [])
                jt.append(jaccard(set(p0), set(p1)))
                js.append(jaccard(site_sets.get((a, day - 1), set()), site_sets.get((a, day), set())))
                if p0 and p1:
                    same.append(p0 == p1)
            s["jaccard_plan_targets_vs_prev_day"] = round(mean(jt), 4) if mean(jt) is not None else None
            s["jaccard_sites_vs_prev_day"] = round(mean(js), 4) if mean(js) is not None else None
            s["share_agents_identical_plan_sequence"] = round(sum(same) / len(same), 4) if same else None

        # per-day files
        dd = out / f"day_{day}"
        dd.mkdir(exist_ok=True)
        write_counter(dd / "activities.csv", d["action"], "action", 200)
        write_counter(dd / "activity_groups.csv", d["group"], "group")
        write_counter(dd / "plan_targets.csv", d["plan_target"], "plan_target")
        write_counter(dd / "emotions.csv", d["emotion"], "emotion")
        write_counter(dd / "needs.csv", d["need"], "need")
        write_counter(dd / "sites.csv", d["site"], "site")
        write_counter(dd / "device_types.csv", d["device_type"], "device_type")
        write_counter(dd / "internet_action_types.csv", d["action_type"], "action_type")
        keys = sorted({k for h in hourly[day].values() for k in h})
        with open(dd / "hourly.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["hour"] + keys)
            for h in range(24):
                w.writerow([h] + [hourly[day][h][k] for k in keys])

    rows = [scalars[d] for d in all_days]
    cols = list(dict.fromkeys(k for r in rows for k in r))
    with open(out / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)

    meta = {"run": str(run), "agents_total": n_agents_total, "agents_excluded": sorted(excl),
            "agents_analysed": n_agents, "steps_per_day": dict(steps_per_day)}
    (out / "analysis_meta.json").write_text(json.dumps(meta, indent=1))

    # transposed markdown: metric rows x day columns
    with open(out / "summary.md", "w") as f:
        f.write(f"# Day-by-day drift: {run.name}\n\n{n_agents} agents analysed "
                f"({len(excl)} frozen agents excluded). Day 0 starts 06:00; partial days are marked *.\n\n")
        f.write("| metric | " + " | ".join(f"day {r['day']}{'*' if r['partial_day'] else ''}" for r in rows) + " |\n")
        f.write("|---|" + "---|" * len(rows) + "\n")
        for c in cols:
            if c in ("day", "partial_day"):
                continue
            f.write(f"| {c} | " + " | ".join("" if r.get(c) is None else str(r.get(c)) for r in rows) + " |\n")

    figures(out, rows)
    print(f"wrote {out}")


def figures(out: Path, rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    BLUE, INK, INK2 = "#257de0", "#191919", "#666666"
    panels = [
        ("plans_per_agent_hour", "Plans / agent / hour"),
        ("trips_per_agent_hour", "Trips / agent / hour"),
        ("visits_per_agent_hour", "Site visits / agent / hour"),
        ("messages_per_agent_hour", "Chat messages / agent / hour"),
        ("distinct_plan_targets", "Distinct plan targets"),
        ("plan_target_entropy_bits", "Plan-target entropy (bits)"),
        ("distinct_sites", "Distinct sites"),
        ("site_entropy_bits", "Site entropy (bits)"),
        ("emotion_entropy_bits", "Emotion entropy (bits)"),
        ("top_emotion_share", "Share of most common emotion"),
        ("distinct_message_ratio", "Distinct messages / messages"),
        ("share_agents_identical_plan_sequence", "Agents repeating yesterday's plans"),
        ("jaccard_plan_targets_vs_prev_day", "Plan-target overlap vs yesterday"),
        ("jaccard_sites_vs_prev_day", "Site overlap vs yesterday"),
        ("share_sleep", "Share of agent-steps: sleep"),
        ("share_travel", "Share of agent-steps: travel"),
    ]
    full = [r for r in rows if not r["partial_day"] or r["day"] == 0]
    fig, axes = plt.subplots(4, 4, figsize=(16, 12), constrained_layout=True)
    for ax, (key, title) in zip(axes.flat, panels):
        pts = [(r["day"], r.get(key)) for r in full if r.get(key) is not None]
        ax.axvspan(4.5, 6.5, color="#f0f0f0", lw=0, zorder=0)
        if pts:
            x, y = zip(*pts)
            ax.plot(x, y, color=BLUE, lw=2, marker="o", ms=8, markeredgecolor="white", markeredgewidth=2, zorder=3)
            ax.set_ylim(0, max(max(y) * 1.15, 0.05))
            ax.set_xlim(-0.4, 6.5)
        ax.set_title(title, color=INK, fontsize=11, loc="left")
        ax.set_xlabel("simulated day", color=INK2, fontsize=9)
        ax.tick_params(colors=INK2, labelsize=9)
        ax.grid(axis="y", color="#e6e6e6", lw=0.8)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color("#cccccc")
    fig.suptitle("Day-by-day behaviour, y from 0. Day 0 = Monday 06:00-24:00 (no night, so rates are high); grey = weekend (days 5-6); partial day 7 omitted", color=INK, fontsize=13, x=0.01, ha="left")
    (out / "figures").mkdir(exist_ok=True)
    fig.savefig(out / "figures" / "drift_small_multiples.png", dpi=130)


if __name__ == "__main__":
    main()
