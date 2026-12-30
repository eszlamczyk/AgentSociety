"""
Figures for the 2026-12-10 thesis workshop ("Real or Fake?" game + bug zoo + scale).

Reuses the loaders of ``real_vs_sim.py`` (real report decoding, sim event table) and
``compare_runs.py`` (trips, sleep). Writes slide-sized PDFs with Polish labels and a
text file with the answer key for the blind rounds. The real data stays local: only
aggregates (CCDF points, scalars, hourly profiles) end up in the figures.

Rounds (see the workshop plan doc):
    1  odd one out: IPs per ID-hour (mean)         sim inside the real range
    2  odd one out: Zipf slope of top sites        sim inside the real range
    3  A vs B: sessions per active ID-day (CCDF)   obvious fake
    4  A vs B: candidate household size            obvious fake
    5  A vs B: hourly activity by IP class         bait and switch, both panels real

Usage:
    ../../.venv/bin/python metrics/workshop_figures.py --out ~/agh/thesis/workshop_2026-12-10/figures
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import compare_runs as cr  # noqa: E402
import real_vs_sim as rvs  # noqa: E402

EXAMPLE = HERE.parent
OCT_RUN = EXAMPLE / "archive/100_agent_fullday_all_fixes_2026-10-10"
MAY_RUN = EXAMPLE / "part1_archive/run_logs/100agent_fullday"
JUL_RUN = EXAMPLE / "archive/20_base_run"
THR_RUNS = {"zwykły prompt": EXAMPLE / "logs/throughput/vllm_1000a_4h_nosummary",
            "stały prefiks (cache)": EXAMPLE / "logs/throughput/vllm_1000a_4h_prefix"}

PL = {"Berlin": "Berlin", "Croatia": "Chorwacja", "Serbia": "Serbia",
      "Masovia": "Warszawa (Mazowsze)", "England": "Londyn (Anglia)"}

INK = "#2A1B81"      # blind panels: one neutral colour for both
REAL = "#8a8a8a"
BAND = "#e6e6e6"
SIM = "#f47230"
SIM2 = "#257de0"
CLS_COLORS = {"fixed_small": "#257de0", "mobile": "#00b894", "fixed_large": "#6a4ce2"}
CLS_PL = {"fixed_small": "domowe (≤10 ID)", "mobile": "mobilne (antena)",
          "fixed_large": "biura, publiczne Wi-Fi (>10 ID)"}

plt.rcParams.update({"font.size": 11, "axes.titlesize": 12, "axes.labelsize": 10.5,
                     "xtick.labelsize": 10, "ytick.labelsize": 10, "legend.fontsize": 9.5,
                     "pdf.fonttype": 42})


def style(ax, title=None, xlabel=None, ylabel=None):
    if title:
        ax.set_title(title, loc="left", color="#191919")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bbbbbb")
    ax.tick_params(colors="#555555")
    ax.grid(True, color="#eeeeee", linewidth=0.6)
    ax.set_axisbelow(True)
    if xlabel:
        ax.set_xlabel(xlabel, color="#555555")
    if ylabel:
        ax.set_ylabel(ylabel, color="#555555")


def save(fig, out: Path, name: str):
    fig.savefig(out / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("  wrote", out / name)


# ---------------------------------------------------------------------------
# Rounds 1-5: A vs B, two identical-looking panels
# ---------------------------------------------------------------------------

REAL_LABEL = "Dane rzeczywiste"  # rounds 1-4 must not name the region (only round 5 may)


def ab_panels(series, draw, out, stem, key, rng, ylabel, xlabel, sharey=True, region=None):
    """series: list of (shown name, is_sim, data). draw(ax, data, color).
    region: the real region behind REAL_LABEL, recorded in the presenter key only."""
    series = list(series)
    rng.shuffle(series)
    key[stem] = {"A": series[0][0], "B": series[1][0]}
    if region:
        key[stem]["real_region"] = PL[region]
    for reveal in (False, True):
        fig, axs = plt.subplots(1, 2, figsize=(9.6, 3.6), sharey=sharey)
        for ax, letter, (name, is_sim, data) in zip(axs, "AB", series):
            col = (SIM if is_sim else REAL) if reveal else INK
            draw(ax, data, col)
            title = f"{letter}: {name}" if reveal else letter
            style(ax, title, xlabel)
        axs[0].set_ylabel(ylabel, color="#555555")
        fig.tight_layout()
        save(fig, out, f"{stem}_{'reveal' if reveal else 'blind'}.pdf")


def bars(xlabels):
    def draw(ax, ys, col):
        x = np.arange(len(xlabels))
        ax.bar(x, ys, color=col, width=0.7)
        ax.set_xticks(x, xlabels)
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    return draw



def closest_region(real_by_region, sim_vec, dist):
    """The real region hardest to tell from the sim (rounds 1-2 should be hard)."""
    return min(real_by_region, key=lambda r: dist(real_by_region[r], sim_vec))


def round1_ips(panels, sim, out, key, rng):
    """IPs one ID uses within an hour: shares of ID-hours with 1, 2-3, 4+ IPs (log y)."""
    def pmf(c2):  # 4+ dropped: sim has none and an empty log bar would give it away
        return np.array([1 - c2, c2])
    p = rvs.real_panel(panels, "M2.7 IPs per ID-hour")
    real = {}
    for r, (x, y, _) in p["regions"].items():
        c = dict(zip(np.asarray(x, float), np.asarray(y, float)))
        real[r] = pmf(c[2.0])
    simv = pmf(rvs.ccdf_at(sim.m.ips_per_id_hour(), np.array([2.0]))[0])
    region = closest_region(real, simv, lambda a, b: abs(np.log10(a[1]) - np.log10(b[1])))
    labels = ["1 IP", "2 lub więcej IP"]

    def draw(ax, ys, col):
        x = np.arange(len(labels))
        ax.bar(x, ys, color=col, width=0.55)
        ax.set_xticks(x, labels)
        ax.set_yscale("log")
        ax.set_ylim(1e-3, 2)
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{100 * v:g}%"))
        for xi, v in zip(x, ys):
            ax.text(xi, v * 1.25, f"{100 * v:.1f}%", ha="center", fontsize=10, color="#555555")
    ab_panels([(REAL_LABEL, False, real[region]), ("Symulacja", True, simv)], draw, out,
              "r1_ips", key, rng, "odsetek ID-godzin (skala log)", "liczba różnych IP w ciągu godziny",
              region=region)
    return {"region": region, "labels": labels,
            "real": np.round(real[region], 5).tolist(), "sim": np.round(simv, 5).tolist(),
            "real_2plus_all": {r: round(float(v[1:].sum()), 4) for r, v in real.items()}}


def round2_mobile_day(panels, sim, out, key, rng):
    """When ID-hours on mobile (antenna) IPs happen, weekday, normalised to 1."""
    p = rvs.real_panel(panels, "M4.3 Active ID-hours on mobile IPs · weekday")
    real = {r: np.asarray(y, float) / np.sum(y) for r, (_, y, _) in p["regions"].items()}
    simv = sim.m.diurnal_share("mobile")
    region = closest_region(real, simv, lambda a, b: np.abs(a - b).sum())
    hours = np.arange(24)

    def draw(ax, ys, col):
        ax.fill_between(hours, 0, ys, color=col, alpha=0.18, linewidth=0)
        ax.plot(hours, ys, color=col, linewidth=2)
        ax.set_xticks([0, 6, 12, 18, 23])
        ax.set_xlim(0, 23)
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ab_panels([(REAL_LABEL, False, real[region]), ("Symulacja", True, simv)], draw, out,
              "r2_mobile", key, rng, "udział w ID-godzinach na IP mobilnych", "godzina (dzień roboczy)",
              region=region)
    pk = lambda v: int(np.argmax(v))
    return {"region": region, "L1": round(float(np.abs(real[region] - simv).sum()), 3),
            "peak_hour": {"real": pk(real[region]), "sim": pk(simv)},
            "peak_share": {"real": round(float(real[region].max()), 3), "sim": round(float(simv.max()), 3)},
            "share_18_23": {"real": round(float(real[region][18:].sum()), 3), "sim": round(float(simv[18:].sum()), 3)},
            "share_0_5": {"real": round(float(real[region][:6].sum()), 3), "sim": round(float(simv[:6].sum()), 3)}}


def round3_sessions(panels, sim, out, key, rng, region="Masovia"):
    p = rvs.real_panel(panels, "M4.5 Sessions per active ID-day")
    x, y, _ = p["regions"][region]
    grid = np.asarray(x, dtype=float)
    sim_y = rvs.ccdf_at(sim.m.sessions_per_id_day(), grid)
    labels = [f"≥{int(g)}" for g in grid]
    ab_panels([(REAL_LABEL, False, np.asarray(y, float)), ("Symulacja", True, sim_y)],
              bars(labels), out, "r3_sessions", key, rng,
              "odsetek ID", "sesje dziennie (przerwa > 30 min = nowa sesja)", region=region)
    return {"real": dict(zip(labels, np.round(y, 3))), "sim": dict(zip(labels, np.round(sim_y, 3)))}


def round4_households(panels, sim, out, key, rng, region="Berlin", top=8):
    p = rvs.real_panel(panels, "M3.7 Candidate household size")
    x, y, _ = p["regions"][region]
    x, y = np.asarray(x, float), np.asarray(y, float)
    sizes = list(range(2, top + 1))
    real = [y[x == s].sum() for s in sizes[:-1]] + [y[x >= top].sum()]
    real = np.array(real) / np.sum(real)
    hh = sim.m.household_sizes()
    simv = np.array([(hh == s).mean() for s in sizes[:-1]] + [(hh >= top).mean()])
    labels = [str(s) for s in sizes[:-1]] + [f"{top}+"]
    ab_panels([(REAL_LABEL, False, real), ("Symulacja", True, simv)], bars(labels), out,
              "r4_households", key, rng, "odsetek grup", "liczba ID za jednym domowym IP",
              region=region)
    return {"real": dict(zip(labels, np.round(real, 3))), "sim": dict(zip(labels, np.round(simv, 3)))}


def class_mix(panels, region):
    """ID-hours by local hour, stacked by IP class: class share x class day profile."""
    mix = {}
    for cls, metric in [("fixed_small", "Share of hourly edges on fixed_small IPs"),
                        ("mobile", "Share of hourly edges on mobile IPs"),
                        ("fixed_large", "Share of hourly edges on fixed_large IPs")]:
        p = rvs.real_panel(panels, f"M4.3 Active ID-hours on {cls} IPs · weekday")
        _, prof, _ = p["regions"][region]
        prof = np.asarray(prof, float)
        mix[cls] = rvs.REAL_SCALARS[metric][region] * prof / prof.sum()
    return mix


def pick_bait_pair(panels):
    mixes = {r: class_mix(panels, r) for r in rvs.REGIONS}
    best = None
    for i, a in enumerate(rvs.REGIONS):
        for b in rvs.REGIONS[i + 1:]:
            d = sum(np.abs(mixes[a][c] - mixes[b][c]).sum() for c in CLS_COLORS)
            if best is None or d > best[0]:
                best = (d, a, b)
    return best, mixes


def round5_bait(panels, out, key, rng):
    (dist, a, b), mixes = pick_bait_pair(panels)
    hours = np.arange(24)

    def draw(ax, mix, _col):
        bottom = np.zeros(24)
        for cls in ("fixed_small", "mobile", "fixed_large"):
            ax.fill_between(hours, bottom, bottom + mix[cls], color=CLS_COLORS[cls], alpha=0.85,
                            linewidth=0, label=CLS_PL[cls])
            bottom += mix[cls]
        ax.set_xticks([0, 6, 12, 18, 23])
        ax.set_xlim(0, 23)

    series = [(PL[a], False, mixes[a]), (PL[b], False, mixes[b])]
    rng.shuffle(series)
    key["r5_bait"] = {"A": series[0][0], "B": series[1][0], "note": "both real"}
    for reveal in (False, True):
        fig, axs = plt.subplots(1, 2, figsize=(9.6, 3.9), sharey=True)
        for ax, letter, (name, _, mix) in zip(axs, "AB", series):
            draw(ax, mix, None)
            style(ax, f"{letter}: {name}" if reveal else letter, "godzina (dzień roboczy)")
        axs[0].set_ylabel("udział w aktywnych ID-godzinach", color="#555555")
        h, l = axs[0].get_legend_handles_labels()
        fig.legend(h, l, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.06))
        fig.tight_layout(rect=(0, 0.06, 1, 1))
        save(fig, out, f"r5_bait_{'reveal' if reveal else 'blind'}.pdf")
    return {"pair": [a, b], "L1": round(float(dist), 3),
            "class_share": {r: {c: rvs.REAL_SCALARS[m][r] for c, m in
                                [("fixed_small", "Share of hourly edges on fixed_small IPs"),
                                 ("mobile", "Share of hourly edges on mobile IPs"),
                                 ("fixed_large", "Share of hourly edges on fixed_large IPs")]}
                            for r in (a, b)}}


# ---------------------------------------------------------------------------
# Scorecard (reveal summary): all comparable scalars, sim vs real range
# ---------------------------------------------------------------------------

SCORE_METRICS = [
    ("IPs per ID-hour (mean)", "IP na ID-godzinę"),
    ("Zipf slope (top sites)", "nachylenie Zipfa (strony)"),
    ("Share of hourly edges on mobile IPs", "udział krawędzi na IP mobilnych"),
    ("Returns A→B→A ≤2h per 1e6 edges", "powroty A→B→A ≤2 h (na 1e6)"),
    ("IP switches A→B ≤1h per 1e6 edges", "przełączenia A→B ≤1 h (na 1e6)"),
    ("Hourly snapshot Jaccard (mean)", "Jaccard godzina→godzina"),
    ("Sessions per active ID-day (median)", "sesje na ID-dzień (mediana)"),
    ("Home IPs with exactly 1 phone (1P)", "domowe IP z 1 telefonem"),
    ("Households of 2 IDs (share of groups ≥2)", "gospodarstwa 2-osobowe"),
    ("Share of hourly edges on fixed_large IPs", "udział IP biur / publ. Wi-Fi"),
]


def scorecard(sim, out):
    fig, axs = plt.subplots(len(SCORE_METRICS), 1, figsize=(8.6, 0.48 * len(SCORE_METRICS) + 0.5))
    rows = []
    for ax, (m, label) in zip(axs, SCORE_METRICS):
        real = list(rvs.REAL_SCALARS[m].values())
        v = sim.point[m]
        lo, hi = sim.ci[m]
        rlo, rhi = min(real), max(real)
        if rlo <= v <= rhi:
            verdict = "w zakresie"
        elif lo <= rhi and hi >= rlo:
            verdict = "CI zachodzi"
        else:
            verdict = "poniżej" if v < rlo else "powyżej"
        rows.append((label, rlo, rhi, v, verdict))
        allv = real + [v, lo, hi]
        a, b = min(allv), max(allv)
        pad = (b - a) * 0.08 or 0.05
        ax.axvspan(rlo, rhi, color=BAND, zorder=0)
        ax.scatter(real, [0.25] * 5, color=REAL, s=14, zorder=2)
        ax.hlines(-0.25, lo, hi, color=SIM, linewidth=2, zorder=3)
        ax.scatter([v], [-0.25], color=SIM, s=40, zorder=4, edgecolor="white")
        ax.set_xlim(a - pad, b + pad)
        ax.set_yticks([])
        ax.set_ylim(-0.6, 0.6)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.tick_params(labelsize=8, colors="#777777")
        ok = verdict in ("w zakresie", "CI zachodzi")
        ax.text(-0.02, 0, label, transform=ax.transAxes, ha="right", va="center", fontsize=9.5)
        ax.text(1.02, 0, verdict, transform=ax.transAxes, ha="left", va="center", fontsize=9,
                color="#00866a" if ok else "#c0392b")
    fig.subplots_adjust(left=0.34, right=0.86, hspace=1.1, top=0.97, bottom=0.04)
    save(fig, out, "scorecard.pdf")
    return rows


# ---------------------------------------------------------------------------
# Bug zoo, agent diary, scale
# ---------------------------------------------------------------------------

def longest_same_target(run_dir: Path):
    rows = [json.loads(l) for l in open(run_dir / "plan_logs/plan_logs.jsonl")]
    by = defaultdict(list)
    for r in rows:
        by[r["agent_id"]].append(r)
    best, looping = {}, 0
    for a, rs in by.items():
        rs.sort(key=lambda r: cr._sim_secs(r["sim_time"]))
        run = mx = 1
        for i in range(1, len(rs)):
            run = run + 1 if rs[i]["plan_target"] == rs[i - 1]["plan_target"] else 1
            mx = max(mx, run)
        best[a] = mx
        looping += mx >= 3
    return best, looping, len(by)


def diary(run_dir: Path, agent: int, t0="day0 10:00", t1="day0 12:30"):
    rows = [json.loads(l) for l in open(run_dir / "plan_logs/plan_logs.jsonl")]
    rs = sorted((r for r in rows if r["agent_id"] == agent), key=lambda r: cr._sim_secs(r["sim_time"]))
    return [(r["sim_time"][5:10], r["plan_target"], r["emotion"],
             r["satisfaction_before"]["social_satisfaction"],
             "; ".join(s["intention"] for s in r["steps"]))
            for r in rs if t0 <= r["sim_time"] <= t1]


def bugzoo_trips(may, octo, out):
    fig, axs = plt.subplots(1, 2, figsize=(9.6, 3.2), sharey=True)
    for ax, run, col, name in [(axs[0], may, SIM, "maj 2026 (przed)"), (axs[1], octo, SIM2, "październik 2026 (po)")]:
        tpa = run.trips_per_agent()
        still = int((tpa == 0).sum())
        bins = np.arange(-0.5, 41.5, 1)
        ax.hist(np.minimum(tpa, 40), bins=bins, color=col, edgecolor="white", linewidth=0.4)
        style(ax, f"{name}: {still} na 100 bez ruchu", "przejazdy agenta w ciągu doby")
    axs[0].set_ylabel("liczba agentów", color="#555555")
    fig.tight_layout()
    save(fig, out, "bug_trips.pdf")


def bugzoo_sleep(octo, out):
    act = octo.sleep_active_by_hour()
    hours = np.arange(24)
    order = np.r_[6:24, 0:6]
    fig, ax = plt.subplots(figsize=(8.4, 3.0))
    ax.axvspan(15.5, 23.5, color="#dddddd", alpha=0.5, lw=0)
    ax.text(19.5, act.max() * 1.02, "noc 22–06", ha="center", fontsize=9, color="#555555")
    ax.axvspan(6.5, 11.5, color=SIM, alpha=0.10, lw=0)
    ax.text(9, act.max() * 1.02, "drzemka 13–17", ha="center", fontsize=9, color=SIM)
    ax.plot(np.arange(24), act[order], "-o", color="#6a4ce2", lw=2, ms=4)
    ax.set_xticks(np.arange(24)[::2], [f"{h:02d}" for h in order[::2]])
    ax.set_ylim(0, act.max() * 1.12)
    style(ax, None, "godzina symulacji (start 06:00)", "agenci w planie snu (na 100)")
    save(fig, out, "bug_sleep.pdf")
    return {"day_peak_13_17": int(act[13:18].max()), "night_mean": float(act[np.r_[0:6, 22:24]].mean())}


def scale_plot(out):
    fig, ax = plt.subplots(figsize=(7.4, 3.4))
    res = {}
    for (name, d), col in zip(THR_RUNS.items(), [REAL, SIM2]):
        steps = cr.csv.DictReader(open(d / "metrics_output/steps.csv"))
        wall = np.cumsum([float(s["wall_time_s"]) for s in steps]) / 60
        sim_h = np.arange(1, len(wall) + 1) * 5 / 60
        ax.plot(sim_h, wall, color=col, lw=2.2, label=f"{name}: {wall[-1]:.0f} min")
        res[name] = round(float(wall[-1]), 1)
    xs = np.array([0, 4])
    ax.plot(xs, xs * 60, color="#c0392b", lw=1, ls="--", label="czas rzeczywisty")
    ax.set_xlim(0, 4.05)
    ax.set_ylim(0, 130)
    ax.legend(frameon=False, loc="upper left")
    style(ax, None, "czas symulowany [h]", "czas zegarowy [min]")
    save(fig, out, "scale_1000.pdf")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--real", default=str(EXAMPLE / "real_data/graph_metrics_weekly.html"))
    ap.add_argument("--boot", type=int, default=200)
    ap.add_argument("--seed", type=int, default=20261214)  # sim panel order A,B,B,A in rounds 1-4
    a = ap.parse_args()
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(a.seed)
    key, facts = {}, {}

    panels = rvs.load_real_panels(Path(a.real))
    sim = rvs.SimRun(OCT_RUN, "Oct 2026", SIM, "device", a.boot, seed=0)

    facts["r1"] = round1_ips(panels, sim, out, key, rng)
    facts["r2"] = round2_mobile_day(panels, sim, out, key, rng)
    facts["r3"] = round3_sessions(panels, sim, out, key, rng)
    facts["r4"] = round4_households(panels, sim, out, key, rng)
    facts["r5"] = round5_bait(panels, out, key, rng)
    facts["scorecard"] = [(l, lo, hi, round(v, 4), vd) for l, lo, hi, v, vd in scorecard(sim, out)]

    may, octo = cr.Run(MAY_RUN, "May", 100), cr.Run(OCT_RUN, "Oct", 100)
    bugzoo_trips(may, octo, out)
    facts["sleep"] = bugzoo_sleep(octo, out)
    for name, d in [("jul_20", JUL_RUN), ("oct_100", OCT_RUN)]:
        best, looping, n = longest_same_target(d)
        facts[f"loops_{name}"] = {"max": max(best.values()), "agents_ge3": looping, "agents": n}
    facts["scale_min"] = scale_plot(out)
    facts["diary_agent13"] = diary(JUL_RUN, 13)

    (out.parent / "blind_key.txt").write_text(json.dumps(key, indent=2, ensure_ascii=False) + "\n")
    (out.parent / "figure_facts.json").write_text(json.dumps(facts, indent=2, ensure_ascii=False, default=str) + "\n")
    print(json.dumps(key, indent=2, ensure_ascii=False))
    print(json.dumps({k: v for k, v in facts.items() if k != "diary_agent13"}, indent=2, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
