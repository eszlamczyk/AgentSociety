"""
Real-vs-simulated comparison of the ID–IP–site graph (proof of concept).

The real side is read straight out of the pandoc/Plotly reports in
``real_data/graph_metrics_{weekly,monthly}.html``: every figure there embeds its
data points (base64 typed arrays), so we decode them and overlay the simulator's
values on the same x grid. Scalars that only exist as report tables are copied
into REAL_SCALARS below (weekly report, 2026-09-17..23).

Mapping simulator logs onto the real graph
------------------------------------------
* ID      = device (``device_id``). The real uid_cookie is a cross-site ID tied to
            one browser on one device (median 2–3 sites per ID), so a device is
            the right analogue. The simulator's ``browser_id`` is a per-(device,
            site) first-party cookie, i.e. always exactly one site per ID; use
            ``--id-mode browser`` to see that variant.
* IP      = the *public* IP a website would see. Home Wi-Fi leases private
            172.16.x.y addresses per device; a site sees one household NAT IP, so
            all home leases collapse to ``home:<home_aoi_id>``. Antenna IPs
            (10.0.<antenna>.1) are shared CGNAT-like pools and kept as they are.
* IP_class = mobile (antenna), fixed_small (home, ≤10 IDs in the window),
            fixed_large (home, >10 IDs; the simulator has no offices/public Wi-Fi,
            so this class is normally empty).
* Event   = one device-log row with a website. Chat-message events (no website)
            are not web traffic and are dropped.
* Hourly edge = (ID, IP, sim hour). The simulated day (06:00 → 06:00) is the
            "day" for per-ID-day metrics; local hour = sim hour of day.

What is NOT comparable from a ≤1-day run: anything multi-day (persistence,
active days, churn, IP tenure, home-IP stability over nights, revisit rate) and
window totals of the weekly report (weekly degrees, spans, components). Those
panels are skipped. Event *rates* are also not comparable 1:1 (a real event is a
page/ad hit, a sim event is one LLM-chosen action), so look at shapes and
structural ratios rather than absolute event counts.

Usage:
    ../../.venv/bin/python metrics/real_vs_sim.py \
        --run archive/100_agent_fullday_all_fixes_2026-10-10 "Oct 2026, all fixes" \
        --run part1_archive/run_logs/100agent_fullday "May 2026, baseline" \
        [--real real_data/graph_metrics_weekly.html] [--id-mode device|browser] \
        [--boot 200] [--out metrics/output/real_vs_sim]

Outputs (OUT dir):
    rvs_degree.png      IPs per ID-day/-hour, IDs per IP-day, events per hourly edge
    rvs_sessions.png    gaps, sessions, hour-of-day entropy, burstiness
    rvs_diurnal.png     active ID-hours by hour and IP class, IDs per IP-hour, hourly Jaccard
    rvs_households.png  household sizes, device mix of home IPs, ID entropy, night/office
    rvs_scalars.png     one strip per headline scalar: 5 real regions vs sim (95% bootstrap CI)
    rvs_scalars.csv     the same numbers, with in-range / below / above flags
    rvs_report.md       short write-up: what matched, what did not, what is not comparable
"""

from __future__ import annotations

import argparse
import base64
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
EXAMPLE = HERE.parent

REGIONS = ["Berlin", "Croatia", "Serbia", "Masovia", "England"]
SIM_COLORS = ["#257de0", "#f47230", "#00b894", "#6a4ce2"]  # validated categorical order
REAL_INK = "#8a8a8a"
REAL_BAND = "#e6e6e6"
TEXT = "#191919"
TEXT2 = "#666666"


# ---------------------------------------------------------------------------
# Real data: decode the Plotly figures embedded in the report
# ---------------------------------------------------------------------------

def _decode(v):
    if isinstance(v, dict) and "bdata" in v:
        return np.frombuffer(base64.b64decode(v["bdata"]), dtype=np.dtype(v["dtype"])).tolist()
    return v


def _region(name: str) -> str | None:
    for r in REGIONS:
        if r in (name or ""):
            return r
    return None


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", text)).strip()


def load_real_panels(html_path: Path) -> dict[str, dict]:
    """Return {panel title: {"axis": {...}, "regions": {region: (x, y)}, "ticktext": [...]}}."""
    s = html_path.read_text()
    dec = json.JSONDecoder()
    panels: dict[str, dict] = {}
    for m in re.finditer(r'Plotly\.newPlot\("(pfig\d+)",\s*', s):
        traces, j = dec.raw_decode(s, m.end())
        j = s.index(",", j) + 1
        while s[j].isspace():
            j += 1
        layout, _ = dec.raw_decode(s, j)
        for t in traces:
            for k in ("x", "y"):
                if k in t:
                    t[k] = _decode(t[k])
        for ann in layout.get("annotations", []):
            xref = ann.get("xref", "")
            if not xref.endswith(" domain"):
                continue
            ax = xref.split()[0]  # "x", "x2", ...
            ax_key = "xaxis" + ax[1:]
            title = _clean(ann.get("text", ""))
            p = {"axis": layout.get(ax_key, {}), "regions": {}, "fig": m.group(1),
                 "ticktext": layout.get(ax_key, {}).get("ticktext")}
            for t in traces:
                if t.get("xaxis", "x") != ax:
                    continue
                r = _region(t.get("name", ""))
                if r is None or r in p["regions"]:
                    continue
                p["regions"][r] = (t.get("x"), t.get("y"), t.get("type", "scatter"))
            panels[title] = p
    return panels


def real_panel(panels: dict, startswith: str) -> dict:
    hits = [k for k in panels if k.startswith(startswith)]
    if not hits:
        raise KeyError(f"no real panel starting with {startswith!r}; have {sorted(panels)}")
    return panels[hits[0]]


def real_bar_categories(panel: dict) -> dict[str, dict[str, float]]:
    """Bar panels store x as category index + per-region offset; map back to tick labels."""
    ticks = panel["ticktext"] or []
    out = {}
    for r, (x, y, _) in panel["regions"].items():
        out[r] = {ticks[int(round(xi))]: yi for xi, yi in zip(x, y) if 0 <= int(round(xi)) < len(ticks)}
    return out


# Scalars only available as report tables (weekly report).  {metric: {region: value}}
REAL_SCALARS: dict[str, dict[str, float]] = {
    "IPs per ID-hour (mean)": dict(zip(REGIONS, [1.005, 1.010, 1.020, 1.005, 1.019])),
    "Events per hourly edge (mean)": dict(zip(REGIONS, [2.74, 2.88, 3.24, 2.30, 2.78])),
    "Share of hourly edges on fixed_small IPs": dict(zip(REGIONS, [.354, .370, .285, .196, .743])),
    "Share of hourly edges on mobile IPs": dict(zip(REGIONS, [.225, .177, .096, .418, .131])),
    "Share of hourly edges on fixed_large IPs": dict(zip(REGIONS, [.422, .453, .619, .386, .126])),
    "Hourly snapshot Jaccard (mean)": dict(zip(REGIONS, [.08, .12, .10, .09, .08])),
    "IP switches A→B ≤1h per 1e6 edges": dict(zip(REGIONS, [15e3, 28e3, 37e3, 11e3, 30e3])),
    "Returns A→B→A ≤2h per 1e6 edges": dict(zip(REGIONS, [1e3, 3e3, 4e3, 1e3, 2e3])),
    "Sessions per active ID-day (median)": dict(zip(REGIONS, [1, 1, 1, 1, 1])),
    "Events per session (median)": dict(zip(REGIONS, [2, 2, 2, 1, 2])),
    "Burstiness B, phones (median)": dict(zip(REGIONS, [-.05, -.04, -.04, -.05, -.05])),
    "Mean IDs per active home-IP-hour (peak)": dict(zip(REGIONS, [1.10, 1.10, 1.08, 1.10, 1.06])),
    "Home IPs with exactly 1 phone (1P)": dict(zip(REGIONS, [.351, .212, .290, .304, .450])),
    "Households of 2 IDs (share of groups ≥2)": dict(zip(REGIONS, [.555, .508, .503, .511, .607])),
    "Site Gini (events per site)": dict(zip(REGIONS, [.988, .993, .995, .992, .992])),
    "Top-10 site share of events": dict(zip(REGIONS, [.33, .68, .49, .28, .33])),
    "Zipf slope (top sites)": dict(zip(REGIONS, [-1.42, -1.43, -1.63, -1.53, -1.13])),
    "ID–IP novelty (per hour)": dict(zip(REGIONS, [.41, .36, .38, .31, .29])),
    "ID–IP surprise (70/15/15 split)": dict(zip(REGIONS, [.712, .758, .653, .534, .381])),
    "ID–site novelty (per hour)": dict(zip(REGIONS, [.50, .33, .47, .57, .49])),
    "ID–site surprise (70/15/15 split)": dict(zip(REGIONS, [.526, .361, .470, .558, .540])),
}

# Scalars where the comparison is known to be distorted by the 1-day window or event semantics.
SCALAR_CAVEATS = {
    "ID–IP novelty (per hour)": "real averages 168 h, sim 24 h that are all 'day 1' (cold start biases sim UP)",
    "ID–site novelty (per hour)": "as above",
    "ID–IP surprise (70/15/15 split)": "real test ≈ last day of 7; sim test ≈ last 3.6 h of 1 day",
    "ID–site surprise (70/15/15 split)": "as above",
    "Events per hourly edge (mean)": "event = page/ad hit (real) vs one LLM action (sim)",
    "Top-10 site share of events": "real has 34k–128k sites, sim ~250",
    "Site Gini (events per site)": "Gini grows with the number of sites; sim has ~250; "
                                   "agent bootstrap drops sites, so its CI is biased low",
    "Zipf slope (top sites)": "agent bootstrap drops sites, so its CI is shifted",
}


# ---------------------------------------------------------------------------
# Simulator side
# ---------------------------------------------------------------------------

DEVICE_CLASS = {"smartphone": "P", "laptop": "D", "desktop": "D", "tablet": "T"}


def _first(run_dir: Path, *rels: str) -> Path | None:
    for r in rels:
        p = run_dir / r
        if p.exists() and p.stat().st_size > 0:
            return p
    return None


def _sim_secs(sim_time: str) -> int:
    m = re.match(r"day(\d+) (\d+):(\d+):(\d+)", sim_time)
    d, h, mi, s = map(int, m.groups())
    return d * 86400 + h * 3600 + mi * 60 + s


def load_sim_events(run_dir: Path, id_mode: str = "device") -> pd.DataFrame:
    dev = _first(run_dir, "internet_logs/device_usage_logs.jsonl", "internet/device_usage_logs.jsonl")
    con = _first(run_dir, "internet_logs/antenna_device_connections.jsonl",
                 "internet/antenna_device_connections.jsonl")
    if dev is None:
        raise FileNotFoundError(f"no device_usage_logs.jsonl under {run_dir}")
    home_of: dict[int, int] = {}
    if con is not None:
        with open(con) as f:
            for line in f:
                e = json.loads(line)
                if e.get("network_type") == "home_wifi" and "home_aoi_id" in e:
                    home_of.setdefault(e["agent_id"], e["home_aoi_id"])
    rows = []
    with open(dev) as f:
        for line in f:
            e = json.loads(line)
            site = e.get("website") or (e.get("metadata") or {}).get("website_visited")
            if not site:
                continue  # chat messages and other non-web events
            ip = e.get("ip_address") or ""
            if ip.startswith("172.") or ip.startswith("192.168."):
                ip_pub = f"home:{home_of.get(e['agent_id'], 'agent' + str(e['agent_id']))}"
                kind = "home"
            elif ip:
                ip_pub, kind = ip, "mobile"
            else:
                continue
            uid = e["device_id"] if id_mode == "device" else (e.get("browser_id") or e["device_id"] + "|" + site)
            rows.append((e["agent_id"], uid, e["device_type"], ip_pub, kind, site, _sim_secs(e["sim_time"])))
    df = pd.DataFrame(rows, columns=["agent", "id", "dtype", "ip", "kind", "site", "t"])
    df["dclass"] = df["dtype"].map(DEVICE_CLASS).fillna("O")
    df["h"] = df["t"] // 3600
    df["lh"] = df["h"] % 24
    return classify_ips(df)


def classify_ips(df: pd.DataFrame) -> pd.DataFrame:
    ids_per_ip = df.groupby("ip")["id"].nunique()
    big = set(ids_per_ip[ids_per_ip > 10].index)
    df = df.copy()
    df["ip_class"] = np.where(df["kind"] == "mobile", "mobile",
                              np.where(df["ip"].isin(big), "fixed_large", "fixed_small"))
    return df


def resample_agents(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Bootstrap over agents; duplicated agents get distinct IDs/home IPs so they don't merge."""
    agents = df["agent"].unique()
    pick = rng.choice(agents, size=len(agents), replace=True)
    parts = []
    by_agent = dict(tuple(df.groupby("agent")))
    for k, a in enumerate(pick):
        p = by_agent[a].copy()
        p["agent"] = k
        p["id"] = p["id"].astype(str) + f"#{k}"
        home = p["kind"] == "home"
        p.loc[home, "ip"] = p.loc[home, "ip"] + f"#{k}"
        parts.append(p)
    return classify_ips(pd.concat(parts, ignore_index=True).drop(columns="ip_class"))


# --- derived views ----------------------------------------------------------

def hourly_edges(df: pd.DataFrame) -> pd.DataFrame:
    return (df.groupby(["id", "ip", "h"])
              .agg(n=("t", "size"), t0=("t", "min"), ip_class=("ip_class", "first"),
                   dclass=("dclass", "first"))
              .reset_index().sort_values(["id", "t0"]))


def sessions(df: pd.DataFrame, gap: int = 1800) -> pd.DataFrame:
    d = df.sort_values(["id", "t"])
    new = (d["id"] != d["id"].shift()) | (d["t"].diff() > gap)
    d = d.assign(sess=new.cumsum())
    return d.groupby("sess").agg(id=("id", "first"), n=("t", "size"), dur=("t", lambda s: s.max() - s.min()))


def ccdf_at(values, xs) -> np.ndarray:
    v = np.asarray(values, dtype=float)
    if v.size == 0:
        return np.full(len(xs), np.nan)
    return np.array([(v >= x).mean() for x in xs])


def hist_on_grid(values, xs) -> np.ndarray:
    xs = np.asarray(xs, dtype=float)
    v = np.asarray(values, dtype=float)
    out = np.zeros(len(xs))
    if v.size == 0:
        return out * np.nan
    idx = np.abs(v[:, None] - xs[None, :]).argmin(axis=1)
    np.add.at(out, idx, 1)
    return out / v.size


def entropy_bits(counts) -> float:
    c = np.asarray(list(counts), dtype=float)
    c = c[c > 0]
    if c.size == 0:
        return float("nan")
    p = c / c.sum()
    return float(-(p * np.log2(p)).sum())


def burstiness(gaps) -> float:
    g = np.asarray(gaps, dtype=float)
    if g.size < 2:
        return float("nan")
    mu, sd = g.mean(), g.std()
    return float((sd - mu) / (sd + mu)) if (sd + mu) > 0 else float("nan")


def signature(dclasses: Counter) -> str:
    parts = [f"{dclasses[c]}{c}" for c in "DPTO" if dclasses.get(c)]
    return "+".join(parts)


class SimMetrics:
    """All simulator-side quantities, computed from one (possibly resampled) event table."""

    def __init__(self, df: pd.DataFrame):
        self.df = df
        self.E = hourly_edges(df)

    # ---- distributions (for overlay panels) ----
    def ips_per_id_day(self):
        return self.df.groupby("id")["ip"].nunique().values

    def ips_per_id_hour(self):
        return self.E.groupby(["id", "h"])["ip"].nunique().values

    def ids_per_ip_day(self, cls):
        d = self.df[self.df["ip_class"] == cls]
        return d.groupby("ip")["id"].nunique().values

    def events_per_edge(self):
        return self.E["n"].values

    def edge_gaps(self):
        g = self.E.groupby("id")["t0"].diff().dropna()
        return g[g > 0].values

    def session_table(self):
        return sessions(self.df)

    def sessions_per_id_day(self):
        return self.session_table().groupby("id").size().values

    def hour_entropy(self):
        act = self.E.drop_duplicates(["id", "h"])
        return act.groupby("id")["h"].apply(lambda s: entropy_bits(Counter(s % 24).values())).values

    def burstiness_phone(self):
        e = self.E[self.E["dclass"] == "P"]
        return np.array([burstiness(np.diff(g["t0"].values)) for _, g in e.groupby("id")])

    def diurnal_share(self, cls):
        a = self.E[self.E["ip_class"] == cls].drop_duplicates(["id", "h"])
        c = np.bincount(a["h"] % 24, minlength=24).astype(float)
        return c / c.sum() if c.sum() else c * np.nan

    def ids_per_ip_hour_by_lh(self, cls):
        e = self.E[self.E["ip_class"] == cls]
        per = e.groupby(["ip", "h"])["id"].nunique().reset_index()
        per["lh"] = per["h"] % 24
        return per.groupby("lh")["id"].mean().reindex(range(24)).values

    def hourly_jaccard(self):
        sets = {h: set(zip(g["id"], g["ip"])) for h, g in self.E.groupby("h")}
        out = {}
        for h in sorted(sets):
            a, b = sets[h], sets.get(h + 1, set())
            if a or b:
                out[h] = len(a & b) / len(a | b)
        return out

    def household_sizes(self):
        fs = self.df[self.df["ip_class"] == "fixed_small"][["id", "ip"]].drop_duplicates()
        g = nx.Graph()
        g.add_edges_from(("i:" + fs["id"].astype(str)).str.cat(("p:" + fs["ip"].astype(str)), sep="\t")
                         .str.split("\t"))
        sizes = [sum(1 for n in comp if n.startswith("i:")) for comp in nx.connected_components(g)]
        return np.array([s for s in sizes if s >= 2])

    def home_signatures(self):
        fs = self.df[self.df["ip_class"] == "fixed_small"][["ip", "id", "dclass"]].drop_duplicates(["ip", "id"])
        return Counter(signature(Counter(g["dclass"])) for _, g in fs.groupby("ip"))

    def ip_id_entropy(self, cls="fixed_small"):
        d = self.df[self.df["ip_class"] == cls]
        return d.groupby("ip")["id"].apply(lambda s: entropy_bits(Counter(s).values())).values

    def night_office_log2(self, cls="fixed_small"):
        d = self.df[self.df["ip_class"] == cls]
        night = d[(d["lh"] >= 22) | (d["lh"] < 6)].groupby("ip").size()
        office = d[(d["lh"] >= 9) & (d["lh"] < 17)].groupby("ip").size()
        both = pd.concat([night, office], axis=1, keys=["n", "o"]).dropna()
        both = both[(both["n"] > 0) & (both["o"] > 0)]
        return np.log2(both["n"] / both["o"]).values

    # ---- scalars ----
    def switches(self):
        """Consecutive hourly edges of an ID on different IPs; returns A→B→A."""
        sw = ret = 0
        trans = Counter()
        for _, g in self.E.groupby("id"):
            ips, ts, cl = g["ip"].values, g["t0"].values, g["ip_class"].values
            for i in range(1, len(ips)):
                if ips[i] != ips[i - 1]:
                    trans[(cl[i - 1], cl[i])] += 1
                    if ts[i] - ts[i - 1] <= 3600:
                        sw += 1
                        if i >= 2 and ips[i] == ips[i - 2] and ts[i] - ts[i - 2] <= 7200:
                            ret += 1
        return sw, ret, trans

    def novelty_surprise(self, other: str):
        """Poursafaei et al. indices with step = 1 hour; other = 'ip' or 'site'."""
        if other == "ip":
            te = self.E[["id", "ip", "h", "t0"]].rename(columns={"ip": "v"})
        else:
            te = self.df.groupby(["id", "site", "h"])["t"].min().reset_index().rename(
                columns={"site": "v", "t": "t0"})
        seen, nov = set(), []
        for h, g in te.groupby("h"):
            cur = set(zip(g["id"], g["v"]))
            nov.append(len(cur - seen) / len(cur))
            seen |= cur
        te = te.sort_values("t0")
        n = len(te)
        train = set(zip(te["id"].iloc[: int(.7 * n)], te["v"].iloc[: int(.7 * n)]))
        test = set(zip(te["id"].iloc[int(.85 * n):], te["v"].iloc[int(.85 * n):]))
        reocc = len(train & test) / len(train) if train else float("nan")
        surprise = len(test - train) / len(test) if test else float("nan")
        return float(np.mean(nov)), reocc, surprise

    def site_concentration(self):
        c = np.sort(self.df.groupby("site").size().values)[::-1].astype(float)
        top10 = c[:10].sum() / c.sum()
        x = np.sort(c)
        n = len(x)
        gini = (2 * np.arange(1, n + 1) - n - 1).dot(x) / (n * x.sum())
        k = min(len(c), 1000)
        slope = np.polyfit(np.log10(np.arange(1, k + 1)), np.log10(c[:k]), 1)[0] if k > 2 else float("nan")
        return gini, top10, slope

    def scalars(self) -> dict[str, float]:
        E = self.E
        cls_share = E["ip_class"].value_counts(normalize=True)
        sw, ret, _ = self.switches()
        st = self.session_table()
        bp = self.burstiness_phone()
        sig = self.home_signatures()
        hh = self.household_sizes()
        nov_ip, _, sur_ip = self.novelty_surprise("ip")
        nov_site, _, sur_site = self.novelty_surprise("site")
        gini, top10, slope = self.site_concentration()
        jac = list(self.hourly_jaccard().values())
        peak = self.ids_per_ip_hour_by_lh("fixed_small")
        return {
            "IPs per ID-hour (mean)": float(np.mean(self.ips_per_id_hour())),
            "Events per hourly edge (mean)": float(E["n"].mean()),
            "Share of hourly edges on fixed_small IPs": float(cls_share.get("fixed_small", 0)),
            "Share of hourly edges on mobile IPs": float(cls_share.get("mobile", 0)),
            "Share of hourly edges on fixed_large IPs": float(cls_share.get("fixed_large", 0)),
            "Hourly snapshot Jaccard (mean)": float(np.mean(jac)) if jac else float("nan"),
            "IP switches A→B ≤1h per 1e6 edges": sw / len(E) * 1e6,
            "Returns A→B→A ≤2h per 1e6 edges": ret / len(E) * 1e6,
            "Sessions per active ID-day (median)": float(np.median(st.groupby("id").size())),
            "Events per session (median)": float(st["n"].median()),
            "Burstiness B, phones (median)": float(np.nanmedian(bp)) if np.isfinite(bp).any() else float("nan"),
            "Mean IDs per active home-IP-hour (peak)": float(np.nanmax(peak)) if np.isfinite(peak).any() else float("nan"),
            "Home IPs with exactly 1 phone (1P)": sig.get("1P", 0) / max(sum(sig.values()), 1),
            "Households of 2 IDs (share of groups ≥2)": float((hh == 2).mean()) if hh.size else float("nan"),
            "Site Gini (events per site)": float(gini),
            "Top-10 site share of events": float(top10),
            "Zipf slope (top sites)": float(slope),
            "ID–IP novelty (per hour)": nov_ip,
            "ID–IP surprise (70/15/15 split)": sur_ip,
            "ID–site novelty (per hour)": nov_site,
            "ID–site surprise (70/15/15 split)": sur_site,
        }


class SimRun:
    def __init__(self, run_dir: Path, label: str, color: str, id_mode: str, n_boot: int, seed: int = 0):
        self.dir, self.label, self.color = run_dir, label, color
        self.df = load_sim_events(run_dir, id_mode)
        self.m = SimMetrics(self.df)
        self.point = self.m.scalars()
        rng = np.random.default_rng(seed)
        boots = defaultdict(list)
        for _ in range(n_boot):
            s = SimMetrics(resample_agents(self.df, rng)).scalars()
            for k, v in s.items():
                boots[k].append(v)
        self.ci = {k: (np.nanpercentile(v, 2.5), np.nanpercentile(v, 97.5)) if np.isfinite(v).any()
                   else (np.nan, np.nan) for k, v in boots.items()}
        self.n_agents = self.df["agent"].nunique()
        self.n_ids = self.df["id"].nunique()
        self.n_ips = self.df["ip"].nunique()
        self.span_h = (self.df["t"].max() - self.df["t"].min()) / 3600


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def _style(ax, title, xlabel=None, ylabel=None):
    ax.set_title(title, fontsize=10, color=TEXT, loc="left")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bbbbbb")
    ax.tick_params(colors=TEXT2, labelsize=8)
    ax.grid(True, color="#eeeeee", linewidth=0.6)
    ax.set_axisbelow(True)
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=8, color=TEXT2)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=8, color=TEXT2)


def _draw_real(ax, panel, transform=None, log_y=False):
    """Thin grey line per region + min–max envelope; returns the common x grid."""
    xs_all = []
    for r, (x, y, _) in panel["regions"].items():
        x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
        if transform:
            x, y = transform(x, y)
        if log_y:
            y = np.where(y > 0, y, np.nan)
        ax.plot(x, y, color=REAL_INK, linewidth=0.8, alpha=0.8, zorder=2)
        xs_all.append((x, y))
    grid = xs_all[0][0] if xs_all else np.array([])
    if xs_all and all(len(x) == len(grid) and np.allclose(x, grid) for x, _ in xs_all):
        Y = np.vstack([y for _, y in xs_all])
        ax.fill_between(grid, np.nanmin(Y, 0), np.nanmax(Y, 0), color=REAL_BAND, zorder=1, linewidth=0)
    return grid


def _draw_sim(ax, x, y, run, log_y=False):
    y = np.asarray(y, dtype=float)
    if log_y:
        y = np.where(y > 0, y, np.nan)
    ax.plot(x, y, color=run.color, linewidth=2, marker="o", markersize=4,
            markeredgecolor="white", markeredgewidth=0.8, zorder=4)


def _legend(fig, runs, note=None):
    handles = [plt.Line2D([], [], color=REAL_INK, linewidth=1, label="real regions (5), weekly window"),
               plt.Rectangle((0, 0), 1, 1, color=REAL_BAND, label="real min–max")]
    handles += [plt.Line2D([], [], color=r.color, linewidth=2, marker="o", markersize=4,
                           label=f"sim · {r.label} (n={r.n_ids} IDs, {r.span_h:.0f} h)") for r in runs]
    fig.legend(handles=handles, loc="upper center", ncol=len(handles), frameon=False, fontsize=8.5,
               bbox_to_anchor=(0.5, 1.0))
    if note:
        fig.text(0.01, 0.005, note, fontsize=7.5, color=TEXT2, ha="left", va="bottom")


def _ccdf_panel(ax, panels, title_prefix, sim_fn, runs, title, xlabel):
    p = real_panel(panels, title_prefix)
    grid = _draw_real(ax, p, log_y=True)
    for r in runs:
        _draw_sim(ax, grid, ccdf_at(sim_fn(r.m), grid), r, log_y=True)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    _style(ax, title, xlabel, "share with value ≥ x")


def _hist_panel(ax, panels, title_prefix, sim_fn, runs, title, xlabel):
    p = real_panel(panels, title_prefix)
    grid = _draw_real(ax, p)
    for r in runs:
        v = np.asarray(sim_fn(r.m), dtype=float)
        _draw_sim(ax, grid, hist_on_grid(v[np.isfinite(v)], grid), r)
    _style(ax, title, xlabel, "share")


def _save(fig, out, name):
    fig.savefig(out / name, dpi=140, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("  wrote", out / name)


def plot_degree(panels, runs, out):
    fig, axs = plt.subplots(1, 5, figsize=(22, 4.6))
    _ccdf_panel(axs[0], panels, "M2.1 IPs per ID-day", lambda m: m.ips_per_id_day(), runs,
                "IPs per ID-day", "distinct IPs")
    _ccdf_panel(axs[1], panels, "M2.7 IPs per ID-hour", lambda m: m.ips_per_id_hour(), runs,
                "IPs per ID-hour", "distinct IPs")
    _ccdf_panel(axs[2], panels, "M2.2 IDs per IP-day, fixed ≤10", lambda m: m.ids_per_ip_day("fixed_small"),
                runs, "IDs per home IP-day (fixed ≤10)", "distinct IDs")
    _ccdf_panel(axs[3], panels, "M2.2 IDs per IP-day, mobile", lambda m: m.ids_per_ip_day("mobile"),
                runs, "IDs per mobile IP-day", "distinct IDs")
    _ccdf_panel(axs[4], panels, "Events per hourly edge", lambda m: m.events_per_edge(), runs,
                "Events per hourly edge", "events")
    _legend(fig, runs, "CCDFs on the real report's log2 grid. Sim 'day' = the simulated 24 h. "
                       "Event counts differ in meaning (page/ad hit vs LLM action).")
    fig.tight_layout(rect=(0, 0.03, 1, 0.92))
    _save(fig, out, "rvs_degree.png")


def plot_sessions(panels, runs, out):
    fig, axs = plt.subplots(2, 3, figsize=(17, 9))
    _ccdf_panel(axs[0, 0], panels, "M4.1 Gap between consecutive edges", lambda m: m.edge_gaps(), runs,
                "Gap between consecutive edges", "seconds")
    _ccdf_panel(axs[0, 1], panels, "M4.5 Events per session", lambda m: m.session_table()["n"].values, runs,
                "Events per session (30-min gap)", "events")
    _ccdf_panel(axs[0, 2], panels, "M4.5 Session duration",
                lambda m: m.session_table()["dur"].values, runs, "Session duration", "seconds")
    _ccdf_panel(axs[1, 0], panels, "M4.5 Sessions per active ID-day", lambda m: m.sessions_per_id_day(), runs,
                "Sessions per active ID-day", "sessions")
    _hist_panel(axs[1, 1], panels, "M4.6 Hour-of-day entropy", lambda m: m.hour_entropy(), runs,
                "Hour-of-day entropy per ID  (real: 7 days, sim: 1 day)", "bits")
    _hist_panel(axs[1, 2], panels, "M4.2 Burstiness B (phones)", lambda m: m.burstiness_phone(), runs,
                "Burstiness B of inter-edge gaps (phones)", "B = (σ−μ)/(σ+μ)")
    _legend(fig, runs, "Sim timestamps are on the 5-min step grid, so durations < 300 s collapse to 0 and "
                       "gaps cannot exceed ~24 h.")
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    _save(fig, out, "rvs_sessions.png")


def plot_diurnal(panels, runs, out):
    fig, axs = plt.subplots(2, 3, figsize=(17, 9))
    hours = np.arange(24)
    for ax, cls, label in [(axs[0, 0], "fixed_small", "home (fixed ≤10)"), (axs[0, 1], "mobile", "mobile"),
                           (axs[0, 2], "fixed_large", "fixed >10 (offices, public Wi-Fi)")]:
        p = real_panel(panels, f"M4.3 Active ID-hours on {cls} IPs · weekday")
        _draw_real(ax, p)
        for r in runs:
            _draw_sim(ax, hours, r.m.diurnal_share(cls), r)
        _style(ax, f"Active ID-hours by hour, {label}, weekday", "local hour", "share of the day's ID-hours")
        if cls == "fixed_large":
            ax.text(0.5, 0.5, "simulator has no IPs of this class", transform=ax.transAxes,
                    ha="center", color=TEXT2, fontsize=9)
    for ax, cls, label in [(axs[1, 0], "fixed_small", "home"), (axs[1, 1], "mobile", "mobile")]:
        p = real_panel(panels, f"M6.1 Mean IDs per active IP-hour, {cls}")
        _draw_real(ax, p)
        for r in runs:
            _draw_sim(ax, hours, r.m.ids_per_ip_hour_by_lh(cls), r)
        if cls == "mobile":
            ax.set_yscale("log")
        _style(ax, f"Mean IDs per active IP-hour, {label} (weekdays)", "local hour", "IDs")
    # hourly Jaccard: real series folded to hour of day (UTC), sim by hour of day
    ax = axs[1, 2]
    p = real_panel(panels, "M5.2 Jaccard of hourly edge sets")
    folded = []
    for r_name, (x, y, _) in p["regions"].items():
        hrs = pd.to_datetime(pd.Series(x)).dt.hour.values
        prof = pd.Series(y).groupby(hrs).mean().reindex(hours).values
        ax.plot(hours, prof, color=REAL_INK, linewidth=0.8, zorder=2)
        folded.append(prof)
    Y = np.vstack(folded)
    ax.fill_between(hours, Y.min(0), Y.max(0), color=REAL_BAND, zorder=1, linewidth=0)
    for r in runs:
        j = r.m.hourly_jaccard()
        prof = pd.Series(j).groupby(np.array(list(j.keys())) % 24).mean().reindex(hours).values
        _draw_sim(ax, hours, prof, r)
    _style(ax, "Jaccard of edge sets, hour h vs h+1", "hour of day (real: UTC, 7-day mean)", "Jaccard")
    _legend(fig, runs, "Real day profiles are normalised to sum 1 per region; sim likewise. "
                       "Sim run is a single (week)day starting 06:00.")
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    _save(fig, out, "rvs_diurnal.png")


def plot_households(panels, runs, out):
    fig, axs = plt.subplots(2, 2, figsize=(15, 9.5))
    # household size
    ax = axs[0, 0]
    p = real_panel(panels, "M3.7 Candidate household size")
    grid = _draw_real(ax, p, log_y=True)
    for r in runs:
        hh = r.m.household_sizes()
        y = np.array([(np.minimum(hh, 21) == g).mean() if hh.size else np.nan for g in grid])
        _draw_sim(ax, grid, y, r, log_y=True)
        if hh.size == 0:
            ax.text(0.5, 0.85 - 0.08 * runs.index(r), f"{r.label}: no home IP shared by ≥2 IDs",
                    transform=ax.transAxes, ha="center", fontsize=8, color=r.color)
    ax.set_yscale("log")
    _style(ax, "Candidate household size (IDs linked via home IPs)", "IDs per group (21 = 21+)",
            "share of groups")
    # device mix of home IPs
    ax = axs[0, 1]
    p = real_panel(panels, "M6.2 Device mix of fixed IPs")
    cats = real_bar_categories(p)
    labels = p["ticktext"]
    xs = np.arange(len(labels))
    R = np.array([[cats[r].get(c, 0) for c in labels] for r in cats])
    ax.vlines(xs, R.min(0), R.max(0), color=REAL_BAND, linewidth=9, zorder=1)
    for row in R:
        ax.scatter(xs, row, s=10, color=REAL_INK, zorder=2)
    w = 0.8 / max(len(runs), 1)
    for k, r in enumerate(runs):
        sig = r.m.home_signatures()
        tot = sum(sig.values()) or 1
        ax.bar(xs - 0.4 + w * (k + 0.5), [sig.get(c, 0) / tot for c in labels], width=w * 0.85,
               color=r.color, zorder=3, alpha=0.9)
        other = 1 - sum(sig.get(c, 0) for c in labels) / tot
        ax.text(0.99, 0.95 - 0.07 * k, f"{r.label}: {other:.0%} of home IPs in other signatures",
                transform=ax.transAxes, ha="right", fontsize=8, color=TEXT2)
    ax.set_xticks(xs, labels, fontsize=8)
    _style(ax, "Device mix of home IPs (D desktop/laptop, P phone, T tablet)", None, "share of home IPs")
    _hist_panel(axs[1, 0], panels, "M6.3 ID entropy per IP", lambda m: m.ip_id_entropy(), runs,
                "ID entropy per home IP (event share over IDs)", "bits")
    _hist_panel(axs[1, 1], panels, "M6.4 log2(night / office events), fixed ≤10",
                lambda m: m.night_office_log2(), runs, "log2(night 22–06 / office 09–17 events), home IPs",
                "log2 ratio (IPs with both > 0)")
    _legend(fig, runs, "Home IP = the household's public NAT address (all 172.16.x leases of one home_aoi_id).")
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    _save(fig, out, "rvs_households.png")


def plot_scalars(runs, out):
    keys = list(REAL_SCALARS)
    ncol = 3
    nrow = math.ceil(len(keys) / ncol)
    fig, axs = plt.subplots(nrow, ncol, figsize=(17, 1.05 * nrow + 1.2))
    for ax, k in zip(axs.flat, keys):
        real = REAL_SCALARS[k]
        vals = [real[r] for r in REGIONS]
        ax.axvspan(min(vals), max(vals), color=REAL_BAND, zorder=1)
        ax.scatter(vals, [0] * 5, color=REAL_INK, s=18, zorder=2)
        for i, r in enumerate(runs):
            v, (lo, hi) = r.point[k], r.ci[k]
            y = -0.35 * (i + 1)
            if np.isfinite(lo):
                ax.hlines(y, lo, hi, color=r.color, linewidth=2, zorder=3)
            ax.scatter([v], [y], color=r.color, s=36, zorder=4, edgecolor="white", linewidth=0.8)
        allv = vals + [r.point[k] for r in runs] + [x for r in runs for x in r.ci[k] if np.isfinite(x)]
        allv = [x for x in allv if np.isfinite(x)]
        lo, hi = min(allv), max(allv)
        pad = (hi - lo) * 0.08 or abs(hi) * 0.1 or 0.1
        ax.set_xlim(lo - pad, hi + pad)
        ax.set_ylim(-0.35 * (len(runs) + 0.8), 0.4)
        ax.set_yticks([])
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.tick_params(colors=TEXT2, labelsize=7.5)
        title = k + ("  *" if k in SCALAR_CAVEATS else "")
        ax.set_title(title, fontsize=9, color=TEXT, loc="left")
    for ax in list(axs.flat)[len(keys):]:
        ax.axis("off")
    _legend(fig, runs, "Grey dots: the 5 real regions (weekly report); band: their range. "
                       "Coloured: sim point estimate with 95% bootstrap CI over agents. "
                       "* = comparison distorted by window length or event semantics (see rvs_report.md).")
    fig.tight_layout(rect=(0, 0.03, 1, 0.96))
    _save(fig, out, "rvs_scalars.png")


# ---------------------------------------------------------------------------
# Tables / report
# ---------------------------------------------------------------------------

def scalar_rows(runs):
    rows = []
    for k, real in REAL_SCALARS.items():
        vals = [real[r] for r in REGIONS]
        lo, hi = min(vals), max(vals)
        row = {"metric": k, **{f"real_{r}": real[r] for r in REGIONS}, "real_min": lo, "real_max": hi}
        for r in runs:
            v, (cl, ch) = r.point[k], r.ci[k]
            tag = r.label
            row[f"sim[{tag}]"] = v
            row[f"sim[{tag}]_ci95"] = f"{cl:.4g}–{ch:.4g}" if np.isfinite(cl) else ""
            if not np.isfinite(v):
                verdict = "n/a"
            elif lo <= v <= hi:
                verdict = "in range"
            elif np.isfinite(cl) and cl <= hi and ch >= lo:
                verdict = "CI overlaps"
            else:
                verdict = "below" if v < lo else "above"
            row[f"sim[{tag}]_verdict"] = verdict
        row["caveat"] = SCALAR_CAVEATS.get(k, "")
        rows.append(row)
    return pd.DataFrame(rows)


def _fmt(v):
    if isinstance(v, str):
        return v
    if not np.isfinite(v):
        return "–"
    a = abs(v)
    return f"{v:,.0f}" if a >= 1000 else (f"{v:.3f}" if a < 10 else f"{v:.1f}")


def write_report(runs, table: pd.DataFrame, out: Path, real_path: Path, id_mode: str):
    L = ["# Real vs simulated ID–IP–site graph (proof of concept)", ""]
    L.append(f"Real reference: `{real_path.name}` (5 regions). ID mode: `{id_mode}`. "
             "Generated by `metrics/real_vs_sim.py`.")
    L.append("")
    L.append("| run | agents | IDs | public IPs | web events | span |")
    L.append("|---|---|---|---|---|---|")
    for r in runs:
        L.append(f"| {r.label} (`{r.dir}`) | {r.n_agents} | {r.n_ids} | {r.n_ips} | {len(r.df)} | {r.span_h:.1f} h |")
    L += ["", "## Scalars", ""]
    head = "| metric | real range | " + " | ".join(f"{r.label}" for r in runs) + " |"
    L += [head, "|---|---|" + "---|" * len(runs)]
    for _, row in table.iterrows():
        cells = []
        for r in runs:
            cells.append(f"{_fmt(row[f'sim[{r.label}]'])} [{row[f'sim[{r.label}]_ci95']}] "
                         f"**{row[f'sim[{r.label}]_verdict']}**")
        star = " *" if row["caveat"] else ""
        L.append(f"| {row['metric']}{star} | {_fmt(row['real_min'])} – {_fmt(row['real_max'])} | "
                 + " | ".join(cells) + " |")
    L += ["", "\\* caveats:", ""]
    for k, v in SCALAR_CAVEATS.items():
        L.append(f"- **{k}**: {v}")
    L += ["", "## IP-class transitions (share of IP switches)", ""]
    for r in runs:
        _, _, trans = r.m.switches()
        tot = sum(trans.values()) or 1
        top = ", ".join(f"{a}→{b} {n / tot:.0%}" for (a, b), n in trans.most_common(6))
        L.append(f"- {r.label}: {top} (n={tot})")
    L += ["", "## Not comparable from ≤1-day runs", "",
          "Edge persistence P(d+k|d), active days, daily churn, home-IP runs and returns, next-day ID-set "
          "Jaccard, home-IP stability over nights, site revisit rate, weekly-window degrees/spans/components, "
          "k-cores and Leiden communities at real scale, UA/device consistency (sim devices never change UA).",
          "", "Figures: `rvs_degree.png`, `rvs_sessions.png`, `rvs_diurnal.png`, `rvs_households.png`, "
          "`rvs_scalars.png`."]
    (out / "rvs_report.md").write_text("\n".join(L) + "\n")
    print("  wrote", out / "rvs_report.md")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", nargs=2, action="append", metavar=("DIR", "LABEL"), required=True)
    ap.add_argument("--real", default=str(EXAMPLE / "real_data/graph_metrics_weekly.html"))
    ap.add_argument("--id-mode", choices=["device", "browser"], default="device")
    ap.add_argument("--boot", type=int, default=200, help="bootstrap reps over agents (0 = off)")
    ap.add_argument("--out", default=str(HERE / "output/real_vs_sim"))
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    real_path = Path(a.real)
    print("decoding real panels from", real_path)
    panels = load_real_panels(real_path)
    runs = []
    for i, (d, label) in enumerate(a.run):
        print(f"loading sim run {label!r} from {d} (bootstrap {a.boot})")
        runs.append(SimRun(Path(d), label, SIM_COLORS[i % len(SIM_COLORS)], a.id_mode, a.boot, seed=i))
    plot_degree(panels, runs, out)
    plot_sessions(panels, runs, out)
    plot_diurnal(panels, runs, out)
    plot_households(panels, runs, out)
    plot_scalars(runs, out)
    table = scalar_rows(runs)
    table.to_csv(out / "rvs_scalars.csv", index=False)
    print("  wrote", out / "rvs_scalars.csv")
    write_report(runs, table, out, real_path, a.id_mode)


if __name__ == "__main__":
    main()
