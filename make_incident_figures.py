#!/usr/bin/env python3
"""Figures 1-4 of the paper, from results_incident.  Usage: make_incident_figures.py [outdir] [data-dir]"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import incident_experiment as ie
H = Path(__file__).resolve().parent; D = H / "results_incident"; OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else H / "figures"; OUT.mkdir(parents=True, exist_ok=True)
DATA = Path(sys.argv[2]) if len(sys.argv) > 2 else H / "data" / "trainticket"
BLUE, ORANGE, AQUA, INK, MUTE, GRID = "#257de0", "#f47230", "#00b894", "#191919", "#666666", "#e4e4e4"
plt.rcParams.update({"pdf.fonttype": 42, "font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": MUTE, "axes.labelcolor": INK,
    "xtick.color": MUTE, "ytick.color": MUTE, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .6, "axes.grid": True,
    "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": .6, "legend.frameon": False, "lines.linewidth": 1.6})
save = lambda f, n: (f.savefig(OUT / f"Figure_{n}.pdf", bbox_inches="tight"), plt.close(f))
m = pd.read_csv(D / "monitoring.csv", dtype={"trace": str}); m = m[m.budget == .01]
z = pd.read_csv(D / "trace_stats.csv", dtype={"trace": str})

# 1 run lengths against independent scatter
k = np.arange(1, 7); tot = z.nruns.sum(); obs = np.array([z[f"run{i}"].sum() for i in k]) / tot
exp = np.array([(z.nruns * z.p ** (i - 1) * (1 - z.p)).sum() for i in k]) / tot
f, a = plt.subplots(figsize=(4.6, 2.5)); a.grid(axis="x", visible=False)
a.bar(k, obs, .5, color=BLUE, label="Recorded traces"); a.plot(k, exp, "o", ms=6, mfc="white", mec=INK, mew=1.2, label="Independent scatter (geometric)")
a.set_yscale("log"); a.set_xlabel("Consecutive anomalous requests in a run"); a.set_ylabel("Share of runs (log scale)"); a.legend(); save(f, 1)

# 2 example stream: trace with the median fuzzy recall in the primary scenario
q = m[(m.scenario == ie.PRIMARY) & (m.method == "FUZZY")]; pt = q.groupby("trace").matched_recall.mean(); tid = (pt - pt.median()).abs().idxmin()
df = pd.read_csv(DATA / f"{tid}.csv"); x, y = df.Latency.to_numpy(float), df.anomaly.to_numpy(int); n = int(.6 * len(x)); ref = x[:n][y[:n] == 0]; t = np.percentile(ref, 99)
S = []
for part, ids in enumerate((np.arange(n), np.arange(n, len(x)))):
    o, inc = ie.build(ids, y, ie.SCEN[ie.PRIMARY], np.random.default_rng([int(tid), 1, 0, part])); we = np.arange(ie.W - 1, len(o))
    S.append((o, inc, we, inc[we] > 0, ie.roll(inc).max(1) == 0, ie.scorer(x[o], t, ref)))
p = float(q[(q.trace == tid) & (q.rep == 0)].param.iloc[0]); s1 = S[0][5]("FUZZY", p); th = ie.threshold(s1, S[0][3], S[0][4], .01); o, inc, we, _, _, g = S[1]
f, (a, b) = plt.subplots(2, 1, figsize=(6.6, 3.9), sharex=True, gridspec_kw={"hspace": .16})
for e in range(1, inc.max() + 1):
    i = np.flatnonzero(inc == e)
    for c in (a, b): c.axvspan(i[0], i[-1], color="#ececec", lw=0, label="Incident" if e == 1 and c is b else None)
a.plot(x[o], ".", ms=2.4, color=BLUE, alpha=.6, rasterized=False)
for v, l in ((t, f"t = {t:.0f} ms"), (t - p * t, f"t − δ = {t - p * t:.0f} ms")): a.axhline(v, color=MUTE, lw=1.1, ls=(0, (6, 4))); a.text(len(o) * 1.005, v, l, va="center", color=INK, fontsize=7)
a.set_ylabel("Latency (ms)"); b.plot(we, g("FUZZY", p), color=ORANGE, label="Fuzzy risk"); b.plot(we, g("VR", None), color=BLUE, lw=1.1, label="Violation rate")
b.axhline(th, color=MUTE, lw=1.1, ls=(0, (6, 4))); b.text(len(o) * 1.005, th, f"alarm at {th:.2f}", va="center", color=INK, fontsize=7)
b.set_ylabel("Window score"); b.set_xlabel("Request index in the constructed test stream"); b.set_xlim(0, len(o)); b.set_ylim(0, None); b.legend(ncol=3, loc="upper center", bbox_to_anchor=(.5, -.28)); save(f, 2)

# 3 band width
w = pd.read_csv(D / "band_width.csv"); f, ax = plt.subplots(1, 4, figsize=(6.9, 2.3), sharey=True)
for a, (sc, l) in zip(ax, (("q20", "20% faulty"), ("q50", "50% faulty"), ("q100", "100% faulty"), ("ramp", "Ramp"))):
    v = w[w.scenario == sc].groupby("width")[["fuzzy", "hinge"]].mean(); r = m[m.scenario == sc].groupby("method").recall.mean()
    a.plot(v.index, v.fuzzy, color=ORANGE, label="Fuzzy"); a.plot(v.index, v.hinge, color=BLUE, lw=1.2, label="Hinge")
    a.axhline(r.MEAN, color=MUTE, lw=1.1, ls=(0, (6, 4)), label="Window mean"); a.axhline(r.VR, color=MUTE, lw=1.1, ls=(0, (1, 2)), label="Violation rate")
    a.set_title(l, fontsize=8, color=INK); a.set_ylim(0, 1); a.set_xticks([.1, .3, .5])
ax[0].set_ylabel("Test recall"); f.supxlabel("Band width δ / t", fontsize=8, y=-.12); h, l = ax[0].get_legend_handles_labels(); f.legend(h, l, ncol=4, loc="upper center", bbox_to_anchor=(.5, 1.1)); save(f, 3)

# 4 paired differences
d = pd.read_csv(D / "paired_differences.csv"); d = d[(d.budget == .01) & (d.metric == "matched_recall")]
ms = [("EWMA", "EWMA"), ("HINGE", "Hinge/slack"), ("MEAN", "Window mean"), ("KS", "KS drift"), ("CUSUM", "CUSUM"), ("PAGE_HINKLEY", "Page–Hinkley"), ("P95", "P95"), ("P99", "P99"), ("VR", "Violation rate"), ("FUZZY_FIXED", "Fuzzy, δ = 0.1t")]
f, ax = plt.subplots(1, 4, figsize=(6.9, 2.9), sharey=True, sharex=True)
for a, (sc, l) in zip(ax, (("q20", "20% faulty"), ("q50", "50% faulty"), ("q100", "100% faulty"), ("ramp", "Ramp"))):
    v = d[d.scenario == sc].set_index("versus"); a.axvline(0, color=MUTE, lw=1); a.grid(axis="y", visible=False)
    for i, (k_, _) in enumerate(ms): r = v.loc[k_]; a.plot([r.lo, r.hi], [i, i], color=ORANGE, lw=2); a.plot(r["diff"], i, "o", color=ORANGE, ms=4.5)
    a.set_title(l, fontsize=8, color=INK)
ax[0].set_yticks(range(len(ms)), [b for _, b in ms]); ax[0].invert_yaxis(); f.supxlabel("Fuzzy recall minus method's recall, both at 1% test FAR (right of zero favours fuzzy)", fontsize=8, y=-.02); save(f, 4)
print("example trace", tid, "width", p, "threshold", round(th, 3), "median recall", round(pt.median(), 3))
