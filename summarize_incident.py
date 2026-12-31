#!/usr/bin/env python3
"""Tables and paired bootstrap intervals for results_incident (unit = trace)."""
from pathlib import Path
import numpy as np, pandas as pd
D = Path(__file__).resolve().parent / "results_incident"
pd.set_option("display.width", 220, "display.max_rows", 500, "display.max_columns", 30)
m = pd.read_csv(D / "monitoring.csv"); C = ["recall", "far", "matched_recall", "auc", "detected", "delay", "delay_censored", "neg", "pos", "incidents"]
t = m.groupby(["budget", "scenario", "trace", "method"])[C].mean().reset_index()     # average replicates first
s = t.groupby(["budget", "scenario", "method"])[C].mean().reset_index(); s["traces"] = t.groupby(["budget", "scenario", "method"]).trace.nunique().values
s.to_csv(D / "summary.csv", index=False)
rng = np.random.default_rng(0); out = []
for (b, sc), g in t.groupby(["budget", "scenario"]):
    for c in ["recall", "matched_recall", "auc", "far", "detected", "delay_censored"]:
        p = g.pivot(index="trace", columns="method", values=c)
        for r in p.columns.drop("FUZZY"):
            v = (p.FUZZY - p[r]).dropna().to_numpy()
            if not v.size: continue
            q = np.percentile(v[rng.integers(0, v.size, (2000, v.size))].mean(1), [2.5, 97.5])
            out.append(dict(budget=b, scenario=sc, metric=c, versus=r, diff=v.mean(), lo=q[0], hi=q[1], better=(v > 0).mean(), worse=(v < 0).mean()))
pr = pd.DataFrame(out); pr.to_csv(D / "paired_differences.csv", index=False)
for sc in ["q50", "q20", "q100", "ramp", "natural"]:
    print("\n==", sc); print(s[(s.budget == .01) & (s.scenario == sc)].drop(columns=["budget", "scenario"]).sort_values("matched_recall", ascending=False).round(3).to_string(index=False))
    x = pr[(pr.budget == .01) & (pr.scenario == sc) & pr.metric.isin(["matched_recall", "delay_censored"] if sc != "natural" else ["matched_recall"]) & pr.versus.isin(["HINGE", "MEAN", "EWMA", "CUSUM", "KS", "VR", "FUZZY_FIXED"])]
    print(x.drop(columns=["budget", "scenario"]).round(3).to_string(index=False))
print("\nchosen fuzzy width (share)", m[(m.budget == .01) & (m.method == "FUZZY")].groupby("scenario").param.value_counts(normalize=True).unstack().round(2).to_string())
print("\nother picks", m[(m.budget == .01) & (m.scenario == "q50")].groupby("method").param.agg(["median", "min", "max"]).to_string())
w = pd.read_csv(D / "band_width.csv").groupby(["scenario", "width"])[["fuzzy", "hinge", "fuzzy_far", "hinge_far"]].mean(); print(w.round(3).to_string())
r = pd.read_csv(D / "recommendation.csv"); r["osc_n"] = r.switches
rs = r.groupby(["trace", "rule"])[["first_top1", "first_top3", "all_top1", "all_top3", "delta"]].mean().groupby("rule").mean()
rs["osc"] = r.groupby("rule").switches.sum() / r.groupby("rule").pairs.sum(); rs["incidents"] = r.groupby("rule").size(); rs.to_csv(D / "recommendation_summary.csv"); print(rs.round(3).to_string())
print(r.groupby(["fault", "rule"])[["first_top1", "first_top3"]].mean().unstack().round(3).to_string())
p = r.groupby(["trace", "rule"]).first_top1.mean().unstack()
for k in ["MAXMEAN", "MAXCORR", "MAXSHARE"]:
    v = (p.FUZZY - p[k]).to_numpy(); print("top1 fuzzy -", k, v.mean().round(3), np.percentile(v[rng.integers(0, len(v), (2000, len(v)))].mean(1), [2.5, 97.5]).round(3))
z = pd.read_csv(D / "trace_stats.csv"); print(z.describe().T[["mean", "50%", "min", "max"]].round(3).to_string())
