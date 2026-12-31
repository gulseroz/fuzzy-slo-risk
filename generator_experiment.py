#!/usr/bin/env python3
"""Fuzzy monitor with other membership generators, on the same streams as incident_experiment.py.

Every generator is a function of z = min(1, (t - x) / delta).  For each one the relative width
delta / t is calibrated as in the main experiment (max calibration recall s.t. FAR <= 1%), but on a
grid up to 1.0, because some generators need wider bands.  ANY calibrates generator and width together.
LINEAR_MAIN keeps the grid of the main experiment (up to 0.5) and must reproduce it.
Output: results_incident/generators.csv, generator_recommendation.csv, generator_summary.csv
"""
from __future__ import annotations
import argparse, math, os, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pandas as pd
import incident_experiment as ie

W, L, B = ie.W, ie.L, .01
GEN = {"LINEAR": lambda z: z, "SQRT": np.sqrt, "REVPOW": lambda z: 1 - (1 - z) ** 2,
       "EXP": lambda z: (1 - np.exp(-3 * z)) / (1 - math.exp(-3)), "SCURVE": lambda z: z * z * (3 - 2 * z), "SQUARE": lambda z: z * z}
# mean of the safety margin S_g in units of delta: integral of 1 - g over [0, 1]
MEAN = {g: float(1 - f(np.linspace(5e-6, 1 - 5e-6, 100000)).mean()) for g, f in GEN.items()}
WIDE = [round(.05 * i, 2) for i in range(1, 21)]


def risk(x, t, g, p): return 1 - GEN[g](np.clip((t - x) / (p * t), 0, 1))


def one(a):
    path, reps = a; tid = Path(path).stem; df = pd.read_csv(path)
    x, y = df["Latency"].to_numpy(float), df["anomaly"].to_numpy(int); n = int(.6 * len(x)); idx = np.arange(len(x)); ref = x[:n][y[:n] == 0]; t = np.percentile(ref, 99)
    cols = [c for c in df.columns if c not in ("Latency", "anomaly") and pd.api.types.is_numeric_dtype(df[c])]
    R = df[cols].to_numpy(float); base = np.median(R[:n][y[:n] == 0], 0)
    tops = {c: np.argsort(-(np.median(R[:n][y[:n] == c], 0) - base), kind="stable") for c in (1, 2) if (y[:n] == c).sum() >= 5}
    rows, rec = [], []; names = [*ie.SCEN, "natural"]
    for sc in names:
        for rep in range(reps if sc != "natural" else 1):
            S = []
            for part, ids in enumerate((idx[:n], idx[n:])):
                if sc == "natural":
                    o, inc = ids, None; cnt = ie.roll((y[o] > 0).astype(int)).sum(1); p = (y[:n] > 0).mean()
                    pm = [math.comb(W, i) * p**i * (1 - p)**(W - i) for i in range(W + 1)]; k = next(k for k in range(W + 1) if sum(pm[k:]) <= .05); pos = cnt >= k; neg = ~pos
                else:
                    o, inc = ie.build(ids, y, ie.SCEN[sc], np.random.default_rng([int(tid), names.index(sc), rep, part])); pos = inc[W - 1:] > 0; neg = ie.roll(inc).max(1) == 0
                S.append((o, inc, pos, neg))
            (o1, _, p1, n1), (o2, inc, p2, n2) = S
            if not p1.any() or not p2.any(): continue
            win = lambda o, g, p: (lambda c: np.round((c[W:] - c[:-W]) / W, 10))(np.r_[0., np.cumsum(risk(x[o], t, g, p))])
            cal = {}
            for g in GEN:
                for p in WIDE: s = win(o1, g, p); th = ie.threshold(s, p1, n1, B); cal[g, p] = (float((s[p1] >= th).mean()), th)
            conf = {}
            for g in GEN: conf[g] = (g, max(WIDE, key=lambda p: cal[g, p][0]))
            conf["LINEAR_MAIN"] = ("LINEAR", max(ie.WIDTHS, key=lambda p: cal["LINEAR", p][0]))
            conf["ANY"] = max(((g, p) for g in GEN for p in WIDE), key=lambda c: cal[c][0])
            we = np.arange(W - 1, len(o2))
            for name, (g, p) in conf.items():
                s = win(o2, g, p); pred = s >= cal[g, p][1]; ns = np.sort(s[n2])[::-1]; v = ns[int(B * ns.size)]
                r = dict(trace=tid, scenario=sc, rep=rep, method=name, generator=g, param=p, recall=float(pred[p2].mean()), far=float(pred[n2].mean()),
                         matched_recall=float((s[p2] > v).mean()), auc=ie.auc(s, p2, n2))
                if inc is not None:
                    dl = [(lambda h: h[0] - np.flatnonzero(inc == e)[0] + 1 if h.size else L)(we[pred & (inc[we] == e)]) for e in range(1, inc.max() + 1)]; r["delay_censored"] = float(np.mean(dl))
                rows.append(r)
                if sc == ie.PRIMARY and name in GEN:
                    for e in range(1, inc.max() + 1):
                        hit = np.flatnonzero(pred & (inc[we] == e)); top = tops.get(int(y[o2[inc == e]].max()))
                        if not hit.size or top is None: continue
                        ids = o2[we[hit[0]] - np.arange(W)]; D = risk(x[ids], t, g, p).mean() - risk(np.maximum(0, x[ids][:, None] - (1 - ie.ALPHA) * R[ids]), t, g, p).mean(0)
                        j = D.argmax(); rec.append(dict(trace=tid, rep=rep, incident=e, generator=g, first_top1=int(j == top[0]), first_top3=int(j in top[:3])))
    return rows, rec


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data-dir", default=str(ie.HERE / "data" / "trainticket")); ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2)); ap.add_argument("--max-traces", type=int, default=0); a = ap.parse_args(); t0 = time.time()
    paths = sorted(map(str, Path(a.data_dir).glob("[0-9]*.csv")))[:a.max_traces or None]; out = ie.HERE / "results_incident"
    with Pool(a.jobs) as p: res = p.map(one, [(q, a.reps) for q in paths], chunksize=4)
    m = pd.DataFrame([r for z in res for r in z[0]]); c = pd.DataFrame([r for z in res for r in z[1]]); print(f"{len(paths)} traces, {time.time() - t0:.0f} s")
    if a.max_traces: return print(m.groupby(["scenario", "method"])[["recall", "far", "matched_recall"]].mean().round(3).to_string())
    m.to_csv(out / "generators.csv", index=False); c.to_csv(out / "generator_recommendation.csv", index=False)
    # the linear generator must reproduce the main experiment exactly
    ref = pd.read_csv(out / "monitoring.csv", dtype={"trace": str}); ref = ref[(ref.budget == B) & (ref.method == "FUZZY")]
    k = ["trace", "scenario", "rep"]; q = m[m.method == "LINEAR_MAIN"].merge(ref, on=k, suffixes=("", "_ref")); print("linear vs main run:", len(q), len(ref), "max difference", max((q[v] - q[v + "_ref"]).abs().max() for v in ("recall", "far", "matched_recall", "param")))
    T = m.groupby(["scenario", "trace", "method"])[["recall", "far", "matched_recall", "auc", "delay_censored"]].mean(); rng = np.random.default_rng(0); rows = []
    for (sc, g), z in T.groupby(level=["scenario", "method"]):
        v = (z.matched_recall.droplevel(["scenario", "method"]) - T.matched_recall.xs((sc, "LINEAR"), level=("scenario", "method"))).to_numpy(); lo, hi = np.percentile(v[rng.integers(0, v.size, (2000, v.size))].mean(1), [2.5, 97.5])
        par = m[(m.scenario == sc) & (m.method == g)].param; rows.append(dict(scenario=sc, method=g, **z.mean(), diff=v.mean(), lo=lo, hi=hi, median_width=par.median(), median_margin=(par * m.loc[par.index, "generator"].map(MEAN)).median(), edge=(par >= (.5 if g == "LINEAR_MAIN" else 1.)).mean()))
    s = pd.DataFrame(rows); s.to_csv(out / "generator_summary.csv", index=False); print(s.round(3).to_string(index=False))
    p = c.groupby(["trace", "generator"])[["first_top1", "first_top3"]].mean().unstack(); print(p.mean().unstack(0).round(3).to_string())
    for g in GEN:
        v = (p.first_top1[g] - p.first_top1.LINEAR).to_numpy(); print("top-1", g, "- LINEAR", v.mean().round(3), np.percentile(v[rng.integers(0, v.size, (2000, v.size))].mean(1), [2.5, 97.5]).round(3))
    a_ = m[m.method == "ANY"]; print(a_.groupby("scenario").generator.value_counts(normalize=True).unstack().round(2).to_string())


if __name__ == "__main__":
    main()
