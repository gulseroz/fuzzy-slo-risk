#!/usr/bin/env python3
"""Incident-based evaluation with training-only tuning for every method.

Anomalous requests in the source traces are scattered at random over request order,
so the traces contain no incidents. Because request order is exchangeable, we build
streams from the same real requests in which faulty requests fall inside known
incident periods.

Per trace: first 60% of requests -> calibration stream, last 40% -> test stream (no
request is shared). t = P99 of normal training latency. Hyperparameters and the alarm
threshold are chosen on the calibration stream only (max recall s.t. FAR <= budget).

Scenarios (incident length L=40, one fault type per incident):
  q20/q50/q100  constant faulty share 0.2 / 0.5 / 1.0
  ramp          faulty share rises linearly from 0 to 1
  natural       original order; window positive if it holds more anomalies than chance
"""
from __future__ import annotations
import argparse, math, os, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.signal import lfilter
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
W, L, MAX_INC, ALPHA = 20, 40, 10, 0.8
BUDGETS = (0.01, 0.05)
SCEN = {"q20": np.full(L, .2), "q50": np.full(L, .5), "q100": np.ones(L), "ramp": (np.arange(L) + .5) / L}
PRIMARY = "q50"
WIDTHS = [.05, .1, .15, .2, .25, .3, .35, .4, .45, .5]
GRID = {"FUZZY": WIDTHS, "HINGE": WIDTHS, "EWMA": [.05, .1, .2, .3, .5], "CUSUM": [.5, 1., 1.5, 2.],
        "PAGE_HINKLEY": [.05, .25, .5, 1.], "VR": [None], "P95": [None], "P99": [None], "MEAN": [None], "KS": [None]}
FIXED = {"FUZZY_FIXED": ("FUZZY", .1), "HINGE_FIXED": ("HINGE", .1)}  # fixed width, delta = 0.1 t

roll = lambda a, w=W: np.lib.stride_tricks.sliding_window_view(a, w)


def scorer(x, t, ref):
    """Return f(method, parameter) -> window-end scores."""
    xw = roll(x); mu, sd = ref.mean(), max(ref.std(ddof=1), 1e-12); srt = np.sort(ref); cache = {}
    def f(m, p):
        if (m, p) in cache: return cache[m, p]
        if m == "FUZZY": s = np.clip((xw - (t - p * t)) / (p * t), 0, 1).mean(1)      # 1 - mean mu(x,t)
        elif m == "HINGE": s = np.maximum(0, (xw - (t - p * t)) / (p * t)).mean(1)
        elif m == "VR": s = (xw > t).mean(1)
        elif m in ("P95", "P99"): s = np.percentile(xw, int(m[1:]), axis=1)
        elif m == "MEAN": s = xw.mean(1)
        elif m == "EWMA": s = lfilter([p], [1, p - 1], x, zi=[(1 - p) * x[0]])[0][W - 1:]
        elif m == "CUSUM":
            c = np.cumsum((x - mu - p * sd) / sd); s = (c - np.minimum(0, np.minimum.accumulate(c)))[W - 1:]
        elif m == "PAGE_HINKLEY":
            prev = np.r_[x[0], np.cumsum(x)[:-1] / np.arange(1, len(x))]
            c = np.cumsum((x - prev - p * sd) / sd); s = (c - np.minimum(0, np.minimum.accumulate(c)))[W - 1:]
        elif m == "KS":
            v = np.sort(xw, 1); n = srt.size
            r, l = np.searchsorted(srt, v, "right") / n, np.searchsorted(srt, v, "left") / n
            s = np.maximum(np.abs(np.arange(1, W + 1) / W - r).max(1), np.abs(np.arange(W) / W - l).max(1))
        cache[m, p] = np.round(s, 10)  # remove floating-point noise from ties
        return cache[m, p]
    return f


def threshold(s, pos, neg, b):
    """Lowest observed score whose FAR on `neg` is <= b."""
    ns = np.sort(s[neg])[::-1]; k = int(math.floor(b * ns.size + 1e-9))
    if k >= ns.size: return -np.inf
    above = s[(pos | neg) & (s > ns[k])]
    return float(above.min()) if above.size else np.inf


def auc(s, pos, neg):
    r = rankdata(np.r_[s[pos], s[neg]]); p, n = pos.sum(), neg.sum()
    return (r[:p].sum() - p * (p + 1) / 2) / (p * n) if p and n else np.nan


def build(idx, y, q, rng):
    """Order the requests `idx` into a stream; returns request order and incident id per position."""
    norm = rng.permutation(idx[y[idx] == 0]); pools = {c: list(rng.permutation(idx[y[idx] == c])) for c in (1, 2)}
    norm = list(norm); segs = []; order = rng.permutation([1, 2])
    for e in range(MAX_INC):
        c = int(order[e % 2]); mask = rng.random(L) < q; k = int(mask.sum())
        if k == 0 or k > len(pools[c]) or (L - k) > len(norm) - (e + 2) * 2 * W: break
        s = np.empty(L, int); s[mask] = [pools[c].pop() for _ in range(k)]; s[~mask] = [norm.pop() for _ in range(L - k)]
        segs.append(s)
    n = len(segs); spare = len(norm) - (n + 1) * 2 * W                     # every gap >= 2W normal requests
    cuts = np.sort(rng.integers(0, spare + 1, n)); gaps = np.diff(np.r_[0, cuts, spare]) + 2 * W
    out, inc, i = [], [], 0
    for e in range(n + 1):
        out.append(norm[i:i + gaps[e]]); inc.append(np.zeros(gaps[e], int)); i += gaps[e]
        if e < n: out.append(segs[e]); inc.append(np.full(L, e + 1))
    return np.concatenate(out).astype(int), np.concatenate(inc)


def recommend(o, inc, we, pred, x, y, R, t, d, tops, meta):
    rows = []
    for e in range(1, inc.max() + 1):
        hit = np.flatnonzero(pred & (inc[we] == e))
        if not hit.size: continue
        pos = we[hit][:, None] + np.arange(-W + 1, 1); ids = o[pos]; xw, rw = x[ids], R[ids]
        lab = int(y[o[inc == e]].max()); top = tops.get(lab)
        if top is None: continue
        risk = lambda v: np.clip((v - (t - d)) / d, 0, 1)
        cf = risk(np.maximum(0, xw[..., None] - (1 - ALPHA) * rw)).mean(1); D = risk(xw).mean(1)[:, None] - cf
        xc = xw - xw.mean(1, keepdims=True); rc = rw - rw.mean(1, keepdims=True)
        corr = (rc * xc[..., None]).mean(1) / (rc.std(1) * xc.std(1)[:, None] + 1e-12)
        J = {"FUZZY": D.argmax(1), "MAXMEAN": rw.mean(1).argmax(1), "MAXCORR": corr.argmax(1),
             "MAXSHARE": (rw / np.maximum(xw, 1e-9)[..., None]).mean(1).argmax(1)}
        for m, j in J.items():
            adj = np.diff(we[hit]) == 1
            rows.append({**meta, "incident": e, "fault": lab, "rule": m, "first_top1": int(j[0] == top[0]),
                         "first_top3": int(j[0] in top[:3]), "all_top1": float((j == top[0]).mean()),
                         "all_top3": float(np.isin(j, top[:3]).mean()), "switches": int((np.diff(j) != 0)[adj].sum()),
                         "pairs": int(adj.sum()), "delta": float(D[np.arange(len(j)), j].mean())})
    return rows


def one(a):
    path, reps = a; tid = Path(path).stem; df = pd.read_csv(path)
    x, y = df["Latency"].to_numpy(float), df["anomaly"].to_numpy(int); n = int(.6 * len(x)); idx = np.arange(len(x))
    ref = x[:n][y[:n] == 0]; t = np.percentile(ref, 99)
    cols = [c for c in df.columns if c not in ("Latency", "anomaly") and pd.api.types.is_numeric_dtype(df[c])]
    R = df[cols].to_numpy(float); base = np.median(R[:n][y[:n] == 0], 0)
    tops = {c: np.argsort(-(np.median(R[:n][y[:n] == c], 0) - base), kind="stable") for c in (1, 2) if (y[:n] == c).sum() >= 5}
    rows, width, rec = [], [], []
    for sc in [*SCEN, "natural"]:
        for rep in range(reps if sc != "natural" else 1):
            seed = [int(tid), list([*SCEN, "natural"]).index(sc), rep]; meta = dict(trace=tid, scenario=sc, rep=rep); S = []
            for part, ids in enumerate((idx[:n], idx[n:])):
                if sc == "natural":
                    o, inc = ids, None; we = np.arange(W - 1, len(o)); cnt = roll((y[o] > 0).astype(int)).sum(1)
                    p = (y[:n] > 0).mean(); pm = [math.comb(W, i) * p**i * (1 - p)**(W - i) for i in range(W + 1)]
                    k = next(k for k in range(W + 1) if sum(pm[k:]) <= .05); pos = cnt >= k; neg = ~pos
                else:
                    o, inc = build(ids, y, SCEN[sc], np.random.default_rng(seed + [part])); we = np.arange(W - 1, len(o))
                    pos = inc[we] > 0; neg = roll(inc).max(1) == 0
                S.append((o, inc, we, pos, neg, scorer(x[o], t, ref)))
            (_, _, _, p1, n1, f1), (o, inc, we, p2, n2, f2) = S
            if not p1.any() or not p2.any(): continue
            for b in BUDGETS:
                cal = {}
                for m, g in GRID.items():
                    for p in g:
                        s = f1(m, p); th = threshold(s, p1, n1, b); cal[m, p] = (float((s[p1] >= th).mean()), th)
                pick = {m: max(g, key=lambda p: cal[m, p][0]) for m, g in GRID.items()}
                conf = {m: (m, p) for m, p in pick.items()} | FIXED
                for name, (m, p) in conf.items():
                    s = f2(m, p); pred = s >= cal[m, p][1]; ns = np.sort(s[n2])[::-1]; v = ns[int(b * ns.size)]
                    r = dict(**meta, budget=b, method=name, param=p, recall=float(pred[p2].mean()), far=float(pred[n2].mean()),
                             matched_recall=float((s[p2] > v).mean()), auc=auc(s, p2, n2), neg=int(n2.sum()), pos=int(p2.sum()))
                    if inc is not None:
                        dl = []
                        for e in range(1, inc.max() + 1):
                            h = we[pred & (inc[we] == e)]; dl.append(h[0] - np.flatnonzero(inc == e)[0] + 1 if h.size else np.nan)
                        dl = np.array(dl, float); r |= dict(incidents=len(dl), detected=float(np.isfinite(dl).mean()),
                            delay=float(np.nanmean(dl)) if np.isfinite(dl).any() else np.nan, delay_censored=float(np.where(np.isfinite(dl), dl, L).mean()))
                    rows.append(r)
                    if name == "FUZZY" and sc == PRIMARY and b == .01:
                        rec += recommend(o, inc, we, pred, x, y, R, t, p * t, tops, meta)
                if b == .01:
                    for p in WIDTHS:
                        s = f2("FUZZY", p); h = f2("HINGE", p)
                        width.append(dict(**meta, width=p, fuzzy=float((s[p2] >= cal["FUZZY", p][1]).mean()), hinge=float((h[p2] >= cal["HINGE", p][1]).mean()),
                                          fuzzy_far=float((s[n2] >= cal["FUZZY", p][1]).mean()), hinge_far=float((h[n2] >= cal["HINGE", p][1]).mean())))
    ya = (y > 0).astype(int); ch = np.r_[0, np.flatnonzero(np.diff(ya)) + 1, len(ya)]; runs = np.diff(ch)[ya[ch[:-1]] == 1]
    st = dict(trace=tid, n=len(x), t=t, p=ya.mean(), lag1=np.corrcoef(ya[1:], ya[:-1])[0, 1], lag1_latency=np.corrcoef(x[1:], x[:-1])[0, 1],
              med_normal=np.median(x[ya == 0]), med_fault=np.median(x[ya == 1]), viol_fault=(x[ya == 1] > t).mean(), test_p99=np.percentile(x[n:], 99),
              **{f"run{k}": int((runs == k).sum()) for k in range(1, 9)}, nruns=len(runs))
    return rows, width, rec, st


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data-dir", default=str(HERE / "data" / "trainticket"))
    ap.add_argument("--outdir", default=str(HERE / "results_incident")); ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2)); ap.add_argument("--max-traces", type=int, default=0)
    a = ap.parse_args(); t0 = time.time(); paths = sorted(map(str, Path(a.data_dir).glob("[0-9]*.csv")))
    if a.max_traces: paths = paths[:a.max_traces]
    with Pool(a.jobs) as p: res = p.map(one, [(q, a.reps) for q in paths], chunksize=4)
    out = Path(a.outdir); out.mkdir(exist_ok=True)
    for i, nm in enumerate(("monitoring", "band_width", "recommendation")):
        pd.DataFrame([r for z in res for r in z[i]]).to_csv(out / f"{nm}.csv", index=False)
    pd.DataFrame([z[3] for z in res]).to_csv(out / "trace_stats.csv", index=False)
    print(f"{len(paths)} traces, {a.reps} replicates, {time.time() - t0:.0f} s -> {out}")


if __name__ == "__main__":
    main()
