#!/usr/bin/env python3
"""Two sets of numbers quoted in the paper that the other scripts do not print.

1. Window labels in the recorded order if one anomalous request makes a window positive.
2. Paired bootstrap intervals (unit = trace, 4,000 resamples) for the component recommendation.
"""
import argparse
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent; W = 20
ap = argparse.ArgumentParser(); ap.add_argument("--data-dir", default=str(HERE / "data" / "trainticket")); a = ap.parse_args()
share, normal = [], []
for p in sorted(Path(a.data_dir).glob("[0-9]*.csv")):
    y = (pd.read_csv(p, usecols=["anomaly"]).anomaly.to_numpy() > 0).astype(int); y = y[int(.6 * len(y)):]
    k = np.convolve(y, np.ones(W, int), "valid"); share.append((k > 0).mean()); normal.append((k == 0).sum())
print(f"{len(share)} traces: positive test windows {np.mean(share):.3f} (mean), normal test windows {np.median(normal):.0f} (median)")
r = pd.read_csv(HERE / "results_incident" / "recommendation.csv"); rng = np.random.default_rng(0)
for c in ("first_top1", "first_top3"):
    p = r.groupby(["trace", "rule"])[c].mean().unstack()
    for k in ("MAXMEAN", "MAXCORR", "MAXSHARE"):
        v = (p.FUZZY - p[k]).to_numpy(); q = np.percentile(v[rng.integers(0, len(v), (4000, len(v)))].mean(1), [2.5, 97.5])
        print(f"{c} fuzzy - {k}: {v.mean():+.3f} [{q[0]:+.3f}, {q[1]:+.3f}]")
