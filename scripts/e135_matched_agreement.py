#!/usr/bin/env python
"""
E135 (declared in docs/experiment_log.md BEFORE it is run): size-matched test of the BAG8 + GF agreement tier. E105 G3 reported that the positive (P) rate in the top 10 % of BOTH scores (0.622, n 98) is 4.09 times the rate in exactly one (0.152, n 184), but those tiers differ in size and any two correlated scores with signal produce such a ratio. The fair question: does the agreement tier hold more P than a SAME-SIZE top slice of a single score or of a plain rank average? Evaluation only; no model is trained; scores as in E105 (E78 P + R compounds, BAG8 from reports/e78_scores.csv, GF from the E103 cache / E69 network, no new fitting).
Tiers (fixed now): ranks are percentiles within the P + R set. AGREE = top 10 % of BOTH BAG8 and GF (size N0). Controls of the same size N0: TOP_BAG8 (top N0 by BAG8), TOP_GF, TOP_MEAN (top N0 by the mean of the two ranks). Descriptive only: TOP_MIN (top N0 by the smaller of the two ranks; nearly the same set as AGREE by construction).
Gate H1: P rate(AGREE) - max(P rate of TOP_BAG8, TOP_GF, TOP_MEAN) >= +0.03 with the lower bound of a cluster bootstrap (Butina 0.50 over the P+R compounds, 2,000 resamples; tier sizes recomputed in each resample; the control is the best of the three in that resample) > 0. Reading: AGREEMENT ADDS if H1 is met; UNRESOLVED if the point difference is >= +0.03 but the lower bound <= 0; NO ADDED VALUE otherwise (the 4x ratio of E105 is then the generic enrichment of any two correlated scores, and 'agreement tier' stays a review aid only). Needs N0 >= 30, else CANNOT BE RESOLVED.
Prediction (mine): NO ADDED VALUE ~70 %; UNRESOLVED ~20 %; AGREEMENT ADDS ~10 %. Expected point difference about 0 to +0.04 (E105: BAG8 alone 0.405 and GF alone 0.384 at n 190; the agreement tier already is a blend of the same information).
Usage: python scripts\\e135_matched_agreement.py [--workers 8] [--n-boot 2000]
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from scipy.stats import rankdata

SEED = 2026
Q = 0.90
MIN_N0, DELTA = 30, 0.03


def tiers(y, sb, sg):
    """P rates of AGREE and the same-size controls; None if the agreement tier is too small"""
    n = len(y)
    rb, rg = rankdata(sb) / n, rankdata(sg) / n
    ag = (rb >= np.quantile(rb, Q)) & (rg >= np.quantile(rg, Q))
    n0 = int(ag.sum())
    if n0 < 5:
        return None
    top = lambda s: np.argsort(-s, kind="stable")[:n0]
    out = {
        "AGREE": float(y[ag].mean()),
        "TOP_BAG8": float(y[top(rb)].mean()),
        "TOP_GF": float(y[top(rg)].mean()),
        "TOP_MEAN": float(y[top(rb + rg)].mean()),
        "TOP_MIN": float(y[top(np.minimum(rb, rg))].mean()),
    }
    out["n0"] = n0
    out["diff"] = out["AGREE"] - max(out["TOP_BAG8"], out["TOP_GF"], out["TOP_MEAN"])
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--n-boot", type=int, default=2000)
    a = ap.parse_args()
    from common import DIRS, ensure_directories
    from company_eval import butina
    from gf_followup_eval import GF
    ensure_directories()
    R = DIRS["reports"]
    s = pd.read_csv(R / "e78_scores.csv")
    s = s[s["group"].isin(["P", "R"])].reset_index(drop=True)
    y = (s["group"] == "P").to_numpy().astype(int)
    sb = s["BAG8"].to_numpy(float)
    sg = np.asarray(GF(R, a.workers)(list(s["smi"])), float)
    ok = np.isfinite(sb) & np.isfinite(sg)
    s, y, sb, sg = s[ok].reset_index(drop=True), y[ok], sb[ok], sg[ok]
    print(f"E78 P {int(y.sum())}, R {int((1 - y).sum())} (P prevalence {y.mean():.3f})")
    t0 = tiers(y, sb, sg)
    if t0 is None or t0["n0"] < MIN_N0:
        print("READING: CANNOT BE RESOLVED (agreement tier smaller than 30)")
        return
    print(f"agreement tier size N0 = {t0['n0']}")
    for k in ("AGREE", "TOP_BAG8", "TOP_GF", "TOP_MEAN", "TOP_MIN"):
        print(f"   {k:9s} P rate {t0[k]:.3f}  (n {t0['n0']})")
    lab, _ = butina(list(s["smi"]), 0.5)
    ucl = np.unique(lab)
    mem = {c: np.where(lab == c)[0] for c in ucl}
    rng = np.random.default_rng(SEED)
    bs = []
    for _ in range(a.n_boot):
        ix = np.concatenate([mem[c] for c in rng.choice(ucl, size=len(ucl), replace=True)])
        t = tiers(y[ix], sb[ix], sg[ix])
        if t is not None:
            bs.append(t["diff"])
    lo, hi = np.percentile(bs, [2.5, 97.5])
    d = t0["diff"]
    print(f"\nAGREE - best same-size control {d:+.3f} [{lo:+.3f}, {hi:+.3f}] ({len(bs)} usable resamples)")
    reading = "AGREEMENT ADDS" if (d >= DELTA and lo > 0) else "UNRESOLVED" if d >= DELTA else "NO ADDED VALUE"
    print(f"READING (as declared): {reading}")
    (R / "e135_result.json").write_text(json.dumps(dict(reading=reading, lo=float(lo), hi=float(hi), **t0), default=float))


if __name__ == "__main__":
    main()
