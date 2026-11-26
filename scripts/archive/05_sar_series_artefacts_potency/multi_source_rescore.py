#!/usr/bin/env python
"""
E76 amendment A2 re-score: reads reports/multi_source_sar_scores.csv (per-compound scores from multi_source_sar_eval.py); no model is refitted.
PRIMARY (the verdict): E76's gates on S_G, S_H, S_L, S_A (S_M dropped: 14 of 20 compounds have max Tanimoto >= 0.5 to the dev HTS positives).
SECONDARY (reported only): all five sources with every compound of NN >= 0.5 removed; and the original five-source result.
Usage: python scripts/multi_source_rescore.py [--n-boot 5000]
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from common import DIRS
from company_eval import butina
from transfer_chembl_test import SEED

MODELS = ["BAG8", "C2", "B0", "NN"]


def auc(y, s):
    return float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else np.nan


def run(d, tags, n, rng, label):
    pt, dr = {}, {}
    print(f"\n== {label}: sources {tags}")
    for t in tags:
        x = d[d["src"] == t].reset_index(drop=True)
        y = x["y"].to_numpy()
        if y.sum() == 0 or y.sum() == len(y):
            print(f"  {t}: only one class left, skipped")
            continue
        lab, _ = butina(list(x["smiles"]))
        pt[t] = {k: auc(y, x[k].to_numpy()) for k in MODELS}
        ids = np.unique(lab)
        mem = {c: np.where(lab == c)[0] for c in ids}
        out = {k: [] for k in MODELS}
        sk = 0
        for _ in range(n):
            ix = np.concatenate([mem[c] for c in rng.choice(ids, len(ids))])
            if y[ix].sum() in (0, len(ix)):
                sk += 1
                continue
            for k in MODELS:
                out[k].append(roc_auc_score(y[ix], x[k].to_numpy()[ix]))
        dr[t] = {k: np.array(v) for k, v in out.items()}
        print(f"  {t}: n {len(x)} ({int(y.sum())} A / {int((1 - y).sum())} I), clusters {len(ids)}, skipped draws {sk}   " + "  ".join(f"{k} {pt[t][k]:.3f}" for k in MODELS))
    tags = list(pt)
    if not tags:
        return None
    mean = {k: float(np.mean([pt[t][k] for t in tags])) for k in MODELS}
    m = min(len(dr[t]["BAG8"]) for t in tags)
    comb = {k: np.mean([dr[t][k][:m] for t in tags], axis=0) for k in MODELS}
    ci = {k: np.percentile(comb[k], [2.5, 97.5]) for k in MODELS}
    for k in MODELS:
        print(f"   mean {k:5s} {mean[k]:.3f} [{ci[k][0]:.3f}, {ci[k][1]:.3f}]")
    dB = np.percentile(comb["BAG8"] - comb["B0"], [2.5, 97.5])
    dN = np.percentile(comb["BAG8"] - comb["NN"], [2.5, 97.5])
    print(f"   BAG8 - B0 {mean['BAG8'] - mean['B0']:+.3f} [{dB[0]:+.3f}, {dB[1]:+.3f}]   BAG8 - NN {mean['BAG8'] - mean['NN']:+.3f} [{dN[0]:+.3f}, {dN[1]:+.3f}]")
    g1 = mean["BAG8"] >= 0.65 and ci["BAG8"][0] > 0.5
    g2 = mean["BAG8"] - mean["B0"] >= 0.05 and mean["BAG8"] - mean["NN"] >= 0.05
    g3 = all(pt[t]["BAG8"] > 0.5 for t in tags)
    v = "SAR-informative (descriptive)" if g1 and g2 and g3 else ("ranks, but not beyond property or nearest-neighbour baselines" if g1 and g3 else "not shown")
    print(f"   READING: {v}   [gates: (1) {g1}; (2) {g2}; (3) {g3}]")
    return v


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-boot", type=int, default=5000)
    a = ap.parse_args()
    d = pd.read_csv(DIRS["reports"] / "multi_source_sar_scores.csv")
    rng = np.random.default_rng(SEED)
    # NOTE: column 'NN' is the nearest-neighbour SCORE = max Tanimoto to the dev HTS positives (same quantity as the overlap)
    print("PRIMARY (verdict)")
    run(d, ["S_G", "S_H", "S_L", "S_A"], a.n_boot, rng, "PRIMARY: S_M dropped")
    print("\nSECONDARY (reported only)")
    run(d[d["NN"] < 0.5], ["S_G", "S_M", "S_H", "S_L", "S_A"], a.n_boot, rng, "all sources, compounds with max sim >= 0.5 removed")
    run(d, ["S_G", "S_M", "S_H", "S_L", "S_A"], a.n_boot, rng, "original five sources (E76 as run)")


if __name__ == "__main__":
    main()
