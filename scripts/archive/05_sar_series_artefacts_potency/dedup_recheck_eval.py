#!/usr/bin/env python
"""
E109: do the headline screen-side numbers survive de-duplication of structures? Declared in docs/experiment_log.md BEFORE it is run. Label-free re-scoring: nothing is trained; uses reports/e78_scores.csv (non-dev P / H_art / R rows with the standing scores) as E91 / E92 / E100 / E103.
Why: E106 showed that the E102 AUC of 0.602 on the e78_scores rows fell to 0.571 on unique structures (the rows contain repeated structures, probably several PubChem substances or CIDs per structure). The same rows underlie E91 (P vs H_art 0.645), E92, E100 (top-50 purity) and E103.
Key = InChIKey connectivity block (first 14 characters) of the standardised structure; one row per (group, key) is kept; a structure that sits in two groups is reported (and kept in both).
Checks, rows versus unique structures (Butina-0.50 cluster bootstrap on the unique set):
  A  AUC P vs R and P vs H_art for BAG8, C2, B0 (and NN if present).
  B  E100 rule: artefact share among the top k (k = round(50 * n / 462)) of the P + H_art pool by BAG8, minus the pool share; E100 gate: <= -0.10 with the upper bound < 0.
Gate H (headline numbers stand): for BAG8, P vs R and P vs H_art each change by <= 0.02 between rows and unique structures (absolute), AND E100's gate B is still met on the unique pool.
Usage: python scripts/dedup_recheck_eval.py [--n-boot 3000]
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem.inchi import MolToInchiKey
from sklearn.metrics import roc_auc_score

from artefact_rules_eval import butina_labels
from chem_utils import standardize
from common import DIRS, ensure_directories
from transfer_chembl_test import SEED

CH_G, TOPN_G = 0.02, -0.10


def auc(y, s):
    return float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else np.nan


def share_top(art, score, k):
    k = int(max(1, min(k, len(art))))
    return float(art[np.argsort(-score, kind="stable")[:k]].mean())


def analyse(df, models, n_boot, rng, tag):
    mols = [Chem.MolFromSmiles(x) for x in df["smi"]]
    lab = butina_labels(mols)
    ids = np.unique(lab)
    mem = {c: np.where(lab == c)[0] for c in ids}
    grp = df["group"].to_numpy()

    def a_stats(ix):
        o = {}
        for m in models:
            for nm, g1, g0 in (("PvsR", "P", "R"), ("PvsH", "P", "H_art")):
                sel = ix[np.isin(grp[ix], [g1, g0])]
                o[(nm, m)] = auc((grp[sel] == g1).astype(int), df[m].to_numpy(float)[sel])
        return o

    def t_stats(ix):
        sel = ix[np.isin(grp[ix], ["P", "H_art"])]
        art = (grp[sel] == "H_art").astype(float)
        k = round(50 * len(sel) / 462)
        return share_top(art, df["BAG8"].to_numpy(float)[sel], k) - art.mean(), art.mean(), share_top(art, df["BAG8"].to_numpy(float)[sel], k), k

    allix = np.arange(len(df))
    pt, tt = a_stats(allix), t_stats(allix)
    bs_a, bs_t = [], []
    for _ in range(n_boot):
        ix = np.concatenate([mem[c] for c in rng.choice(ids, len(ids))])
        bs_a.append(a_stats(ix))
        bs_t.append(t_stats(ix)[0])
    res = {}
    for key in pt:
        arr = np.array([b[key] for b in bs_a], float)
        res[key] = (pt[key], *np.nanpercentile(arr, [2.5, 97.5]))
    lo, hi = np.nanpercentile(bs_t, [2.5, 97.5])
    print(f"\n--- {tag}: P {int((grp == 'P').sum())}, H_art {int((grp == 'H_art').sum())}, R {int((grp == 'R').sum())} ---")
    for nm, lbl in (("PvsR", "P vs R"), ("PvsH", "P vs H_art")):
        print(f"   {lbl:11s} " + "  ".join(f"{m} {res[(nm, m)][0]:.3f} [{res[(nm, m)][1]:.3f}, {res[(nm, m)][2]:.3f}]" for m in models))
    print(f"   E100 rule (top {tt[3]} of the P+H_art pool by BAG8): artefact share {100 * tt[2]:.1f} % vs pool {100 * tt[1]:.1f} %, difference {100 * tt[0]:+.1f} pp [{100 * lo:+.1f}, {100 * hi:+.1f}]")
    return res, (tt[0], lo, hi)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-boot", type=int, default=3000)
    a = ap.parse_args()
    ensure_directories()
    R = DIRS["reports"]
    rng = np.random.default_rng(SEED)
    s = pd.read_csv(R / "e78_scores.csv")
    s = s[s["group"].isin(["P", "H_art", "R"])].reset_index(drop=True)
    models = [m for m in ("BAG8", "C2", "B0", "NN") if m in s.columns]
    keys = []
    for x in s["smi"]:
        m = standardize(x) if isinstance(x, str) else None
        keys.append(MolToInchiKey(m)[:14] if m is not None else None)
    s["key"] = keys
    s = s[s["key"].notna()].reset_index(drop=True)
    print(f"rows {len(s)}; models {models}")
    for g in ("P", "H_art", "R"):
        sub = s[s["group"] == g]
        print(f"   {g}: rows {len(sub)}, unique structures {sub['key'].nunique()}, repeated rows {len(sub) - sub['key'].nunique()}")
    kp, kh, kr = (set(s.loc[s["group"] == g, "key"]) for g in ("P", "H_art", "R"))
    print(f"   structures in both P and H_art: {len(kp & kh)}; in both P and R: {len(kp & kr)}; in both H_art and R: {len(kh & kr)}")
    u = s.drop_duplicates(["group", "key"]).reset_index(drop=True)
    r_rows, t_rows = analyse(s, models, a.n_boot, rng, "rows (as E91 / E100 / E103)")
    r_uni, t_uni = analyse(u, models, a.n_boot, rng, "unique structures")
    d = {nm: r_uni[(nm, "BAG8")][0] - r_rows[(nm, "BAG8")][0] for nm in ("PvsR", "PvsH")}
    ok_a = all(abs(v) <= CH_G for v in d.values())
    ok_b = t_uni[0] <= TOPN_G and t_uni[2] < 0
    print(f"\nBAG8 change rows -> unique: P vs R {d['PvsR']:+.3f}, P vs H_art {d['PvsH']:+.3f}")
    print("\n== PRE-DECLARED READING (E109), descriptive; nothing adopted ==")
    print(f"   (A) both BAG8 AUC changes within +-{CH_G}: {ok_a};   (B) E100 gate on the unique pool (diff <= {TOPN_G:+.2f}, upper bound < 0): {ok_b}")
    print(f"   GATE H (headline numbers stand): {ok_a and ok_b}")
    u.to_csv(R / "e109_unique_scores.csv", index=False)


if __name__ == "__main__":
    main()
