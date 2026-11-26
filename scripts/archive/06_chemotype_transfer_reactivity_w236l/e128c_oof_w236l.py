#!/usr/bin/env python
"""
E128c (declared in docs/experiment_log.md BEFORE it is run): E128 (GAP -0.123 [-0.256, -0.013], 18 retained) and E128b (matched GAP -0.118 [-0.261, +0.021], 17 retained) leave the W236L gap unresolved for lack of retained compounds. E128c adds the DEV compounds with a known W236L status by scoring them OUT OF FOLD, which roughly doubles the retained count.
Population: primary active (2239), confirmed (2287 active), not parental-active (2282), tested in the W236L screen (2558), sulfonylpyrimidine series removed (E121 SMARTS), duplicates removed. RETAINED = active in 2558, LOST = inactive. Two strata: DEV (cid in the dev HTS or standardised SMILES in the dev set) and NON-DEV.
Scores (C2, the frozen HTS recipe): DEV compounds and dev inactives get 5-fold group-cross-validated out-of-fold scores (random group-fold assignment, groups = the dev cluster column, seed 2026); NON-DEV compounds and 3,000 random non-dev inactives are scored by C2 fitted on all dev (as E128).
Metric: for each compound the percentile of its score within ITS stratum's reference (DEV: all dev inactives' out-of-fold scores; NON-DEV: the 3,000 non-dev inactives); the mean percentile of a group equals its AUC against the reference. GAP = mean percentile(RETAINED) - mean percentile(LOST), pooled over both strata. Cluster bootstrap (Butina 0.50 over all evaluated compounds, 2,000 resamples) for the 95 % CI.
Reading (same as E128, fixed now): GAP-PRESENT if GAP <= -0.10 and the CI upper bound < 0; NO GAP if GAP >= -0.05; otherwise UNRESOLVED. Needs >= 30 RETAINED compounds in total, else CANNOT BE RESOLVED.
Descriptive: GAP by stratum, counts, the E128 non-dev C2 value for reference (-0.122, no CI).
Predictions: GAP-PRESENT ~45%; UNRESOLVED ~35%; NO GAP ~20% (dev out-of-fold gaps may be smaller because dev compounds have near neighbours in the training folds).
Usage: python scripts\\e128c_oof_w236l.py [--workers 8] [--quick]
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from rdkit import Chem

from common import DIRS, ensure_directories
from company_eval import butina
from e121_reactive_negatives import SERIES, pct_in
from e130_strength_recovery import reference, setup, std
from train_hts_models import compute_features
from transfer_chembl_test import SEED, dev_features, fit, matrix


def gap(pct, ret, idx=None):
    if idx is not None:
        pct, ret = pct[idx], ret[idx]
    if ret.sum() < 2 or (~ret).sum() < 2:
        return np.nan
    return float(pct[ret].mean() - pct[~ret].mean())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--n-ref", type=int, default=3000)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    ensure_directories()
    R, raw, smi_col, dev, devcids, devset, par = setup(a.workers, a.quick)
    y = dev["label"].to_numpy().astype(int)
    conf = raw["out"].eq("active") & raw["r87"].eq("active") & ~raw["r82"].eq("active") & raw["r58"].notna()
    p = raw[conf].copy()
    p["std"] = [std(s) for s in p[smi_col]]
    p = p[p["std"].notna()].drop_duplicates("std")
    p["series"] = [bool(Chem.MolFromSmiles(s) is not None and Chem.MolFromSmiles(s).HasSubstructMatch(SERIES)) for s in p[smi_col]]
    p = p[~p["series"]].reset_index(drop=True)
    first_row = {}
    for i, s in enumerate(dev["smiles_std"]):
        if isinstance(s, str) and s not in first_row:
            first_row[s] = i
    p["dev_row"] = [first_row.get(s, -1) for s in p["std"]]
    p["is_dev"] = (p["dev_row"] >= 0) | p["cid"].isin(devcids)
    pdv = p[p["is_dev"] & (p["dev_row"] >= 0)].copy()
    pnd = p[~p["is_dev"]].copy()
    print(f"evaluated {len(p)}: DEV (with a dev row) {len(pdv)} (RETAINED {int((pdv['r58'] == 'active').sum())}), NON-DEV {len(pnd)} (RETAINED {int((pnd['r58'] == 'active').sum())}); dropped (dev cid but no dev row) {int((p['is_dev'] & (p['dev_row'] < 0)).sum())}")
    counts, desc = dev_features(dev, a.workers)
    keep = np.where((counts > 0).sum(axis=0) >= 10)[0]
    X = matrix(counts, desc, keep)
    gcol = [x for x in dev.columns if "cluster" in x.lower()]
    groups = pd.factorize(dev[gcol[0]])[0] if gcol else pd.factorize(dev["smiles_std"])[0]
    ug = np.unique(groups)
    rg = np.random.default_rng(SEED)
    gfold = dict(zip(rg.permutation(ug), np.arange(len(ug)) % 5))
    fo = np.array([gfold[v] for v in groups])
    oof = np.zeros(len(y))
    for f5 in range(5):
        te, tr = np.where(fo == f5)[0], np.where(fo != f5)[0]
        oof[te] = fit(X[tr], y[tr], par).predict_proba(X[te])[:, 1]
        print(f"  fold {f5} done", flush=True)
    c2 = fit(X, y, par)
    ref = reference(raw, smi_col, devset, a.n_ref)
    feats = lambda s: matrix(*compute_features(list(s), a.workers), keep)
    s_ref, s_nd = c2.predict_proba(feats(ref))[:, 1], c2.predict_proba(feats(pnd["std"]))[:, 1]
    pct_dev = pct_in(oof[y == 0])(oof[pdv["dev_row"].to_numpy()])
    pct_nd = pct_in(s_ref)(s_nd)
    allp = pd.concat([pdv.assign(pct=pct_dev, stratum="DEV"), pnd.assign(pct=pct_nd, stratum="NONDEV")]).reset_index(drop=True)
    ret = allp["r58"].eq("active").to_numpy()
    pct = allp["pct"].to_numpy()
    print(f"pooled: RETAINED {int(ret.sum())}, LOST {int((~ret).sum())}")
    if ret.sum() < 30:
        print("READING: CANNOT BE RESOLVED (fewer than 30 retained)")
        return
    g_all = gap(pct, ret)
    for st in ("DEV", "NONDEV"):
        m = (allp["stratum"] == st).to_numpy()
        print(f"  stratum {st}: RETAINED {int(ret[m].sum())}, LOST {int((~ret[m]).sum())}; mean percentile RETAINED {pct[m & ret].mean():.3f}, LOST {pct[m & ~ret].mean():.3f}; gap {gap(pct[m], ret[m]):+.3f}")
    lab, _ = butina(list(allp["std"]), 0.5)
    ucl = np.unique(lab)
    rng = np.random.default_rng(SEED)
    bs = []
    for _ in range(a.n_boot):
        idx = np.concatenate([np.where(lab == c)[0] for c in rng.choice(ucl, size=len(ucl), replace=True)])
        v = gap(pct, ret, idx)
        if not np.isnan(v):
            bs.append(v)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    print(f"POOLED GAP {g_all:+.3f} [{lo:+.3f}, {hi:+.3f}] ({len(bs)} usable resamples; Butina clusters {len(ucl)})")
    reading = "GAP-PRESENT" if (g_all <= -0.10 and hi < 0) else "NO GAP" if g_all >= -0.05 else "UNRESOLVED"
    print(f"READING (as declared): {reading}")
    allp.drop(columns=[smi_col]).to_csv(R / "e128c_scores.csv", index=False)
    (R / "e128c_result.json").write_text(json.dumps(dict(reading=reading, gap=g_all, lo=float(lo), hi=float(hi), n_ret=int(ret.sum()))))


if __name__ == "__main__":
    main()
