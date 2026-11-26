#!/usr/bin/env python
"""
E133 (declared in docs/experiment_log.md BEFORE it is run): structure-level overlap audit. After E110 (29 training structures found in a test set because training was defined by CID and testing by SMILES) every train/test pair needs an overlap count by InChIKey connectivity block. This audit covers two open items. No model is trained.
PART A (do 'non-dev' evaluation compounds appear in BAG8's training data?): dev keys = InChIKey first block (14 characters) of every dev row of hts_split.csv (smiles_std). Checked against (i) every row of reports/e78_scores.csv by group (P, H_art, R and any other group), (ii) the NON-DEV stratum of reports/e128c_scores.csv, (iii) the in_train rows of reports/e110_overlap_table.csv (the 29 structures of E110).
PART B (E79 split): the E79 training table is rebuilt exactly as artefact_filter_eval.py builds it (e78_pubchem_groups.csv, P and H_art, standardised, duplicates and conflicting structures removed, Butina clusters as in E79). Count (i) InChIKey blocks shared by two or more rows that sit in DIFFERENT Butina clusters (folds are cluster-grouped, so these can fall in train and test together), (ii) InChIKey blocks that carry both labels under different SMILES, (iii) E78 'R' rows whose block is in the E79 training table.
GATES (fixed now). A: MATERIAL if, in any one checked set (the E78 groups P, H_art, R taken separately, or the E128c NON-DEV stratum), at least 5 rows AND at least 3 % of its rows share a block with dev; otherwise CLEAN. If MATERIAL, the affected figures are restated without those rows: BAG8 AUC P vs R and P vs H_art on e78_scores (a shift of at least 0.015 counts as 'restated'), and the E128c pooled gap with its cluster bootstrap (Butina 0.50, 2,000 resamples). B: SPLIT LEAK if (i) is at least 5 blocks, or (iii) is at least 5 rows; otherwise SPLIT CLEAN. A SPLIT LEAK does not change any E79 reading here; it calls for a rerun of E79 with block-grouped folds, which would be declared separately.
Predictions: A MATERIAL ~25 % (the E78 split was by SMILES, so salt or stereo variants of dev structures can slip through); B SPLIT LEAK ~15 %.
Usage: python scripts\\e133_overlap_audit.py [--workers 8] [--n-boot 2000]
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.inchi import MolToInchiKey
from sklearn.metrics import roc_auc_score

from chem_utils import standardize
from common import DIRS, ensure_directories
from company_eval import butina

RDLogger.DisableLog("rdApp.*")
SEED = 2026
MIN_ROWS, MIN_SHARE, SHIFT = 5, 0.03, 0.015


def key14(smi):
    if not isinstance(smi, str):
        return None
    m = standardize(smi)
    if m is None:
        m = Chem.MolFromSmiles(smi)
    if m is None:
        return None
    try:
        return MolToInchiKey(m)[:14]
    except Exception:
        return None


def std(s):
    m = standardize(s)
    return Chem.MolToSmiles(m) if m is not None else None


def auc(y, s):
    return float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else float("nan")


def gap(pct, ret, idx=None):
    if idx is not None:
        pct, ret = pct[idx], ret[idx]
    if ret.sum() < 2 or (~ret).sum() < 2:
        return np.nan
    return float(pct[ret].mean() - pct[~ret].mean())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--n-boot", type=int, default=2000)
    a = ap.parse_args()
    ensure_directories()
    P_, R = DIRS["processed"], DIRS["reports"]
    sp = pd.read_csv(P_ / "hts_split.csv")
    devsmi = sp.loc[sp["split"] == "dev", "smiles_std"].dropna().unique()
    devkeys = {k for k in (key14(s) for s in devsmi) if k}
    print(f"dev structures {len(devsmi)}; distinct dev InChIKey blocks {len(devkeys)}")

    # ---------------- PART A
    print("\n=========== PART A: evaluation compounds that share a block with the dev training data ===========")
    s78 = pd.read_csv(R / "e78_scores.csv")
    s78["key"] = [key14(x) for x in s78["smi"]]
    s78["in_dev"] = s78["key"].isin(devkeys)
    material = False
    for g_, d in s78.groupby("group"):
        n, k = len(d), int(d["in_dev"].sum())
        flag = k >= MIN_ROWS and k / n >= MIN_SHARE
        if g_ in ("P", "H_art", "R"):
            material |= flag
        print(f"   e78_scores group {g_:6s}: {k:4d} of {n:6d} rows share a block with dev ({100 * k / n:.1f} %)" + ("   <-- MATERIAL" if flag else ""))
    e128 = pd.read_csv(R / "e128c_scores.csv")
    e128["key"] = [key14(x) for x in e128["std"]]
    e128["in_dev"] = e128["key"].isin(devkeys)
    nd = e128[e128["stratum"] == "NONDEV"]
    k, n = int(nd["in_dev"].sum()), len(nd)
    flag128 = k >= MIN_ROWS and k / n >= MIN_SHARE
    material |= flag128
    print(f"   E128c NON-DEV stratum  : {k:4d} of {n:6d} rows share a block with dev ({100 * k / n:.1f} %)" + ("   <-- MATERIAL" if flag128 else ""))
    try:
        e110 = pd.read_csv(R / "e110_overlap_table.csv")
        t = e110[e110["in_train"]]
        kk = [key for key in t["key"] if key in devkeys]
        print(f"   E110 overlap structures: {len(t)} rows in the artefact-model training set; of these {len(kk)} share a block with the dev HTS (BAG8 training)")
    except Exception as e:
        print("   E110 table not read:", e)
    print(f"   PART A READING (as declared): {'MATERIAL' if material else 'CLEAN'}")
    out = {"A": "MATERIAL" if material else "CLEAN"}
    if material:
        print("   restated figures without the overlapping rows:")
        for pos, neg in (("P", "R"), ("P", "H_art")):
            x = s78[s78["group"].isin([pos, neg])]
            y = (x["group"] == pos).to_numpy().astype(int)
            full = auc(y, x["BAG8"].to_numpy(float))
            xr = x[~x["in_dev"]]
            yr = (xr["group"] == pos).to_numpy().astype(int)
            red = auc(yr, xr["BAG8"].to_numpy(float))
            print(f"      BAG8 AUC {pos} vs {neg}: all rows {full:.3f}; without overlap {red:.3f} (n {len(xr)}); shift {red - full:+.3f}" + ("  -> restated" if abs(red - full) >= SHIFT else ""))
        keep = ~((e128["stratum"] == "NONDEV") & e128["in_dev"])
        d = e128[keep].reset_index(drop=True)
        ret, pct = d["r58"].eq("active").to_numpy(), d["pct"].to_numpy(float)
        g_all = gap(pct, ret)
        lab, _ = butina(list(d["std"]), 0.5)
        ucl = np.unique(lab)
        rng = np.random.default_rng(SEED)
        bs = []
        for _ in range(a.n_boot):
            idx = np.concatenate([np.where(lab == c)[0] for c in rng.choice(ucl, size=len(ucl), replace=True)])
            v = gap(pct, ret, idx)
            if not np.isnan(v):
                bs.append(v)
        lo, hi = np.percentile(bs, [2.5, 97.5])
        print(f"      E128c pooled gap without overlap: {g_all:+.3f} [{lo:+.3f}, {hi:+.3f}] (retained {int(ret.sum())}, lost {int((~ret).sum())}); originally -0.091 [-0.183, -0.011]")
        out["e128c_gap"] = [g_all, float(lo), float(hi)]

    # ---------------- PART B
    print("\n=========== PART B: E79 training-table split ===========")
    g = pd.read_csv(R / "e78_pubchem_groups.csv")
    g["smi"] = [std(s) for s in g["smiles"]]
    g = g.dropna(subset=["smi"])
    T = g[g["group"].isin(["P", "H_art"])].drop_duplicates(["group", "smi"])
    both = set(T[T["group"] == "P"]["smi"]) & set(T[T["group"] == "H_art"]["smi"])
    T = T[~T["smi"].isin(both)].reset_index(drop=True)
    lab, _ = butina(list(T["smi"]))
    T["lab"] = lab
    T["key"] = [key14(s) for s in T["smi"]]
    T = T[T["key"].notna()]
    span = conflict = 0
    for k, d in T.groupby("key"):
        if len(d) < 2:
            continue
        if d["lab"].nunique() > 1:
            span += 1
        if d["group"].nunique() > 1:
            conflict += 1
    rkeys = set(s78.loc[s78["group"] == "R", "key"].dropna())
    rin = int(s78[(s78["group"] == "R") & s78["key"].isin(set(T["key"]))].shape[0])
    print(f"   E79 table: {len(T)} rows, {T['lab'].nunique()} clusters")
    print(f"   (i) blocks shared by >= 2 rows in DIFFERENT clusters: {span}")
    print(f"   (ii) blocks carrying both labels under different SMILES: {conflict}")
    print(f"   (iii) E78 R rows whose block is in the E79 training table: {rin}")
    leak = span >= 5 or rin >= 5
    print(f"   PART B READING (as declared): {'SPLIT LEAK' if leak else 'SPLIT CLEAN'}")
    out["B"] = "SPLIT LEAK" if leak else "SPLIT CLEAN"
    out["B_counts"] = [span, conflict, rin]
    (R / "e133_result.json").write_text(json.dumps(out, default=float))


if __name__ == "__main__":
    main()
