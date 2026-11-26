#!/usr/bin/env python
"""
E91: (B) member-by-member reconciliation of the E80 sulfonylpyrimidine series with the E78 group labels and the counter-screens (AID 2282 parental, 2283 KCNQ1, 2558 W236L patch clamp);
     (C) does the dev-trained BAG8 (and C2, B0, NN) prefer parental-cell artefacts (H_art) or confirmed clean openers (P)? Declared in docs/experiment_log.md BEFORE it is run.
Reads only existing files: reports/e80_sulfonylpyrimidine_table.csv, reports/e78_pubchem_groups.csv, reports/e78_scores.csv, data/external/pubchem/AID_2287/2282/2283/2558. Trains nothing.
Usage: python scripts/artefact_recon_eval.py [--n-boot 5000]
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from scipy.stats import fisher_exact
from sklearn.metrics import roc_auc_score

from artefact_rules_eval import SEED, butina_labels
from common import DIRS, ensure_directories
from pubchem_kcnq2_fetch import per_cid, table

RDLogger.DisableLog("rdApp.*")
MODELS = ["BAG8", "C2", "B0", "NN"]


def label_of(c, o2239, o87, o82, o83, o58):
    """the E78 group rule, applied to one compound, with 'untested' kept distinct from 'inactive'"""
    if o2239.get(c) != "active":
        return "not primary active"
    if o82.get(c) == "active":
        return "H_art (parental-active)"
    if c not in o87.index:
        return "never retested"
    if o87.get(c) == "inactive":
        return "H_unc (failed retest)"
    if o87.get(c) == "active":
        if o83.get(c) == "active" or o58.get(c) == "active":
            return "H_sel (KCNQ1- or W236L-active)"
        return "P (confirmed clean)"
    return "inconclusive retest"


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - h) / d, (c + h) / d)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-boot", type=int, default=5000)
    a = ap.parse_args()
    ensure_directories()
    R = DIRS["reports"]
    ext = R.parent / "data" / "external" / "pubchem"

    # ------------------------------------------------------------------ B
    print("== B: E80 sulfonylpyrimidine series, member by member")
    d = pd.read_csv(R / "e80_sulfonylpyrimidine_table.csv")
    ser = d[(d["x"] == "sulfone") & d["tda"].astype(bool)].copy()
    print(f"series (sulfone + thiadiazole amide, any 5-substituent): {len(ser)} members; with 5-Cl: {int(ser['c5cl'].astype(bool).sum())}; primary active {int(ser['active'].astype(bool).sum())}")
    o2239 = per_cid(table(2239, ext))
    o87, o82, o83, o58 = (per_cid(table(x, ext)) for x in (2287, 2282, 2283, 2558))
    ser["status"] = [label_of(c, o2239, o87, o82, o83, o58) for c in ser["cid"]]
    ser["t2282"] = ser["cid"].map(lambda c: o82.get(c, "untested"))
    ser["r2283"] = ser["cid"].map(lambda c: o83.get(c, "untested"))
    ser["r2558"] = ser["cid"].map(lambda c: o58.get(c, "untested"))
    ser["r2287"] = ser["cid"].map(lambda c: o87.get(c, "untested"))
    print("\nstatus (E78 rule, applied to each member):")
    for k, v in ser["status"].value_counts().items():
        print(f"   {k:34s} {v}")
    print("\nmember table: 2287 / 2282 / 2283 / 2558 outcome, status, in dev, SMILES")
    for _, r in ser.sort_values("status").iterrows():
        print(f"   {r['r2287']:9s} {r['t2282']:9s} {r['r2283']:9s} {r['r2558']:9s} {r['status']:32s} dev={int(bool(r['in_dev']))}  {r['smiles']}")
    clean_82 = ser[ser["t2282"] != "active"]
    n12 = len(clean_82)
    nP = int((clean_82["status"] == "P (confirmed clean)").sum())
    nS = int((clean_82["status"] == "H_sel (KCNQ1- or W236L-active)").sum())
    k1 = int((clean_82["r2283"] == "active").sum())
    k2 = int((clean_82["r2558"] == "active").sum())
    print(f"\nmembers not active in AID 2282 (the E80 'parental-clean' set): {n12}; of them P {nP}, H_sel {nS} (KCNQ1-active {k1}, W236L-patch-active {k2}), other {n12 - nP - nS}")
    # artefact rate among retested hits: series vs all other primary actives retested in 2282
    pa = set(o2239[o2239 == "active"].index)
    tested82 = pa & set(o82.index)
    art_all = {c for c in tested82 if o82.get(c) == "active"}
    sc = set(ser["cid"])
    s_t = len(sc & tested82)
    s_a = len(sc & art_all)
    o_t = len(tested82 - sc)
    o_a = len(art_all - sc)
    orr, p = fisher_exact([[s_a, s_t - s_a], [o_a, o_t - o_a]])
    lo, hi = wilson(s_a, s_t)
    print(f"parental-active among primary actives retested in 2282: series {s_a}/{s_t} ({100 * s_a / max(s_t, 1):.0f} %, Wilson 95 % [{100 * lo:.0f}, {100 * hi:.0f}]), all others {o_a}/{o_t} ({100 * o_a / max(o_t, 1):.0f} %); Fisher OR {orr:.2f}, p {p:.3g}")
    ser.drop(columns=[c for c in ser.columns if c == "mol"]).to_csv(R / "e91_series_members.csv", index=False)

    # ------------------------------------------------------------------ C
    print("\n== C: does the dev-trained model prefer artefacts (H_art) or confirmed clean openers (P)?")
    s = pd.read_csv(R / "e78_scores.csv")
    s = s[s["group"].isin(["P", "H_art", "R"])].reset_index(drop=True)
    print("non-dev compounds scored (E78, per-group cap as used there):", s["group"].value_counts().to_dict())
    mols = [Chem.MolFromSmiles(x) for x in s["smi"]]
    keep = np.array([m is not None for m in mols])
    s = s[keep].reset_index(drop=True)
    mols = [m for m in mols if m is not None]
    lab = butina_labels(mols)
    rng = np.random.default_rng(SEED)
    grp = s["group"].to_numpy()
    cl = np.unique(lab)
    mem = {c: np.where(lab == c)[0] for c in cl}

    def au(g1, g0, m, ix):
        sel = ix[np.isin(grp[ix], [g1, g0])]
        y = (grp[sel] == g1).astype(int)
        return roc_auc_score(y, s.loc[sel, m].to_numpy()) if 0 < y.sum() < len(y) else np.nan

    allix = np.arange(len(s))
    tests = [("P vs H_art  (P as positive)", "P", "H_art"), ("P vs R", "P", "R"), ("H_art vs R", "H_art", "R")]
    pt = {(t[0], m): au(t[1], t[2], m, allix) for t in tests for m in MODELS}
    boots = {k: [] for k in pt}
    dboot = {m: [] for m in MODELS}
    for _ in range(a.n_boot):
        ix = np.concatenate([mem[c] for c in rng.choice(cl, len(cl))])
        v = {(t[0], m): au(t[1], t[2], m, ix) for t in tests for m in MODELS}
        for k, x in v.items():
            boots[k].append(x)
        for m in MODELS:
            dboot[m].append(v[("P vs R", m)] - v[("H_art vs R", m)])
    print("   (cluster bootstrap, Butina 0.50)")
    res = {}
    for t, _, _ in tests:
        for m in MODELS:
            b = np.nanpercentile(boots[(t, m)], [2.5, 97.5])
            res[(t, m)] = (pt[(t, m)], b[0], b[1])
            print(f"   {t:28s} {m:5s} AUC {pt[(t, m)]:.3f} [{b[0]:.3f}, {b[1]:.3f}]")
    print("   difference in AUC, (P vs R) - (H_art vs R): does the model rank clean openers above random inactives more than it ranks artefacts?")
    for m in MODELS:
        b = np.nanpercentile(dboot[m], [2.5, 97.5])
        print(f"   {m:5s} {pt[('P vs R', m)] - pt[('H_art vs R', m)]:+.3f} [{b[0]:+.3f}, {b[1]:+.3f}]")
    med = s.groupby("group")[MODELS].median().round(2)
    print("   medians per group:\n" + med.to_string())

    c = res[("P vs H_art  (P as positive)", "BAG8")]
    if c[1] > 0.5 and c[0] >= 0.55:
        v = "prefers clean openers"
    elif c[2] < 0.5 and c[0] <= 0.45:
        v = "prefers artefacts"
    else:
        v = "does not separate clean openers from artefacts"
    bd = np.nanpercentile(dboot["BAG8"], [2.5, 97.5])
    print("\n== PRE-DECLARED READINGS (E91), descriptive; nothing adopted ==")
    print(f"   B1 at least 8 of the not-parental-active members are group P (shortlist stands): {nP >= 8}  (P {nP} of {n12})")
    print(f"   B2 the series is more often parental-active than other retested hits, Fisher p < 0.05: {p < 0.05 and orr > 1}  (OR {orr:.2f}, p {p:.3g})")
    print(f"   C1 BAG8, P vs H_art: {v} (AUC {c[0]:.3f} [{c[1]:.3f}, {c[2]:.3f}])")
    print(f"   C2 BAG8 ranks artefacts like clean openers (the (P vs R) - (H_art vs R) interval includes 0): {bd[0] <= 0 <= bd[1]}")


if __name__ == "__main__":
    main()
