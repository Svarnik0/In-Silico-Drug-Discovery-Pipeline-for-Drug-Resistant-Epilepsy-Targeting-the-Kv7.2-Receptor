#!/usr/bin/env python
"""
E121 (declared in docs/experiment_log.md BEFORE it is run): do the HTS models over-score reactive sulfonylpyrimidines that are Kv7.2-INACTIVE, and if so, do those compounds work as hard negatives?
Groups (AID 2239): ACT = the 44 non-series 2-sulfonylpyrimidines of E119 (reports/e119_compounds.csv, X = SULF); OTH = the 5-Cl-2-sulfonylpyrimidine-4-carboxamides with a non-thiadiazole amide (the 40 of E80, all but 2 Kv7.2-inactive; the 2 actives are kept out of the negatives). Compounds in the dev HTS are removed (the models were trained on them).
Reference: 3,000 random primary-inactive AID-2239 compounds that are not in the dev HTS and not 2-X-pyrimidines (seed 2026). Score = BAG8 (8 bagged C2 models, default recipe) and C2 logit, fitted on the dev HTS only; percentile of each compound within the reference.
PART 1 (always): per group n, median percentile, share in the reference top 10 % and top 5 %. Reading O1 on ACT + OTH (non-dev, >= 15 compounds, BAG8): OVER-SCORED if median percentile >= 0.90; NOT OVER-SCORED if <= 0.75; MILD otherwise.
PART 2 (only if the BAG8 median percentile >= 0.80): hard-negative test with C2. The evaluated compounds are split in two folds by Butina 0.50 clusters; for each fold C2 is refitted on dev + the OTHER fold's compounds as extra negatives and the held fold is re-scored against the reference (re-scored with the same refitted model). H1: median paired percentile drop >= 0.15. H2: dev out-of-fold AUC (5 random group-fold assignments, extra negatives always in training) falls by <= 0.01. ADOPT as hard negatives only if H1 and H2.
Usage: python scripts\\e121_reactive_negatives.py [--workers 8] [--n-ref 3000] [--quick]
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from sklearn.metrics import roc_auc_score

from bagged_c2 import bag_logit, fit_bag
from chem_utils import standardize
from chembl_variant_eval import vstack
from common import DIRS, ensure_directories
from company_eval import butina
from pubchem_kcnq2_fetch import outcome, table
from train_hts_models import compute_features
from transfer_chembl_test import SEED, dev_features, fit, matrix

RDLogger.DisableLog("rdApp.*")
SERIES = Chem.MolFromSmarts("O=C([NX3])c1nc([SX4](=O)(=O)[#6])ncc1Cl")
TDA = Chem.MolFromSmarts("C(=O)[NH]c1nncs1")
PYR = Chem.MolFromSmarts("[#6,#7,#8,#9,#16,#17]c1ncccn1")
CF3FAM = Chem.MolFromSmarts("FC(F)(F)c1cc(-[#6;a])nc(n1)S(=O)(=O)[#6]")
lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))


def pct_in(ref):
    s = np.sort(ref)
    return lambda v: (np.searchsorted(s, v, "left") + np.searchsorted(s, v, "right")) / (2.0 * len(s))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--n-ref", type=int, default=3000)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--force-part2", action="store_true", help="smoke test only: runs part 2 whatever part 1 says (not a declared run)")
    a = ap.parse_args()
    ensure_directories()
    R, P = DIRS["reports"], DIRS["processed"]
    ext = R.parent / "data" / "external" / "pubchem"
    rng = np.random.default_rng(SEED)
    par = dict(json.loads((R / "hts_final_candidate.json").read_text())["params"])
    if a.quick:
        par["iters"] = min(par["iters"], 30)
    raw = table(2239, ext)
    raw["out"] = outcome(raw)
    raw["cid"] = pd.to_numeric(raw["PUBCHEM_CID"], errors="coerce")
    raw = raw.dropna(subset=["cid"]).drop_duplicates("cid")
    raw["cid"] = raw["cid"].astype(int)
    smi_col = [c for c in raw.columns if "SMILES" in c.upper()][0]
    info = raw.set_index("cid")[[smi_col, "out"]]
    sp = pd.read_csv(P / "hts_split.csv")
    dev = sp[sp["split"] == "dev"].reset_index(drop=True)
    y = dev["label"].to_numpy().astype(int)
    devset = set(dev["smiles_std"].dropna())

    def std(s):
        m = standardize(s) if isinstance(s, str) else None
        return Chem.MolToSmiles(m) if m is not None else None

    # ---- groups ----
    act_cids = pd.read_csv(R / "e119_compounds.csv").query("X == 'SULF'")["cid"].astype(int).tolist()
    rows = []
    for cid in act_cids:
        rows.append((cid, "ACT", info.loc[cid, smi_col], info.loc[cid, "out"]))
    for cid, s, o in zip(raw["cid"], raw[smi_col], raw["out"]):
        if isinstance(s, str) and "S" in s:
            m = Chem.MolFromSmiles(s)
            if m is not None and m.HasSubstructMatch(SERIES) and not m.HasSubstructMatch(TDA):
                rows.append((cid, "OTH", s, o))
    g = pd.DataFrame(rows, columns=["cid", "group", "smiles", "out"])
    g["std"] = [std(s) for s in g["smiles"]]
    g = g[g["std"].notna()].reset_index(drop=True)
    g["in_dev"] = g["std"].isin(devset)
    g["fam"] = ["CF3-aryl" if (Chem.MolFromSmiles(s) is not None and Chem.MolFromSmiles(s).HasSubstructMatch(CF3FAM)) else "other" for s in g["smiles"]]
    print("groups before dev removal:", g["group"].value_counts().to_dict(), "| in dev:", g.groupby("group")["in_dev"].sum().to_dict())
    n_active = int((g["out"] == "active").sum())
    g = g[(~g["in_dev"]) & (g["out"] != "active")].reset_index(drop=True)
    print(f"after removing dev compounds and the {n_active} Kv7.2-active ones: {g['group'].value_counts().to_dict()}")
    # reference
    inact = raw[raw["out"] == "inactive"].sample(n=min(40000, int((raw["out"] == "inactive").sum())), random_state=SEED)
    ref = []
    for s in inact[smi_col]:
        m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
        if m is None or m.HasSubstructMatch(PYR):
            continue
        t = std(s)
        if t is not None and t not in devset:
            ref.append(t)
        if len(ref) >= a.n_ref:
            break
    print(f"reference compounds: {len(ref)}")
    # ---- models ----
    counts, desc = dev_features(dev, a.workers)
    keep = np.where((counts > 0).sum(axis=0) >= 10)[0]
    X = matrix(counts, desc, keep)
    feats = lambda smi: matrix(*compute_features(list(smi), a.workers), keep)
    Xg, Xr = feats(g["std"]), feats(ref)
    c2 = fit(X, y, par)
    bag = fit_bag(X, y, par, n=3 if a.quick else 8)
    sB_ref, sB_g = bag_logit(bag, Xr), bag_logit(bag, Xg)
    sC_ref, sC_g = lg(c2.predict_proba(Xr)[:, 1]), lg(c2.predict_proba(Xg)[:, 1])
    pB, pC = pct_in(sB_ref)(sB_g), pct_in(sC_ref)(sC_g)
    g["pct_BAG8"], g["pct_C2"] = pB, pC
    g.drop(columns=["smiles"]).to_csv(R / "e121_scores.csv", index=False)
    print("\n== PART 1: percentile within the reference (1.0 = scored above every reference compound)")
    for lab, m in (("ACT", g["group"] == "ACT"), ("OTH", g["group"] == "OTH"), ("ACT, CF3-aryl family", (g["group"] == "ACT") & (g["fam"] == "CF3-aryl")), ("ACT + OTH", np.ones(len(g), bool))):
        m = np.asarray(m)
        if m.sum():
            print(f"  {lab:22s} n={int(m.sum()):3d}  BAG8 median {np.median(pB[m]):.3f}  C2 median {np.median(pC[m]):.3f}  share >= 0.90: {np.mean(pB[m] >= 0.90):.2f}  share >= 0.95: {np.mean(pB[m] >= 0.95):.2f}")
    if len(g) < 15:
        print("fewer than 15 evaluable compounds: O1 CANNOT BE RESOLVED")
        return
    med = float(np.median(pB))
    o1 = "OVER-SCORED" if med >= 0.90 else "NOT OVER-SCORED" if med <= 0.75 else "MILD"
    print(f"O1 (BAG8 median percentile of ACT + OTH = {med:.3f}): {o1}")
    res = {"O1": o1, "median_pct_BAG8": med}
    if med < 0.80 and not a.force_part2:
        print("PART 2 not run (median percentile < 0.80): nothing to correct.")
        (R / "e121_result.json").write_text(json.dumps(res, indent=1))
        return
    # ---- PART 2 ----
    print("\n== PART 2: hard-negative test (C2)")
    lab, _ = butina(list(g["std"]), 0.5)
    order = sorted(np.unique(lab), key=lambda c: -np.sum(lab == c))
    fold = np.zeros(len(g), int)
    load = [0, 0]
    for c in order:
        k = int(np.argmin(load))
        fold[lab == c] = k
        load[k] += int(np.sum(lab == c))
    print(f"clusters {len(order)}; fold sizes {load}")
    drops = np.full(len(g), np.nan)
    for k in (0, 1):
        tr, te = np.where(fold != k)[0], np.where(fold == k)[0]
        if len(tr) == 0 or len(te) == 0:
            continue
        Xa = vstack(X, Xg[tr])
        ya = np.r_[y, np.zeros(len(tr), int)]
        m2 = fit(Xa, ya, par)
        pnew = pct_in(lg(m2.predict_proba(Xr)[:, 1]))(lg(m2.predict_proba(Xg[te])[:, 1]))
        drops[te] = pC[te] - pnew
    dm = float(np.nanmedian(drops))
    h1 = dm >= 0.15
    print(f"H1 median paired percentile drop of held-out compounds (C2): {dm:+.3f} (needs >= 0.15): {'MET' if h1 else 'NOT MET'}")
    gcol = [x for x in dev.columns if "cluster" in x.lower()]
    groups = pd.factorize(dev[gcol[0]])[0] if gcol else pd.factorize(dev["smiles_std"])[0]
    ug = np.unique(groups)
    costs = []
    Xa = vstack(X, Xg)
    for sd_ in range(5):
        rg = np.random.default_rng(SEED + 13 * sd_)
        gfold = dict(zip(rg.permutation(ug), np.arange(len(ug)) % 5))
        fo = np.array([gfold[v] for v in groups])
        o0, o1_ = np.zeros(len(y)), np.zeros(len(y))
        for f5 in range(5):
            te, tr = np.where(fo == f5)[0], np.where(fo != f5)[0]
            o0[te] = fit(X[tr], y[tr], par).predict_proba(X[te])[:, 1]
            idx = np.r_[tr, len(y) + np.arange(len(g))]
            o1_[te] = fit(Xa[idx], np.r_[y, np.zeros(len(g), int)][idx], par).predict_proba(X[te])[:, 1]
        costs.append(roc_auc_score(y, o0) - roc_auc_score(y, o1_))
        print(f"  assignment {sd_}: dev OOF AUC cost {costs[-1]:+.4f}")
    cm = float(np.mean(costs))
    h2 = cm <= 0.01
    print(f"H2 mean dev OOF AUC cost {cm:+.4f} (needs <= 0.01): {'MET' if h2 else 'NOT MET'}")
    print("DECISION (as declared): " + ("ADOPT these compounds as extra negatives in the final training set (HTS inactives: within the frozen roles)" if h1 and h2 else "not adopted"))
    res.update({"H1": bool(h1), "H2": bool(h2), "drop": dm, "cost": cm})
    (R / "e121_result.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
