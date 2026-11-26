#!/usr/bin/env python
"""
E96: (A) does a potent-versus-weak CLASSIFIER, trained on exact AND censored ChEMBL values, rank potency better than the E94 lead PROPSTRUCT? (B) does PROPSTRUCT replicate on literature panels that did not pick it? Declared in docs/experiment_log.md BEFORE it is run.
Models: PROPSTRUCT (ridge on the 8 B0 properties, then ridge on Morgan counts for the residual), PROPCH (property stage alone), PAIR (pairwise logistic on within-assay differences), CLF (logistic on 3 x standardised properties + log1p Morgan counts; potent = at or above the assay median of exact pEC50; censored values contribute labels when the bound decides the side), CLF_EX (the same with exact values only), B0 and BAG8 (HTS-trained, existing pipeline).
Part A: the 12 E87 ChEMBL groups, leave-one-document-out (discovery data, not independent). Part B: panels Liu, ML213, Amato (gated) and Musella (reported separately), training on all ChEMBL after removing every document that contains a panel compound and every panel compound.
Usage: python scripts/potency_replication_eval.py [--workers 8] [--n-boot 5000] [--quick]
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.inchi import MolToInchiKey
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from analog_ranking_suite import EC50_LIKE, MIN_GROUP, MIN_GROUPS, MIN_RANGE, build_scorer, counts_fp, mean_boot, std_smiles, to_uM
from common import DIRS, ensure_directories
from gc_v2_decoys import props
from potency_graded_eval import parse_potency
from potency_options_eval import PAIR_C, PROP_ALPHA, RIDGE_ALPHA, pair_matrix
from transfer_chembl_test import SEED

RDLogger.DisableLog("rdApp.*")
CLF_C, PROP_W = 0.05, 3.0
PANELS = [("Liu 2019 EC2x", "e77a_liu_compounds.csv", "pot", True), ("ML213 2011", "e75b_ml213_compounds.csv", "pot", True),
          ("Amato 2011 EC50", "e77b_amato_compounds.csv", "pot", True), ("Musella 2022 slope", "e81_musella_compounds.csv", "slope", False)]
MODELS = ["PROPSTRUCT", "PROPCH", "PAIR", "CLF", "CLF_EX", "B0", "BAG8"]


def spear(y, p):
    return float(spearmanr(y, p)[0]) if np.std(p) > 0 and np.std(y) > 0 else 0.0


def load_all(R):
    """exact and censored EC50-like values per (document, assay, molecule)"""
    rows = []
    for cf in sorted(R.glob("e74b_cache_*.json")):
        rows += json.loads(cf.read_text())
    d = pd.DataFrame(rows)
    d = d[d["standard_type"].fillna("").str.upper().isin(EC50_LIKE) & d["standard_relation"].isin(["=", ">", "<", ">=", "<="])].copy()
    d["uM"] = [to_uM(v, u) for v, u in zip(d["standard_value"], d["standard_units"])]
    d = d[d["uM"] > 0].dropna(subset=["canonical_smiles", "assay_chembl_id", "document_chembl_id", "molecule_chembl_id"])
    d["p"] = 6 - np.log10(d["uM"])
    d["rel"] = d["standard_relation"].map({"=": "=", ">": ">", ">=": ">", "<": "<", "<=": "<"})
    d = d.sort_values("rel", key=lambda s: s.ne("="))                     # exact values first
    d = d.groupby(["document_chembl_id", "assay_chembl_id", "molecule_chembl_id"]).agg(smiles=("canonical_smiles", "first"), p=("p", "median"), rel=("rel", "first")).reset_index()
    d["std"] = [std_smiles(s) for s in d["smiles"]]
    d = d.dropna(subset=["std"]).reset_index(drop=True)
    d["ik"] = [MolToInchiKey(Chem.MolFromSmiles(s))[:14] for s in d["std"]]
    return d


def add_labels(d):
    """centred pEC50 (exact rows) and a potent(1)/weak(0)/unknown(nan) label for every row, relative to the assay median of exact values"""
    ex = d["rel"].eq("=")
    med = d[ex].groupby("assay_chembl_id")["p"].agg(["median", "size"])
    d = d.copy()
    d["med"] = d["assay_chembl_id"].map(med["median"])
    d["n_ex"] = d["assay_chembl_id"].map(med["size"]).fillna(0)
    d["centred"] = np.where(ex, d["p"] - d["med"], np.nan)
    lab = np.full(len(d), np.nan)
    ok = d["n_ex"] >= 3
    lab[(ex & ok).to_numpy()] = (d.loc[ex & ok, "p"] >= d.loc[ex & ok, "med"]).astype(float)
    g = d["rel"].eq(">") & ok            # pEC50 <= bound
    lab[(g & (d["p"] <= d["med"])).to_numpy()] = 0.0
    s = d["rel"].eq("<") & ok            # pEC50 >= bound
    lab[(s & (d["p"] >= d["med"])).to_numpy()] = 1.0
    d["label"] = lab
    return d


def fit_models(tr, Xc, Pp):
    """tr: training rows (with centred, label, assay); Xc: log1p counts; Pp: raw properties (same row order)"""
    ex = tr["rel"].eq("=").to_numpy()
    m = {}
    sc_ex = StandardScaler().fit(Pp[ex])
    Pt = sc_ex.transform(Pp[ex])
    y = tr.loc[ex, "centred"].to_numpy()
    prop = Ridge(alpha=PROP_ALPHA).fit(Pt, y)
    struct = Ridge(alpha=RIDGE_ALPHA).fit(Xc[ex], y - prop.predict(Pt))
    Xp, yp = pair_matrix(Xc[ex], y, tr.loc[ex, "assay_chembl_id"].to_numpy())
    pair = LogisticRegression(C=PAIR_C, fit_intercept=False, max_iter=500).fit(Xp, yp) if Xp is not None else None

    def clf(rows):
        lab = tr["label"].to_numpy()
        keep = rows & ~np.isnan(lab)
        if keep.sum() < 20 or len(np.unique(lab[keep])) < 2:
            return None
        sc = StandardScaler().fit(Pp[keep])
        X = np.hstack([PROP_W * sc.transform(Pp[keep]), Xc[keep]])
        mdl = LogisticRegression(C=CLF_C, class_weight="balanced", max_iter=3000).fit(X, lab[keep].astype(int))
        return sc, mdl

    c_all, c_ex = clf(np.ones(len(tr), bool)), clf(ex)
    info = {"n_exact": int(ex.sum()), "n_cens_labelled": int((~ex & ~np.isnan(tr["label"].to_numpy())).sum()), "n_label": int((~np.isnan(tr["label"].to_numpy())).sum())}

    def predict(Xe, Pe):
        o = {"PROPCH": prop.predict(sc_ex.transform(Pe)), "PROPSTRUCT": prop.predict(sc_ex.transform(Pe)) + struct.predict(Xe),
             "PAIR": Xe @ pair.coef_.ravel() if pair is not None else np.zeros(len(Xe))}
        for name, c in (("CLF", c_all), ("CLF_EX", c_ex)):
            o[name] = c[1].decision_function(np.hstack([PROP_W * c[0].transform(Pe), Xe])) if c is not None else np.zeros(len(Xe))
        return o
    return predict, info


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    ensure_directories()
    P_, R = DIRS["processed"], DIRS["reports"]
    rng = np.random.default_rng(SEED)
    scorer, devset = build_scorer(R, P_, a.workers, a.quick)

    d = add_labels(load_all(R))
    n_ex, n_c = int(d["rel"].eq("=").sum()), int((~d["rel"].eq("=")).sum())
    print(f"ChEMBL EC50-like rows: {n_ex} exact, {n_c} censored ('>' or '<'); labelled potent/weak: {int(d['label'].notna().sum())} (censored contributing: {int((~d['rel'].eq('=') & d['label'].notna()).sum())})")
    d["in_dev"] = d["std"].isin(devset)
    Xc_all = np.log1p(counts_fp(list(d["std"])))
    P_all = props(list(d["std"]))

    # ------------------------------------------------------------------ part A
    ex = d[d["rel"].eq("=")]
    cnt = ex.groupby("assay_chembl_id")["molecule_chembl_id"].nunique()
    ev = ex[~ex["in_dev"] & ex["assay_chembl_id"].map(cnt).ge(3)]
    g = ev.groupby("assay_chembl_id").agg(n=("p", "size"), rng=("p", lambda s: s.max() - s.min()), doc=("document_chembl_id", "first")).reset_index()
    g = g[(g["n"] >= MIN_GROUP) & (g["rng"] >= MIN_RANGE)]
    print(f"\n== A. leave-one-document-out on {len(g)} ChEMBL groups in {g['doc'].nunique()} documents (discovery data, not independent)")
    uniq = sorted(set(ev[ev["assay_chembl_id"].isin(g["assay_chembl_id"])]["std"]))
    S = scorer(uniq)
    sc = {k: dict(zip(uniq, v)) for k, v in S.items()}
    out = []
    for doc, gd in g.groupby("doc"):
        test_cmpd = set(d.loc[d["document_chembl_id"] == doc, "ik"])
        trm = ((d["document_chembl_id"] != doc) & (~d["ik"].isin(test_cmpd))).to_numpy()
        predict, info = fit_models(d[trm].reset_index(drop=True), Xc_all[trm], P_all[trm])
        for assay in gd["assay_chembl_id"]:
            e = ev[ev["assay_chembl_id"] == assay].drop_duplicates("std")
            sm = list(e["std"])
            pr = predict(np.log1p(counts_fp(sm)), props(sm))
            pr["B0"] = np.array([sc["B0"][s] for s in sm])
            pr["BAG8"] = np.array([sc["BAG8"][s] for s in sm])
            row = {"assay": assay, "doc": doc, "n": len(sm)}
            for m in MODELS:
                row[m] = spear(e["p"].to_numpy(), pr[m])
            out.append(row)
    res = pd.DataFrame(out)
    res.to_csv(R / "e96_groups.csv", index=False)
    print("   per-assay Spearman rho: assay n | " + " ".join(f"{m:>10s}" for m in MODELS))
    for _, r in res.iterrows():
        print(f"   {r['assay']} {int(r['n']):3d} | " + " ".join(f"{r[m]:+10.2f}" for m in MODELS))
    mean, ci, boots = mean_boot(res[MODELS].to_numpy(), a.n_boot, rng)
    ix = {m: i for i, m in enumerate(MODELS)}
    print(f"   equal-weight mean rho over {len(res)} groups (bootstrap over groups)")
    for m in MODELS:
        print(f"   {m:10s} {mean[ix[m]]:+.3f} [{ci[0][ix[m]]:+.3f}, {ci[1][ix[m]]:+.3f}]")
    dA = {}
    for x, y_ in (("CLF", "CLF_EX"), ("CLF", "PROPSTRUCT"), ("CLF_EX", "PROPSTRUCT"), ("PROPSTRUCT", "PROPCH")):
        diff = boots[:, ix[x]] - boots[:, ix[y_]]
        lo, hi = np.percentile(diff, [2.5, 97.5])
        dA[(x, y_)] = (mean[ix[x]] - mean[ix[y_]], lo, hi)
        print(f"   {x} - {y_}: {dA[(x, y_)][0]:+.3f} [{lo:+.3f}, {hi:+.3f}]")
    A1 = len(res) >= MIN_GROUPS and dA[("CLF", "CLF_EX")][0] >= 0.03
    A2 = len(res) >= MIN_GROUPS and dA[("CLF", "PROPSTRUCT")][0] >= 0.03 and dA[("CLF", "PROPSTRUCT")][1] > 0

    # ------------------------------------------------------------------ part B
    print("\n== B. literature panels (training: all ChEMBL minus panel compounds and minus every document containing one)")
    pan_rows, pan_data = [], []
    for name, f, kind, gated in PANELS:
        pdf = pd.read_csv(R / f)
        pdf["y"] = [parse_potency(t, kind) for t in pdf["value_printed"]]
        pdf["std"] = [std_smiles(x) for x in pdf["smiles"]]
        pdf = pdf.dropna(subset=["y", "std"]).drop_duplicates("std")
        pdf["ik"] = [MolToInchiKey(Chem.MolFromSmiles(s))[:14] for s in pdf["std"]]
        n0 = len(pdf)
        pdf = pdf[~pdf["std"].isin(devset)]
        pan_data.append((name, pdf, gated, n0))
    all_ik = set().union(*[set(p[1]["ik"]) for p in pan_data])
    bad_docs = set(d.loc[d["ik"].isin(all_ik), "document_chembl_id"])
    trm = (~d["document_chembl_id"].isin(bad_docs) & ~d["ik"].isin(all_ik)).to_numpy()
    print(f"   panel compounds {len(all_ik)}; ChEMBL documents containing a panel compound: {len(bad_docs)}; training rows kept {int(trm.sum())} of {len(d)}")
    predict, info = fit_models(d[trm].reset_index(drop=True), Xc_all[trm], P_all[trm])
    print(f"   training: {info['n_exact']} exact rows, {info['n_label']} labelled for the classifier ({info['n_cens_labelled']} from censored values)")
    allp = {m: [] for m in MODELS}
    allp_y = []
    for name, pdf, gated, n0 in pan_data:
        if len(pdf) < 6 or pdf["y"].nunique() < 4:
            print(f"   {name}: {len(pdf)} usable compounds ({n0} before the dev-overlap removal): skipped")
            continue
        sm = list(pdf["std"])
        pr = predict(np.log1p(counts_fp(sm)), props(sm))
        s2 = scorer(sm)
        pr["B0"], pr["BAG8"] = s2["B0"], s2["BAG8"]
        yv = pdf["y"].to_numpy(float)
        r = {"panel": name, "n": len(pdf), "gated": gated}
        for m in MODELS:
            r[m] = spear(yv, pr[m])
        hi = yv >= np.median(yv)
        r["CLF_AUC"] = float(roc_auc_score(hi, pr["CLF"])) if 0 < hi.sum() < len(hi) else np.nan
        pan_rows.append(r)
        print(f"   {name:20s} n {len(pdf):3d} {'(gated)' if gated else '(reported separately)'} | " + " ".join(f"{m} {r[m]:+.2f}" for m in MODELS) + f" | CLF potent-vs-weak AUC {r['CLF_AUC']:.2f}")
    P = pd.DataFrame(pan_rows)
    P.to_csv(R / "e96_panels.csv", index=False)
    G = P[P["gated"]]
    B1 = B2 = False
    if len(G) == 3:
        mg = {m: float(G[m].mean()) for m in MODELS}
        print("   mean rho over the three gated panels: " + ", ".join(f"{m} {mg[m]:+.3f}" for m in MODELS))
        wins = int(((G["PROPSTRUCT"] >= G["PROPCH"]) & (G["PROPSTRUCT"] >= G["B0"])).sum())
        B1 = mg["PROPSTRUCT"] >= 0.30 and wins >= 2 and mg["PROPSTRUCT"] >= max(mg["PROPCH"], mg["B0"])
        B2 = mg["CLF"] >= mg["PROPSTRUCT"] + 0.03
        print(f"   PROPSTRUCT >= both PROPCH and B0 in {wins} of 3 panels")
    # ------------------------------------------------------------------ readings
    print("\n== PRE-DECLARED READINGS (E96), descriptive; nothing adopted ==")
    print(f"   A1 censored values help the classifier (CLF - CLF_EX >= +0.03 on the 12 groups): {A1}  ({dA[('CLF', 'CLF_EX')][0]:+.3f})")
    print(f"   A2 the classifier beats PROPSTRUCT on the 12 groups (>= +0.03, lower bound > 0): {A2}  ({dA[('CLF', 'PROPSTRUCT')][0]:+.3f})")
    print(f"   B1 PROPSTRUCT replicates (mean rho >= 0.30 on the three gated panels, >= PROPCH and >= B0 in at least 2 of 3 panels and on average): {B1}")
    print(f"   B2 the classifier beats PROPSTRUCT on the gated panels (mean rho >= +0.03): {B2}")


if __name__ == "__main__":
    main()
