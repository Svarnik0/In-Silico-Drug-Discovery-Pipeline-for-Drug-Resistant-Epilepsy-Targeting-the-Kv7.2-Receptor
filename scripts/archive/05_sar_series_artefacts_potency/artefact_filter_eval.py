#!/usr/bin/env python
"""
E79: artefact filter trained on the KCNQ2 screen's counter-screen labels (P real vs H_art parental-cell artefacts). Declared in docs/experiment_log.md BEFORE any artefact model was trained.
Inputs: reports/e78_pubchem_groups.csv (E78 fetch), reports/e78_scores.csv (E78 scores with BAG8 for the non-dev compounds), reports/hts_split.csv, the literature panels (reports/e75*.csv, e77*.csv), reports/bindingdb_candidates.csv.
Gates: G1 OOF AUC >= 0.75 (lower > 0.65) and >= B0, NN by 0.05; G2 combined z(BAG8)+z(M1) beats BAG8 on P vs H_art by 0.05 without losing > 0.03 on P vs R (non-dev set); G3 <= 25 % of known med-chem openers below the 10th percentile of OOF scores of P.
Usage: python scripts/artefact_filter_eval.py [--workers 8] [--n-boot 5000] [--quick]
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from chem_utils import standardize
from common import DIRS, ensure_directories
from company_eval import butina
from gc_v2_decoys import props
from icagen_eval import MG, PASSED, col
from train_hts_models import compute_features
from transfer_chembl_test import SEED, fit, matrix

RDLogger.DisableLog("rdApp.*")
SEEDS = [2026, 2027, 2028]


def std(s):
    m = standardize(s)
    return Chem.MolToSmiles(m) if m is not None else None


def boot_auc(y, s, lab, n, rng):
    ids = np.unique(lab)
    mem = {c: np.where(lab == c)[0] for c in ids}
    out = []
    for _ in range(n):
        ix = np.concatenate([mem[c] for c in rng.choice(ids, len(ids))])
        if y[ix].sum() in (0, len(ix)):
            continue
        out.append(roc_auc_score(y[ix], s[ix]))
    return tuple(np.percentile(out, [2.5, 97.5]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    ensure_directories()
    P_, R = DIRS["processed"], DIRS["reports"]
    par = dict(json.loads((R / "hts_final_candidate.json").read_text())["params"])
    if a.quick:
        par["iters"] = min(par["iters"], 30)
    g = pd.read_csv(R / "e78_pubchem_groups.csv")
    g["smi"] = [std(s) for s in g["smiles"]]
    g = g.dropna(subset=["smi"])
    sp = pd.read_csv(P_ / "hts_split.csv")
    devset = set(sp.loc[sp["split"] == "dev", "smiles_std"].dropna())
    T = g[g["group"].isin(["P", "H_art"])].drop_duplicates(["group", "smi"])
    both = set(T[T["group"] == "P"]["smi"]) & set(T[T["group"] == "H_art"]["smi"])
    T = T[~T["smi"].isin(both)].reset_index(drop=True)
    smi = list(T["smi"])
    y = (T["group"] == "P").astype(int).to_numpy()
    T["in_dev"] = T["smi"].isin(devset)
    print(f"training set: {int(y.sum())} P and {int((1 - y).sum())} H_art (dropped {len(both)} in both); in dev: {int(T['in_dev'].sum())}")
    lab, _ = butina(smi)
    print(f"{len(np.unique(lab))} Butina clusters")
    cc, dd = compute_features(smi, a.workers)
    keep = np.where((cc > 0).sum(axis=0) >= 10)[0]
    X = matrix(cc, dd, keep)
    pr = props(smi)
    fps = [MG.GetFingerprint(Chem.MolFromSmiles(s)) for s in smi]
    lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))

    def nn_score(tr, te):
        trP = [fps[i] for i in tr if y[i] == 1]
        trA = [fps[i] for i in tr if y[i] == 0]
        return np.array([max(DataStructs.BulkTanimotoSimilarity(fps[i], trP)) - max(DataStructs.BulkTanimotoSimilarity(fps[i], trA)) for i in te])

    # R compounds (non-dev random inactives) for G2 and the evaluation-set scores
    ev = pd.read_csv(R / "e78_scores.csv")
    evR = ev[ev["group"] == "R"].reset_index(drop=True)
    Xr = None
    cr, dr_ = compute_features(list(evR["smi"]), a.workers)
    Xr = matrix(cr, dr_, keep)
    oof = {k: np.zeros(len(T)) for k in ("M1", "B0", "NN")}
    rscore = []
    ids = np.unique(lab)
    for sd in SEEDS:
        r = np.random.default_rng(sd)
        fold_of = dict(zip(r.permutation(ids), np.arange(len(ids)) % 5))
        fold = np.array([fold_of[c] for c in lab])
        for f in range(5):
            tr, te = np.where(fold != f)[0], np.where(fold == f)[0]
            m1 = fit(X[tr], y[tr], par)
            oof["M1"][te] += lg(m1.predict_proba(X[te])[:, 1]) / len(SEEDS)
            rscore.append(lg(m1.predict_proba(Xr)[:, 1]))
            sc = StandardScaler().fit(pr[tr])
            b0 = LogisticRegression(max_iter=2000, class_weight="balanced").fit(sc.transform(pr[tr]), y[tr])
            oof["B0"][te] += b0.decision_function(sc.transform(pr[te])) / len(SEEDS)
            oof["NN"][te] += nn_score(tr, te) / len(SEEDS)
    rng = np.random.default_rng(SEED)
    print("\nOut-of-fold AUC, P (real) vs H_art (artefact), cluster-grouped 5-fold x3:")
    res = {}
    for k in ("M1", "B0", "NN"):
        au = roc_auc_score(y, oof[k])
        ci = boot_auc(y, oof[k], lab, a.n_boot, rng)
        res[k] = (au, ci)
        print(f"   {k:3s} {au:.3f}  [{ci[0]:.3f}, {ci[1]:.3f}]")
    nd = ~T["in_dev"].to_numpy()
    ydn = y[nd]
    print("   on compounds NOT in dev (n P %d, n H_art %d): " % (ydn.sum(), (1 - ydn).sum()) + "  ".join(f"{k} {roc_auc_score(ydn, oof[k][nd]):.3f}" for k in oof))
    g1 = res["M1"][0] >= 0.75 and res["M1"][1][0] > 0.65 and res["M1"][0] - res["B0"][0] >= 0.05 and res["M1"][0] - res["NN"][0] >= 0.05

    # G2 on the E78 evaluation set (non-dev P, H_art, R with BAG8)
    ep = ev[ev["group"].isin(["P", "H_art"])].reset_index(drop=True)
    idx = {s: i for i, s in enumerate(smi)}
    ep = ep[ep["smi"].isin(idx)].reset_index(drop=True)
    ep["M1"] = [oof["M1"][idx[s]] for s in ep["smi"]]
    evR["M1"] = np.mean(rscore, axis=0)
    pool = pd.concat([ep[["group", "smi", "BAG8", "M1"]], evR[["group", "smi", "BAG8", "M1"]]], ignore_index=True)
    z = lambda v: (v - pool[v.name].mean()) / pool[v.name].std()
    pool["COMB"] = z(pool["BAG8"]) + z(pool["M1"])

    def au(pos, neg, sc):
        x = pool[pool["group"].isin([pos, neg])]
        return roc_auc_score((x["group"] == pos).astype(int), x[sc])

    print("\nEvaluation set of E78 (not in dev): AUC")
    tab = {s: (au("P", "H_art", s), au("P", "R", s)) for s in ("BAG8", "M1", "COMB")}
    for s_, (a1, a2) in tab.items():
        print(f"   {s_:5s} P vs H_art {a1:.3f}   P vs R {a2:.3f}")
    g2 = tab["COMB"][0] >= tab["BAG8"][0] + 0.05 and tab["COMB"][1] >= tab["BAG8"][1] - 0.03

    # G3: domain safety
    mf = fit(X, y, par)
    thr = np.percentile(oof["M1"][y == 1], 10)
    known = {}
    for tag, f in {"S_G": "e75_compounds.csv", "S_M": "e75b_ml213_compounds.csv", "S_H": "e75c_hernandez_compounds.csv", "S_L": "e77a_liu_compounds.csv", "S_A": "e77b_amato_compounds.csv"}.items():
        d = pd.read_csv(R / f, dtype=str, keep_default_na=False)
        known[tag] = sorted(set(d[d["label"] == "A"]["smiles"]))
    try:
        ic = pd.read_csv(R / "bindingdb_candidates.csv", dtype=str, keep_default_na=False)
        src, sm_ = col(ic, "source"), col(ic, "smiles", "bindingdb_smiles", "smiles_std")
        ic = ic[ic[src].isin(PASSED)]
        if "new_positive" in ic.columns:
            ic = ic[ic["new_positive"].str.lower().isin(["true", "1", "yes"])]
        known["ICAGEN"] = sorted(set(ic[ic[sm_].map(lambda s: Chem.MolFromSmiles(s) is not None)][sm_]))
    except Exception as e:
        print("Icagen set not loaded:", e)
    print(f"\nDomain check: threshold t = 10th percentile of OOF scores of P = {thr:.2f}; share of KNOWN real openers scored below t (flagged as artefact)")
    allk = 0
    flagged = 0
    for tag, lst in known.items():
        sm2 = [std(s) for s in lst]
        sm2 = [s for s in sm2 if s]
        c1, d1 = compute_features(sm2, a.workers)
        sc_ = lg(mf.predict_proba(matrix(c1, d1, keep))[:, 1])
        fl = int((sc_ < thr).sum())
        allk += len(sm2)
        flagged += fl
        print(f"   {tag:7s} {fl:4d} of {len(sm2):4d} flagged ({100 * fl / max(len(sm2), 1):.0f} %)")
    share = flagged / max(allk, 1)
    print(f"   all known real openers: {flagged} of {allk} flagged ({100 * share:.0f} %)")
    g3 = share <= 0.25
    if g1 and g2 and g3:
        v = "usable as a post-filter on screening-library chemistry AND safe on med-chem chemistry"
    elif g1 and g2:
        v = "separates but not safe on med-chem chemistry"
    elif g1:
        v = "separates, but adds nothing to BAG8"
    else:
        v = "not shown"
    print(f"\n== PRE-DECLARED READING (E79) == {v}   [G1 {g1}; G2 {g2}; G3 {g3}]")
    print("Descriptive; nothing adopted; the candidate list is not changed.")
    T.assign(**{k: oof[k] for k in oof}).to_csv(R / "e79_oof_scores.csv", index=False)
    (R / "artefact_filter_eval.json").write_text(json.dumps({"verdict": v, "G": [g1, g2, g3], "oof_auc": {k: res[k][0] for k in res}, "share_flagged": share}, indent=2, default=float))


if __name__ == "__main__":
    main()
