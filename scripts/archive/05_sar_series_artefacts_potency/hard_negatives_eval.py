#!/usr/bin/env python
"""
E78 step 2: score the KCNQ2-screen groups (reports/e78_pubchem_groups.csv from pubchem_kcnq2_fetch.py). Declared in docs/experiment_log.md BEFORE any data was downloaded.
Removes every compound found in the DEV part of reports/hts_split.csv, then: AUC of P (confirmed clean openers) against H_art (parental-cell artefacts), H_unc (failed confirmation) and R (random primary inactives); AUC of H_art and H_unc against R.
Models BAG8, C2, B0, NN; cluster bootstrap (Butina 0.50). H_sel (selectivity/site hits) is reported only.
Reading (declared): 'avoids artefacts' if AUC(P vs H_art) >= 0.65 with lower bound > 0.5 AND >= B0 and NN by 0.05; 'fooled' if AUC(P vs H_art) < 0.55 or (AUC(H_art vs R) >= 0.60 and AUC(P vs H_art) < 0.65); else 'inconclusive'; needs >= 30 P and >= 30 H_art after removal, else 'descriptive, no verdict'.
Usage: python scripts/hard_negatives_eval.py [--workers 8] [--n-boot 5000] [--quick]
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

from bagged_c2 import bag_logit, fit_bag
from chem_utils import standardize
from common import DIRS, ensure_directories
from company_eval import butina
from gc_v2_decoys import props
from icagen_eval import MG
from train_hts_models import compute_features
from transfer_chembl_test import SEED, dev_features, fit, matrix

RDLogger.DisableLog("rdApp.*")
MODELS = ["BAG8", "C2", "B0", "NN"]
CAP = 2000


def std(s):
    m = standardize(s)
    return Chem.MolToSmiles(m) if m is not None else None


def pair_auc(S, y, lab, n, rng):
    pt = {k: float(roc_auc_score(y, S[k])) for k in MODELS}
    ids = np.unique(lab)
    mem = {c: np.where(lab == c)[0] for c in ids}
    out = {k: [] for k in MODELS}
    for _ in range(n):
        ix = np.concatenate([mem[c] for c in rng.choice(ids, len(ids))])
        if y[ix].sum() in (0, len(ix)):
            continue
        for k in MODELS:
            out[k].append(roc_auc_score(y[ix], S[k][ix]))
    return pt, {k: tuple(np.percentile(v, [2.5, 97.5])) if v else (np.nan, np.nan) for k, v in out.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    ensure_directories()
    P_, R = DIRS["processed"], DIRS["reports"]
    g = pd.read_csv(R / "e78_pubchem_groups.csv")
    print("groups from the fetch step:", g["group"].value_counts().to_dict())
    g["smi"] = [std(s) for s in g["smiles"]]
    g = g.dropna(subset=["smi"]).drop_duplicates(["group", "smi"]).reset_index(drop=True)
    sp = pd.read_csv(P_ / "hts_split.csv")
    dev = sp[sp["split"] == "dev"].reset_index(drop=True)
    devset = set(dev["smiles_std"].dropna())
    lockedset = set(sp.loc[sp["split"] == "locked", "smiles_std"].dropna())
    g["in_dev"] = g["smi"].isin(devset)
    g["in_locked"] = g["smi"].isin(lockedset)
    print("\nremoval of dev compounds (the models were trained on them):")
    for k, x in g.groupby("group"):
        print(f"  {k:6s} total {len(x):5d}  in dev {int(x['in_dev'].sum()):5d}  in locked {int(x['in_locked'].sum()):5d}")
    g = g[~g["in_dev"]].reset_index(drop=True)
    rng = np.random.default_rng(SEED)
    parts = []
    for k, x in g.groupby("group"):
        parts.append(x.sample(CAP, random_state=SEED) if k in ("H_unc", "R", "H_art", "P", "H_sel") and len(x) > CAP else x)
    g = pd.concat(parts, ignore_index=True)
    cnt = g["group"].value_counts().to_dict()
    print("\ngroups used:", cnt)
    verdict_ok = cnt.get("P", 0) >= 30 and cnt.get("H_art", 0) >= 30

    par = dict(json.loads((R / "hts_final_candidate.json").read_text())["params"])
    if a.quick:
        par["iters"] = min(par["iters"], 30)
    ydev = dev["label"].to_numpy().astype(int)
    counts, desc = dev_features(dev, a.workers)
    keep = np.where((counts > 0).sum(axis=0) >= 10)[0]
    X = matrix(counts, desc, keep)
    c2 = fit(X, ydev, par)
    bag = fit_bag(X, ydev, par, n=3 if a.quick else 8)
    smi = list(g["smi"])
    cc, dd = compute_features(smi, a.workers)
    Xp = matrix(cc, dd, keep)
    lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    S = {"BAG8": bag_logit(bag, Xp), "C2": lg(c2.predict_proba(Xp)[:, 1])}
    scal = StandardScaler().fit(props(dev["smiles_std"]))
    b0 = LogisticRegression(max_iter=2000, class_weight="balanced").fit(scal.transform(props(dev["smiles_std"])), ydev)
    S["B0"] = b0.decision_function(scal.transform(props(smi)))
    pf = [MG.GetFingerprint(Chem.MolFromSmiles(s)) for s in dev.loc[ydev == 1, "smiles_std"]]
    S["NN"] = np.array([max(DataStructs.BulkTanimotoSimilarity(MG.GetFingerprint(Chem.MolFromSmiles(s)), pf)) for s in smi])
    for k in MODELS:
        g[k] = S[k]
    g.to_csv(R / "e78_scores.csv", index=False)

    res = {}

    def cmp(pos, neg):
        m = g["group"].isin([pos, neg]).to_numpy()
        x = g[m].reset_index(drop=True)
        y = (x["group"] == pos).astype(int).to_numpy()
        if y.sum() == 0 or y.sum() == len(y):
            print(f"\n{pos} vs {neg}: a group is empty, skipped")
            return None
        lab, _ = butina(list(x["smi"]))
        pt, ci = pair_auc({k: x[k].to_numpy() for k in MODELS}, y, lab, a.n_boot, rng)
        print(f"\nAUC {pos} (n {int(y.sum())}) vs {neg} (n {int((1 - y).sum())}), {len(np.unique(lab))} clusters")
        for k in MODELS:
            print(f"   {k:5s} {pt[k]:.3f}  [{ci[k][0]:.3f}, {ci[k][1]:.3f}]")
        res[f"{pos}_vs_{neg}"] = {"auc": pt, "ci": ci}
        return pt, ci

    r1 = cmp("P", "H_art")
    cmp("P", "H_unc")
    cmp("P", "R")
    r4 = cmp("H_art", "R")
    cmp("H_unc", "R")
    cmp("H_sel", "R")
    if r1 is None or not verdict_ok:
        v = "descriptive, no verdict (fewer than 30 P or 30 H_art after the dev removal)"
    else:
        pt, ci = r1
        avoid = pt["BAG8"] >= 0.65 and ci["BAG8"][0] > 0.5 and pt["BAG8"] - pt["B0"] >= 0.05 and pt["BAG8"] - pt["NN"] >= 0.05
        fooled = pt["BAG8"] < 0.55 or (r4 is not None and r4[0]["BAG8"] >= 0.60 and pt["BAG8"] < 0.65)
        v = "avoids artefacts" if avoid else ("fooled by artefacts" if fooled else "inconclusive")
        if pt["B0"] >= 0.75:
            print("\nFLAG: B0 alone gives AUC(P vs H_art) >= 0.75; properties explain the separation")
    print(f"\n== PRE-DECLARED READING (E78) == {v}\nDescriptive; nothing adopted; not a development set.")
    res["verdict"] = v
    (R / "hard_negatives_eval.json").write_text(json.dumps(res, indent=2, default=float))


if __name__ == "__main__":
    main()
