#!/usr/bin/env python
"""
E75: SAR sanity panel (descriptive). Declared in docs/experiment_log.md BEFORE any scoring. Nothing is trained on the panel.
Input: reports/e75_compounds.csv (source, compound, label A/I, value_printed, smiles, inchikey ...). Duplicates by InChIKey are merged.
Pooling (declared in the log): the three Greifswald papers (Arch Pharm 2022, ChemMedChem 2022, ACS Omega 2022) use one lab and one assay (HEK293 Kv7.2/3 Tl-flux; flupirtine 1.837 +- 0.844 uM printed identically in all three) and are pooled as one source.
Series = Butina 0.50 (Morgan r2, 2048) over the pooled panel; a series enters if it has >= 3 actives AND >= 3 inactives.
Models: BAG8 (default), C2 (single model), B0 (8-property logistic), NN (max Tanimoto to dev HTS positives). Metric: within-series AUC; series mean; series bootstrap 95% interval.
Reading (declared): over >= 5 series, SAR-informative if mean BAG8 AUC >= 0.60 AND lower bound > 0.5 AND BAG8 - B0 >= 0.05 AND BAG8 - NN >= 0.05; < 5 series: 'too few series, per-series values only'; else 'not shown'.
Usage: python scripts/sar_panel_eval.py [--workers 8] [--n-boot 5000] [--quick]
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
from common import DIRS, ensure_directories
from company_eval import butina
from gc_v2_decoys import props
from icagen_eval import MG
from train_hts_models import compute_features
from transfer_chembl_test import SEED, dev_features, fit, matrix

RDLogger.DisableLog("rdApp.*")


def auc(y, s):
    return float(roc_auc_score(y, s))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    ensure_directories()
    P, R = DIRS["processed"], DIRS["reports"]
    d = pd.read_csv(R / "e75_compounds.csv", dtype=str, keep_default_na=False)
    d["y"] = (d["label"] == "A").astype(int)
    g = d.groupby("inchikey").agg(smiles=("smiles", "first"), y=("y", "max"), nlab=("y", "nunique"), src=("source", lambda s: "+".join(sorted(set(s)))), cid=("compound", lambda s: ",".join(s))).reset_index()
    if (g["nlab"] > 1).any():
        raise SystemExit("A structure carries both labels: resolve in the CSV first.")
    smi = list(g["smiles"])
    y = g["y"].to_numpy()
    print(f"Panel: {len(g)} unique structures, {int(y.sum())} active, {int((1 - y).sum())} inactive")
    lab, _ = butina(smi)
    g["series"] = lab

    par = dict(json.loads((R / "hts_final_candidate.json").read_text())["params"])
    if a.quick:
        par["iters"] = min(par["iters"], 30)
    sp = pd.read_csv(P / "hts_split.csv")
    dev = sp[sp["split"] == "dev"].reset_index(drop=True)
    ydev = dev["label"].to_numpy().astype(int)
    counts, desc = dev_features(dev, a.workers)
    keep = np.where((counts > 0).sum(axis=0) >= 10)[0]
    X = matrix(counts, desc, keep)
    c2 = fit(X, ydev, par)
    bag = fit_bag(X, ydev, par, n=3 if a.quick else 8)
    cc, dd = compute_features(smi, a.workers)
    Xp = matrix(cc, dd, keep)

    def logit(p):
        p = np.clip(p, 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p))

    S = {"BAG8": bag_logit(bag, Xp), "C2": logit(c2.predict_proba(Xp)[:, 1])}
    scal = StandardScaler().fit(props(dev["smiles_std"]))
    b0 = LogisticRegression(max_iter=2000, class_weight="balanced").fit(scal.transform(props(dev["smiles_std"])), ydev)
    S["B0"] = b0.decision_function(scal.transform(props(smi)))
    pos_fp = [MG.GetFingerprint(Chem.MolFromSmiles(s)) for s in dev.loc[ydev == 1, "smiles_std"]]
    fps = [MG.GetFingerprint(Chem.MolFromSmiles(s)) for s in smi]
    S["NN"] = np.array([max(DataStructs.BulkTanimotoSimilarity(f, pos_fp)) for f in fps])
    g["maxsim_dev_pos"] = S["NN"]
    print(f"Max Tanimoto to dev HTS positives: median {np.median(S['NN']):.2f}, >= 0.5 in {(S['NN'] >= 0.5).sum()} of {len(g)}")
    try:
        b = pd.read_csv(R / "chembl_audit_rows.csv", dtype=str, keep_default_na=False)
        sc_ = [c for c in b.columns if "smiles" in c.lower()][0]
        bf = [MG.GetFingerprint(m) for m in (Chem.MolFromSmiles(s) for s in b[sc_]) if m is not None]
        mx = np.array([max(DataStructs.BulkTanimotoSimilarity(f, bf)) for f in fps])
        print(f"Max Tanimoto to the ChEMBL benchmark rows: >= 0.9 (same or near-identical) in {(mx >= 0.9).sum()} of {len(g)}, >= 0.5 in {(mx >= 0.5).sum()}")
        g["maxsim_chembl"] = mx
    except Exception as e:
        print("ChEMBL overlap not computed:", e)

    rng = np.random.default_rng(SEED)
    keys = list(S)
    rows = []
    print("\nSeries (Butina 0.50)  n_act n_inact   " + "  ".join(f"{k:>5s}" for k in keys))
    for s_ in sorted(g["series"].unique()):
        m = (g["series"] == s_).to_numpy()
        na, ni = int(y[m].sum()), int((1 - y[m]).sum())
        ok = na >= 3 and ni >= 3
        vals = {k: (auc(y[m], S[k][m]) if na and ni else np.nan) for k in keys}
        print(f"  series {s_:3d}  {na:3d} {ni:3d}  " + "  ".join(f"{vals[k]:5.2f}" for k in keys) + ("   <- enters" if ok else ""))
        rows.append(dict(series=int(s_), n_act=na, n_inact=ni, enters=ok, **vals))
    R_ = pd.DataFrame(rows)
    E = R_[R_["enters"]]
    out = {"n_series_entering": int(len(E)), "per_series": rows}
    if len(E) == 0:
        print("\nNo series has >= 3 actives and >= 3 inactives: nothing to report beyond the per-series rows above.")
        verdict = "too few series, per-series values only"
    else:
        mean = {k: float(E[k].mean()) for k in keys}
        bt = {k: [] for k in keys}
        for _ in range(a.n_boot):
            ix = rng.choice(len(E), len(E))
            for k in keys:
                bt[k].append(E[k].to_numpy()[ix].mean())
        dif = lambda k: [x - z for x, z in zip(bt["BAG8"], bt[k])]
        ci = lambda v: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))
        print(f"\nSeries entering: {len(E)}")
        for k in keys:
            print(f"  {k:5s} mean AUC {mean[k]:.3f}  95% [{ci(bt[k])[0]:.3f}, {ci(bt[k])[1]:.3f}]")
        for k in ("B0", "NN", "C2"):
            print(f"  BAG8 - {k:3s} {mean['BAG8'] - mean[k]:+.3f}  95% [{ci(dif(k))[0]:+.3f}, {ci(dif(k))[1]:+.3f}]")
        if len(E) < 5:
            verdict = "too few series, per-series values only"
        elif mean["BAG8"] >= 0.60 and ci(bt["BAG8"])[0] > 0.5 and mean["BAG8"] - mean["B0"] >= 0.05 and mean["BAG8"] - mean["NN"] >= 0.05:
            verdict = "SAR-informative (descriptive)"
        else:
            verdict = "not shown"
        out.update(mean=mean, ci={k: ci(bt[k]) for k in keys})
    print(f"\n== PRE-DECLARED READING (E75) == {verdict}")
    print("Descriptive only: nothing adopted. Unpooled sanity row (all 48 structures, one AUC, ignores series): " + "  ".join(f"{k} {auc(y, S[k]):.3f}" for k in keys))
    out["verdict"] = verdict
    out["all_auc"] = {k: auc(y, S[k]) for k in keys}
    g.assign(**{k: S[k] for k in keys}).to_csv(R / "sar_panel_scores.csv", index=False)
    (R / "sar_panel_eval.json").write_text(json.dumps(out, indent=2, default=float))


if __name__ == "__main__":
    main()
