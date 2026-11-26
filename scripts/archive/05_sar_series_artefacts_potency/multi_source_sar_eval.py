#!/usr/bin/env python
"""
E76: multi-source SAR panel. Declared in docs/experiment_log.md BEFORE the ML213 and Hernandez compounds were scored.
Sources (never merged into one pool): S_G Greifswald (reports/e75_compounds.csv), S_M ML213 (e75b_ml213_compounds.csv), S_H Hernandez dV50 (e75c_hernandez_compounds.csv), S_L Liu 2019 RL series (e77a_liu_compounds.csv), S_A Amato 2011 Icagen benzamides (e77b_amato_compounds.csv).
Metric: within-source AUC over all labelled compounds; cluster bootstrap (Butina 0.50 clusters resampled within source); equal-weight mean over sources.
Models: BAG8, C2, B0, NN. Nothing trained on any panel.
Reading (declared): SAR-informative if mean BAG8 >= 0.65 with lower bound > 0.5 AND BAG8-B0 >= 0.05 AND BAG8-NN >= 0.05 AND BAG8 > 0.5 in every source; if all but the baseline margin: 'ranks, but not beyond baselines'; else 'not shown'.
Usage: python scripts/multi_source_sar_eval.py [--workers 8] [--n-boot 5000] [--quick]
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
SOURCES = {"S_G": "e75_compounds.csv", "S_M": "e75b_ml213_compounds.csv", "S_H": "e75c_hernandez_compounds.csv", "S_L": "e77a_liu_compounds.csv", "S_A": "e77b_amato_compounds.csv"}
MODELS = ["BAG8", "C2", "B0", "NN"]


def load(R):
    parts = []
    for tag, f in SOURCES.items():
        d = pd.read_csv(R / f, dtype=str, keep_default_na=False)
        d["y"] = (d["label"] == "A").astype(int)
        g = d.groupby("inchikey").agg(smiles=("smiles", "first"), y=("y", "max"), nlab=("y", "nunique"), cid=("compound", lambda s: ",".join(s))).reset_index()
        if (g["nlab"] > 1).any():
            raise SystemExit(f"{tag}: a structure carries both labels")
        g["src"] = tag
        parts.append(g)
    return pd.concat(parts, ignore_index=True)


def auc(y, s):
    return float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else np.nan


def cluster_boot(y, S, cl, n, rng):
    """returns dict model -> array of AUC draws (nan-free), and the number of skipped draws"""
    ids = np.unique(cl)
    members = {c: np.where(cl == c)[0] for c in ids}
    out = {k: [] for k in S}
    skipped = 0
    for _ in range(n):
        pick = rng.choice(ids, len(ids))
        ix = np.concatenate([members[c] for c in pick])
        if y[ix].sum() == 0 or y[ix].sum() == len(ix):
            skipped += 1
            out_row = None
            continue
        for k in S:
            out[k].append(roc_auc_score(y[ix], S[k][ix]))
    return {k: np.array(v) for k, v in out.items()}, skipped


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    ensure_directories()
    P, R = DIRS["processed"], DIRS["reports"]
    g = load(R)
    smi, y, src = list(g["smiles"]), g["y"].to_numpy(), g["src"].to_numpy()
    for t in SOURCES:
        m = src == t
        print(f"{t}: {m.sum()} unique structures, {int(y[m].sum())} active, {int((1 - y[m]).sum())} inactive")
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
    lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    S = {"BAG8": bag_logit(bag, Xp), "C2": lg(c2.predict_proba(Xp)[:, 1])}
    scal = StandardScaler().fit(props(dev["smiles_std"]))
    b0 = LogisticRegression(max_iter=2000, class_weight="balanced").fit(scal.transform(props(dev["smiles_std"])), ydev)
    S["B0"] = b0.decision_function(scal.transform(props(smi)))
    pf = [MG.GetFingerprint(Chem.MolFromSmiles(s)) for s in dev.loc[ydev == 1, "smiles_std"]]
    fps = [MG.GetFingerprint(Chem.MolFromSmiles(s)) for s in smi]
    S["NN"] = np.array([max(DataStructs.BulkTanimotoSimilarity(f, pf)) for f in fps])
    print(f"Max Tanimoto to dev HTS positives: median {np.median(S['NN']):.2f}, >= 0.5 in {(S['NN'] >= 0.5).sum()} of {len(g)}")
    try:
        b = pd.read_csv(R / "chembl_audit_rows.csv", dtype=str, keep_default_na=False)
        sc_ = [c for c in b.columns if "smiles" in c.lower()][0]
        bf = [MG.GetFingerprint(m) for m in (Chem.MolFromSmiles(s) for s in b[sc_]) if m is not None]
        mx = np.array([max(DataStructs.BulkTanimotoSimilarity(f, bf)) for f in fps])
        for t in SOURCES:
            m = src == t
            print(f"  {t}: ChEMBL benchmark max Tanimoto >= 0.9 in {(mx[m] >= 0.9).sum()}, >= 0.5 in {(mx[m] >= 0.5).sum()} of {m.sum()}")
    except Exception as e:
        print("ChEMBL overlap not computed:", e)

    rng = np.random.default_rng(SEED)
    pt, draws = {}, {}
    print("\nWithin-source AUC (point; cluster-bootstrap 95%)   " + "  ".join(f"{k:>5s}" for k in MODELS))
    for t in SOURCES:
        m = np.where(src == t)[0]
        lab, _ = butina([smi[i] for i in m])
        Sm = {k: S[k][m] for k in MODELS}
        pt[t] = {k: auc(y[m], Sm[k]) for k in MODELS}
        dr, sk = cluster_boot(y[m], Sm, lab, a.n_boot, rng)
        draws[t] = dr
        print(f"  {t} ({len(np.unique(lab))} clusters, skipped draws {sk})")
        for k in MODELS:
            lo, hi = np.percentile(dr[k], [2.5, 97.5])
            print(f"     {k:5s} {pt[t][k]:.3f}  [{lo:.3f}, {hi:.3f}]")
        if pt[t]["B0"] >= 0.75:
            print(f"     FLAG: B0 AUC {pt[t]['B0']:.2f} >= 0.75, properties alone explain the label in {t}")

    def summarize(tags, name):
        mean = {k: float(np.mean([pt[t][k] for t in tags])) for k in MODELS}
        n = min(len(draws[t]["BAG8"]) for t in tags)
        comb = {k: np.mean([draws[t][k][:n] for t in tags], axis=0) for k in MODELS}
        ci = {k: tuple(np.percentile(comb[k], [2.5, 97.5])) for k in MODELS}
        dB = np.percentile(comb["BAG8"] - comb["B0"], [2.5, 97.5])
        dN = np.percentile(comb["BAG8"] - comb["NN"], [2.5, 97.5])
        print(f"\n{name}: equal-weight mean AUC over {tags}")
        for k in MODELS:
            print(f"   {k:5s} {mean[k]:.3f}  [{ci[k][0]:.3f}, {ci[k][1]:.3f}]")
        print(f"   BAG8 - B0 {mean['BAG8'] - mean['B0']:+.3f} [{dB[0]:+.3f}, {dB[1]:+.3f}]   BAG8 - NN {mean['BAG8'] - mean['NN']:+.3f} [{dN[0]:+.3f}, {dN[1]:+.3f}]")
        return mean, ci

    allt = list(SOURCES)
    mean, ci = summarize(allt, "ALL SOURCES (declared)")
    summarize([t for t in allt if t != "S_H"], "EXCLUDING S_H (different readout)")
    summarize([t for t in allt if t != "S_A"], "EXCLUDING S_A (Icagen chemistry, overlaps the Icagen development set by construction)")
    summarize(["S_G", "S_L", "S_A"], "QUALIFYING-SERIES SOURCES ONLY (S_G, S_L, S_A: each has >= 3 actives and >= 3 inactives in one cluster)")
    g1 = mean["BAG8"] >= 0.65 and ci["BAG8"][0] > 0.5
    g2 = mean["BAG8"] - mean["B0"] >= 0.05 and mean["BAG8"] - mean["NN"] >= 0.05
    g3 = all(pt[t]["BAG8"] > 0.5 for t in allt)
    if g1 and g2 and g3:
        v = "SAR-informative (descriptive)"
    elif g1 and g3:
        v = "ranks, but not beyond property or nearest-neighbour baselines"
    else:
        v = "not shown"
    print(f"\n== PRE-DECLARED READING (E76) == {v}   [gates: (1) mean>=0.65 & lower>0.5: {g1}; (2) margins >= 0.05: {g2}; (3) BAG8>0.5 in each source: {g3}]")
    print("Descriptive only: nothing adopted; not a development set.")
    pd.DataFrame({**g[["src", "cid", "smiles", "y"]].to_dict("list"), **{k: S[k] for k in MODELS}}).to_csv(R / "multi_source_sar_scores.csv", index=False)
    (R / "multi_source_sar_eval.json").write_text(json.dumps({"point": pt, "mean": mean, "verdict": v, "gates": [g1, g2, g3]}, indent=2, default=float))


if __name__ == "__main__":
    main()
