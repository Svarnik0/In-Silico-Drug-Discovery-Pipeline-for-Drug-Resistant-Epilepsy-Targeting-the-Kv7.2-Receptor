#!/usr/bin/env python
"""
E53d: does plain C2 rank the 80 verified Icagen positives (2 patents, 8 Butina series) above property-matched decoys?
Declared in docs/experiment_log.md BEFORE this script was run. Nothing is retrained on these positives; they are test data only.
Positives: reports/bindingdb_candidates.csv rows of the two gate-PASSED patents (US20240336571, US20240316020), new positives only.
Decoys: unused AID 2239 inactives + locked-split negatives, 50 nearest per positive on 8 z-scored properties, hardest positives first (exactly as E49).
Matching check (declared, unchanged): B0 (8-property logistic) AUC on the matched set <= 0.58, else no verdict.
Metrics: share of decoys outscored per positive; cluster-weighted mean (each Butina 0.50 series counts equally); series-level bootstrap.
Reported: (a) all series, (b) without the largest series, (c) per patent. B0 beside every number.
Declared reading (cluster-weighted C2 AUC, noise level +/-0.1):
  GENERALISES   : (a) >= 0.65 AND lower bound > 0.5 AND (b) lower bound > 0.5 AND (a) C2 - B0 >= 0.10
  FAILS         : (a) < 0.55
  otherwise INCONCLUSIVE.   Every statement carries: "2 source families, one programme".
Usage: python scripts/icagen_eval.py [--workers 4] [--n-boot 5000] [--per-pos 50] [--quick]     (about 3 min)
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from rdkit.ML.Cluster import Butina
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from chem_utils import standardize
from common import DIRS, ensure_directories
from gc_v2_decoys import props
from train_hts_models import compute_features
from transfer_chembl_test import SEED, dev_features, fit, matrix, percentile_among

RDLogger.DisableLog("rdApp.*")
PASSED = ["US20240336571", "US20240316020"]
MG = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def col(d, *names):
    for n in names:
        for c in d.columns:
            if c.lower() == n.lower():
                return c
    raise SystemExit(f"column not found among {names}; columns are {list(d.columns)}")


def cw_mean(v, cl, idx=None):
    """cluster-weighted mean of per-positive values v (each series counts equally); idx restricts to a subset."""
    idx = np.arange(len(v)) if idx is None else idx
    cs = np.unique(cl[idx])
    return float(np.mean([v[idx][cl[idx] == c].mean() for c in cs]))


def boot(v, cl, idx, n, rng, w=None):
    """series-level bootstrap of the cluster-weighted mean (or of the mean of v - w)"""
    x = v if w is None else v - w
    cs = np.unique(cl[idx])
    per = {c: x[idx][cl[idx] == c].mean() for c in cs}
    out = [np.mean([per[c] for c in rng.choice(cs, len(cs), replace=True)]) for _ in range(n)]
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--per-pos", type=int, default=50)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    ensure_directories()
    P, R = DIRS["processed"], DIRS["reports"]
    par = dict(json.loads((R / "hts_final_candidate.json").read_text())["params"])
    if a.quick:
        par["iters"] = min(par["iters"], 30)
    rng = np.random.default_rng(SEED)

    sp = pd.read_csv(P / "hts_split.csv")
    dev = sp[sp["split"] == "dev"].reset_index(drop=True)
    y = dev["label"].to_numpy().astype(int)
    counts, desc = dev_features(dev, a.workers)
    keep = np.where((counts > 0).sum(axis=0) >= 10)[0]
    X = matrix(counts, desc, keep)

    c = pd.read_csv(R / "bindingdb_candidates.csv", dtype=str, keep_default_na=False)
    src, smi = col(c, "source"), col(c, "smiles", "bindingdb_smiles", "smiles_std")
    c = c[c[src].isin(PASSED)]
    if "new_positive" in c.columns:
        c = c[c["new_positive"].str.lower().isin(["true", "1", "yes"])]
    c = c[[Chem.MolFromSmiles(s) is not None for s in c[smi]]].drop_duplicates(smi).reset_index(drop=True)
    pos_smi, patent = list(c[smi]), c[src].to_numpy()
    fps = [MG.GetFingerprint(Chem.MolFromSmiles(s)) for s in pos_smi]
    dist = [1 - x for i in range(1, len(fps)) for x in DataStructs.BulkTanimotoSimilarity(fps[i], fps[:i])]
    groups = Butina.ClusterData(dist, len(fps), 0.5, isDistData=True)
    ncl = np.zeros(len(fps), int)
    for k_, g in enumerate(groups):
        ncl[list(g)] = k_
    sizes = np.bincount(ncl)
    print(f"Positives {len(pos_smi)} (declared: 80), series {len(groups)} (declared: 8), sizes {sorted(sizes.tolist(), reverse=True)}")
    biggest = int(np.argmax(sizes))

    pool = []
    for s in pd.read_csv(P / "hts_unused_inactives.csv")["smiles"]:
        mol = standardize(s)
        if mol is not None:
            pool.append(Chem.MolToSmiles(mol))
    locked_neg = [x for x in sp.loc[(sp["split"] == "locked") & (sp["label"] == 0), "smiles_std"] if isinstance(x, str) and Chem.MolFromSmiles(x) is not None]
    pool = list(dict.fromkeys(pool + locked_neg))
    pp, pm_all = props(pos_smi), props(pool)
    sc = StandardScaler().fit(np.vstack([pp, pm_all]))
    zp, zm = sc.transform(pp), sc.transform(pm_all)
    used, chosen = np.zeros(len(pool), bool), []
    k = min(a.per_pos, max(1, len(pool) // (2 * len(pos_smi))))
    nn = np.array([np.linalg.norm(zm - zp[i], axis=1).min() for i in range(len(pos_smi))])
    for i in np.argsort(-nn):
        d = np.linalg.norm(zm - zp[i], axis=1)
        d[used] = np.inf
        idx = np.argsort(d)[:k]
        used[idx] = True
        chosen.extend(idx.tolist())
    ms = [pool[i] for i in chosen]
    mp = props(ms)
    print(f"Decoy pool {len(pool)}; matched decoys {len(ms)} ({k} per positive)")
    for j, n in enumerate(["heavy atoms", "MolWt", "logP", "TPSA", "HBD", "HBA", "rotatable", "aromatic rings"]):
        print(f"  {n:15s} positives {pp[:, j].mean():7.2f}  matched decoys {mp[:, j].mean():7.2f}")

    scal = StandardScaler().fit(props(dev["smiles_std"]))
    b0 = LogisticRegression(max_iter=2000, class_weight="balanced").fit(scal.transform(props(dev["smiles_std"])), y)
    b0v = percentile_among(b0.decision_function(scal.transform(pp)), b0.decision_function(scal.transform(mp)))
    print(f"\nMatching check: B0 AUC on matched decoys {b0v.mean():.3f} (must be <= 0.58)")
    if b0v.mean() > 0.58 and not a.quick:
        raise SystemExit("Matching inadequate (B0 > 0.58): no verdict. The limit is not moved.")

    pc_, pd_ = compute_features(pos_smi, a.workers)
    mc_, md_ = compute_features(ms, a.workers)
    model = fit(X, y, par)
    c2 = percentile_among(model.predict_proba(matrix(pc_, pd_, keep))[:, 1], model.predict_proba(matrix(mc_, md_, keep))[:, 1])

    allx = np.arange(len(pos_smi))
    sets = {"(a) all series": allx, "(b) without largest series": allx[ncl != biggest]}
    for p in PASSED:
        sets[f"(c) {p}"] = allx[patent == p]
    out = {"n_positives": len(pos_smi), "n_series": len(groups), "b0_matching": float(b0v.mean())}
    print(f"\n{'set':34s}{'n':>4s}{'series':>7s}{'C2 cw-AUC':>11s}{'95% CI':>18s}{'B0':>8s}{'C2-B0':>8s}")
    for name, idx in sets.items():
        if len(idx) == 0:
            continue
        m, bb = cw_mean(c2, ncl, idx), cw_mean(b0v, ncl, idx)
        lo, hi = boot(c2, ncl, idx, a.n_boot, rng)
        print(f"{name:34s}{len(idx):4d}{len(np.unique(ncl[idx])):7d}{m:11.3f}   [{lo:5.3f},{hi:5.3f}]{bb:8.3f}{m - bb:+8.3f}")
        out[name] = {"n": int(len(idx)), "series": int(len(np.unique(ncl[idx]))), "c2": m, "ci": [lo, hi], "b0": bb}
    ma, mb = out["(a) all series"], out["(b) without largest series"]
    gen = ma["c2"] >= 0.65 and ma["ci"][0] > 0.5 and mb["ci"][0] > 0.5 and ma["c2"] - ma["b0"] >= 0.10
    fail = ma["c2"] < 0.55
    verdict = "GENERALISES" if gen else "FAILS" if fail else "INCONCLUSIVE"
    print(f"\n== PRE-DECLARED READING == {verdict}   (2 source families, one programme, one series holds {sizes.max()} of {len(pos_smi)})")
    out["verdict"] = verdict
    (R / "icagen_eval.json").write_text(json.dumps(out, indent=2))
    print("Saved reports/icagen_eval.json")


if __name__ == "__main__":
    main()
