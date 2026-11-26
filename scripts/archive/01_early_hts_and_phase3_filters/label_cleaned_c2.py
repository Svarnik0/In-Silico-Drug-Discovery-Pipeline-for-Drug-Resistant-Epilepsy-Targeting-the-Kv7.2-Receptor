#!/usr/bin/env python
"""
E39: does removing the cross-active positives (active in AID 1511 / 2648) from C2's training improve the ranking of real openers? Declared in the log first.
Variants (same C2 model, features and parameters, trained on dev HTS only): BASE; D1 = drop positives active in AID 1511; D2 = drop positives active in AID 1511 or 2648.
Evaluation 1 (HTS dev, 5-fold scaffold-cluster OOF): test set = all dev negatives + positives NOT active in 1511/2648 (same for all variants). Evaluation 2 (G-C, external): 46 novel
ChEMBL openers vs 2,420 decoys, models fitted once on the cleaned dev set. Accepted only if (a) variant - BASE on G-C >= +0.02 with the 95 % CI above 0 and (b) HTS selective-positive AUC not worse than -0.01.
Needs transfer_chembl_test.py in the same folder and data/processed/hts_cross_labels.csv (cross_activity_model.py).
Usage: python scripts/label_cleaned_c2.py [--workers 4] [--n-boot 2000] [--quick]     (about 15 min)
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from sklearn.model_selection import StratifiedGroupKFold

from common import DIRS, ensure_directories
from metrics import roc_auc
from stats_utils import paired_ci
from train_hts_models import compute_features
from transfer_chembl_test import GEN, NOVEL_SIM, SEED, boot_mean_diff, dev_features, fit, fold_rank, matrix, percentile_among, scaffold

RDLogger.DisableLog("rdApp.*")
MIN_GAIN, MAX_HTS_LOSS = 0.02, 0.01


def sub_rank(scores, folds, rows):
    out = np.full(len(scores), np.nan)
    out[rows] = fold_rank(scores[rows], folds[rows])
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    ensure_directories()
    P, R = DIRS["processed"], DIRS["reports"]
    cand = json.loads((R / "hts_final_candidate.json").read_text())
    if cand["candidate"] != "C2":
        raise SystemExit(f"Final candidate is {cand['candidate']}; this test is defined against plain C2.")
    par = dict(cand["params"])
    if a.quick:
        par["iters"] = min(par["iters"], 30)
    rng = np.random.default_rng(SEED)
    t0 = time.time()

    sp = pd.read_csv(P / "hts_split.csv")
    lab = pd.read_csv(P / "hts_cross_labels.csv")
    dev = sp[sp["split"] == "dev"].assign(cid=lambda d: d["cid"].astype(int)).merge(lab, on="cid", how="left").reset_index(drop=True)
    y = dev["label"].to_numpy().astype(int)
    x1 = dev["act_1511"].fillna(False).to_numpy().astype(bool)
    x2 = dev["act_2648"].fillna(False).to_numpy().astype(bool)
    cross = x1 | x2
    drops = {"BASE": np.zeros(len(dev), bool), "D1": (y == 1) & x1, "D2": (y == 1) & cross}
    counts, desc = dev_features(dev, a.workers)
    keep = np.where((counts > 0).sum(axis=0) >= 10)[0]
    X = matrix(counts, desc, keep)
    clusters = dev["cluster"].to_numpy()
    print(f"Dev {len(dev)} compounds, {int(y.sum())} positives; cross-active positives: 1511 {int(drops['D1'].sum())}, 1511 or 2648 {int(drops['D2'].sum())}; parameters {par}")

    folds = np.zeros(len(dev), int)
    for f, (_, te) in enumerate(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED).split(X, y, clusters), 1):
        folds[te] = f
    oof = {}
    for name, drop in drops.items():
        s = np.zeros(len(dev))
        for f in range(1, 6):
            te, tr = folds == f, (folds != f) & ~drop
            s[te] = fit(X[tr], y[tr], par).predict_proba(X[te])[:, 1]
        oof[name] = s
        print(f"  OOF {name} done  [{(time.time() - t0) / 60:.1f} min]")

    sel = (y == 0) | ((y == 1) & ~cross)                      # test set: negatives + selective positives
    allp = np.ones(len(dev), bool)
    crossp = (y == 0) | ((y == 1) & cross)
    pcsel = (y == 0) | ((y == 1) & ~cross & (dev["conf_2603"].astype(str).str.lower() == "active"))
    rk = {n: sub_rank(s, folds, sel) for n, s in oof.items()}
    print("\n== Evaluation 1: dev HTS out-of-fold ==")
    res = {}
    for n in oof:
        a_sel = roc_auc(y[sel], rk[n][sel])
        a_all = roc_auc(y[allp], sub_rank(oof[n], folds, allp)[allp])
        a_cross = roc_auc(y[crossp], sub_rank(oof[n], folds, crossp)[crossp])
        a_pc = roc_auc(y[pcsel], sub_rank(oof[n], folds, pcsel)[pcsel]) if (y[pcsel] == 1).sum() >= 5 else float("nan")
        res[n] = {"selective": a_sel, "all_positives": a_all, "cross_active_positives": a_cross, "patch_clamp_selective": a_pc}
        print(f"  {n}: selective positives {a_sel:.3f} | all positives {a_all:.3f} | cross-active positives {a_cross:.3f} | patch-clamp-active selective ({int((y[pcsel] == 1).sum())}) {a_pc:.3f}")
    hts_diff = {}
    for n in ("D1", "D2"):
        d, ci = paired_ci(y[sel], rk[n][sel], rk["BASE"][sel], clusters[sel], min(a.n_boot, 1000), rng)
        hts_diff[n] = (d, ci)
        print(f"  {n} - BASE on selective positives: {d:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}]")

    # ---- G-C ----
    bm = pd.read_csv(P / "kv7_benchmark_compounds.csv")
    bm = bm[bm["class"] == "opener_potent"].reset_index(drop=True)
    bm["mol"] = [Chem.MolFromSmiles(s) if isinstance(s, str) else None for s in bm["smiles"]]
    bm = bm[bm["mol"].notna()].reset_index(drop=True)
    pos_fps = [GEN.GetFingerprint(Chem.MolFromSmiles(s)) for s in sp.loc[sp["label"] == 1, "smiles_std"] if Chem.MolFromSmiles(s) is not None]
    hts_scaf = {scaffold(s) for s in sp["smiles_std"]}
    sim = np.array([max(DataStructs.BulkTanimotoSimilarity(GEN.GetFingerprint(m), pos_fps)) for m in bm["mol"]])
    new_scaf = np.array([scaffold(s) not in hts_scaf for s in bm["smiles"]])
    novel = bm[(sim < NOVEL_SIM) & new_scaf].reset_index(drop=True)
    ncl = np.array([scaffold(s) for s in novel["smiles"]])
    dcy = pd.read_csv(P / "kv7_decoys.csv")
    scol = "smiles" if "smiles" in dcy else "smiles_std"
    dcy = dcy[[Chem.MolFromSmiles(s) is not None for s in dcy[scol]]].reset_index(drop=True)
    pc_, pd_ = compute_features(list(novel["smiles"]), a.workers)
    dc_, dd_ = compute_features(list(dcy[scol]), a.workers)
    Xp, Xd = matrix(pc_, pd_, keep), matrix(dc_, dd_, keep)
    print(f"\n== Evaluation 2: G-C ({len(novel)} novel openers in {len(set(ncl))} clusters, {len(dcy)} decoys) ==")
    pct = {}
    for name, drop in drops.items():
        m = fit(X[~drop], y[~drop], par)
        pct[name] = percentile_among(m.predict_proba(Xp)[:, 1], m.predict_proba(Xd)[:, 1])
        print(f"  {name}: G-C AUC {pct[name].mean():.3f}  [{(time.time() - t0) / 60:.1f} min]")
    gc = {}
    for n in ("D1", "D2"):
        d, ci = boot_mean_diff(pct[n], pct["BASE"], ncl, a.n_boot, rng)
        gc[n] = (d, ci)
        print(f"  {n} - BASE on G-C: {d:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}]")

    print("\n== PRE-DECLARED VERDICT ==")
    out = {}
    for n in ("D1", "D2"):
        a_ok = gc[n][0] >= MIN_GAIN and gc[n][1][0] > 0
        b_ok = hts_diff[n][0] >= -MAX_HTS_LOSS
        out[n] = "ACCEPT as a new candidate (no wet-lab validation)" if (a_ok and b_ok) else "REJECT: plain C2 stays"
        print(f"{n}: (a) G-C gain >= {MIN_GAIN} with CI above 0: {'YES' if a_ok else 'NO'}; (b) HTS selective AUC not worse than -{MAX_HTS_LOSS}: {'YES' if b_ok else 'NO'} -> {out[n]}")
    (R / "label_cleaned_c2.json").write_text(json.dumps({"hts": {k: v for k, v in res.items()}, "hts_diff": {k: [v[0], *v[1]] for k, v in hts_diff.items()},
                                                          "gc_auc": {k: float(v.mean()) for k, v in pct.items()}, "gc_diff": {k: [v[0], *v[1]] for k, v in gc.items()},
                                                          "verdict": out, "quick": a.quick}, indent=2))
    print("Saved reports/label_cleaned_c2.json")


if __name__ == "__main__":
    main()
