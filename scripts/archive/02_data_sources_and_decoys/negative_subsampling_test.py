#!/usr/bin/env python
"""
E51: acceptance test of training C2 on a SUBSAMPLE of the HTS negatives (declared before the real run; one new fork family).
Background: E47 saw G-C AUC fall as negatives were added (25 %: 0.618, 100 %: 0.540); E49 reproduced it on ZINC (+0.069 [+0.033, +0.107]) and on property-matched MLSMR decoys G-C3
(+0.042 [+0.006, +0.080]) for the mean score of FIVE 25 % models (an ensemble). Two caveats declared now: (1) that comparison mixed subsampling with ensembling, so single 25 % models are
scored here as the candidate and the ensemble is reported separately; (2) G-C and G-C3 share the same 46 positives, so E49 is not an independent confirmation. The decisive new evidence is
the HTS dev out-of-fold NOVEL STRATUM: dev positives whose max Tanimoto to the positives of the TRAINING folds is < 0.3 (the E14 definition), 476-positive data, independent of G-C.
Variants (C2 settings, dev rows only, 5 grouped dev folds, the test fold always keeps all its negatives): BASE (100 % negatives); S25 = 25 % negatives, 5 random draws (the candidate: each draw is
ONE model); S10 = 10 %, 3 draws (descriptive); E25 = mean score of the five S25 models (descriptive: ensemble effect).
Metrics: dev out-of-fold AUC; novel-stratum AUC (novel positives vs all negatives, pooled OOF); G-C (46 openers vs 2,420 ZINC); G-C3 (same positives vs property-matched unused-MLSMR/locked-negative decoys, matching as in gc_v3_matched.py).
Acceptance for S25 (mean over its draws) - BASE, all required: (a) novel-stratum AUC >= +0.02 with paired dev-cluster bootstrap CI above 0; (b) dev AUC not worse by more than 0.01 (point);
(c) G-C and G-C3 each >= +0.02 with paired scaffold-cluster bootstrap CI above 0. ACCEPT = candidate to be re-tested on NEW G-C positives (patent/literature set, not yet built); it is not adopted.
Otherwise rejected, plain C2 stays. Usage: python scripts/negative_subsampling_test.py [--workers 4] [--n-boot 1000] [--quick]      (about 40 min)
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from chem_utils import standardize
from common import DIRS, ensure_directories
from gc_v2_decoys import props
from train_hts_models import compute_features
from transfer_chembl_test import GEN, NOVEL_SIM, SEED, boot_mean_diff, dev_features, fit, matrix, percentile_among, scaffold

RDLogger.DisableLog("rdApp.*")
NOVEL_STRATUM = 0.3


def sub_idx(mask, y, frac, seed):
    idx = np.where(mask)[0]
    neg, pos = idx[y[idx] == 0], idx[y[idx] == 1]
    if frac < 1.0:
        neg = np.random.default_rng(seed).choice(neg, int(round(frac * len(neg))), replace=False)
    return np.concatenate([pos, neg])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    ensure_directories()
    P, R = DIRS["processed"], DIRS["reports"]
    par = dict(json.loads((R / "hts_final_candidate.json").read_text())["params"])
    if a.quick:
        par["iters"] = min(par["iters"], 30)
    rng = np.random.default_rng(SEED)
    t0 = time.time()
    sp = pd.read_csv(P / "hts_split.csv")
    dev = sp[sp["split"] == "dev"].reset_index(drop=True)
    y = dev["label"].to_numpy().astype(int)
    fold = dev["dev_fold"].to_numpy().astype(int)
    dcl = dev["cluster"].to_numpy()
    counts, desc = dev_features(dev, a.workers)
    keep = np.where((counts > 0).sum(axis=0) >= 10)[0]
    X = matrix(counts, desc, keep)

    # novel stratum flag per dev positive (vs positives of the training folds)
    fps = [GEN.GetFingerprint(Chem.MolFromSmiles(s)) for s in dev["smiles_std"]]
    novel_flag = np.zeros(len(dev), bool)
    for f in range(5):
        trp = [fps[i] for i in np.where((fold != f) & (y == 1))[0]]
        for i in np.where((fold == f) & (y == 1))[0]:
            novel_flag[i] = max(DataStructs.BulkTanimotoSimilarity(fps[i], trp)) < NOVEL_STRATUM
    nov_mask = (y == 0) | novel_flag
    print(f"dev {len(dev)} rows, {int(y.sum())} positives, novel stratum {int(novel_flag.sum())}")

    # G-C positives, ZINC decoys, matched decoys (as in gc_v3_matched.py)
    bm = pd.read_csv(P / "kv7_benchmark_compounds.csv")
    bm = bm[bm["class"] == "opener_potent"].reset_index(drop=True)
    bm = bm[[isinstance(s, str) and Chem.MolFromSmiles(s) is not None for s in bm["smiles"]]].reset_index(drop=True)
    pos_fps = [GEN.GetFingerprint(Chem.MolFromSmiles(s)) for s in sp.loc[sp["label"] == 1, "smiles_std"] if Chem.MolFromSmiles(s) is not None]
    hts_scaf = {scaffold(s) for s in sp["smiles_std"]}
    sim = np.array([max(DataStructs.BulkTanimotoSimilarity(GEN.GetFingerprint(Chem.MolFromSmiles(s)), pos_fps)) for s in bm["smiles"]])
    novel = bm[(sim < NOVEL_SIM) & np.array([scaffold(s) not in hts_scaf for s in bm["smiles"]])].reset_index(drop=True)
    ncl = np.array([scaffold(s) for s in novel["smiles"]])
    pos_smi = list(novel["smiles"])
    z = pd.read_csv(P / "kv7_decoys.csv")
    zs = [s for s in z["smiles" if "smiles" in z else "smiles_std"] if Chem.MolFromSmiles(s) is not None]
    pool = []
    for s in pd.read_csv(P / "hts_unused_inactives.csv")["smiles"]:
        mol = standardize(s)
        if mol is not None:
            pool.append(Chem.MolToSmiles(mol))
    pool += [x for x in sp.loc[(sp["split"] == "locked") & (sp["label"] == 0), "smiles_std"] if isinstance(x, str) and Chem.MolFromSmiles(x) is not None]
    pool = list(dict.fromkeys(pool))
    pp, pm = props(pos_smi), props(pool)
    sc = StandardScaler().fit(np.vstack([pp, pm]))
    zp, zm = sc.transform(pp), sc.transform(pm)
    used, chosen = np.zeros(len(pool), bool), []
    k = min(50, max(1, len(pool) // (2 * len(pos_smi))))
    nn = np.array([np.linalg.norm(zm - zp[i], axis=1).min() for i in range(len(pos_smi))])
    for i in np.argsort(-nn):
        d = np.linalg.norm(zm - zp[i], axis=1)
        d[used] = np.inf
        idx = np.argsort(d)[:k]
        used[idx] = True
        chosen.extend(idx.tolist())
    ms = [pool[i] for i in chosen]
    pc_, pd_ = compute_features(pos_smi, a.workers)
    zc_, zd_ = compute_features(zs, a.workers)
    mc_, md_ = compute_features(ms, a.workers)
    Xp, Xz, Xm = matrix(pc_, pd_, keep), matrix(zc_, zd_, keep), matrix(mc_, md_, keep)
    print(f"G-C {len(pos_smi)} positives in {len(set(ncl))} clusters; ZINC {len(zs)}; matched {len(ms)}  [{(time.time() - t0) / 60:.1f} min]")

    runs = {}
    plan = [("BASE", 1.0, 1), ("S25", 0.25, 5), ("S10", 0.10, 3)]
    for name, frac, draws in plan:
        runs[name] = []
        for d in range(draws):
            seed = SEED + 17 * d
            oof = np.zeros(len(dev))
            for f in range(5):
                tr = sub_idx(fold != f, y, frac, seed)
                oof[fold == f] = fit(X[tr], y[tr], par).predict_proba(X[fold == f])[:, 1]
            m = fit(X[sub_idx(np.ones(len(dev), bool), y, frac, seed)], y[sub_idx(np.ones(len(dev), bool), y, frac, seed)], par)
            sp_, sz_, sm_ = m.predict_proba(Xp)[:, 1], m.predict_proba(Xz)[:, 1], m.predict_proba(Xm)[:, 1]
            runs[name].append({"oof": oof, "gc": percentile_among(sp_, sz_), "gc3": percentile_among(sp_, sm_), "sp": sp_, "sz": sz_, "sm": sm_})
            r = runs[name][-1]
            print(f"  {name} draw {d + 1}: dev {roc_auc_score(y, oof):.4f}, novel stratum {roc_auc_score(y[nov_mask], oof[nov_mask]):.4f}, G-C {r['gc'].mean():.3f}, G-C3 {r['gc3'].mean():.3f}  [{(time.time() - t0) / 60:.1f} min]")
    ens = {"oof": np.mean([r["oof"] for r in runs["S25"]], axis=0)}
    sp_e, sz_e, sm_e = (np.mean([r[k_] for r in runs["S25"]], axis=0) for k_ in ("sp", "sz", "sm"))
    ens["gc"], ens["gc3"] = percentile_among(sp_e, sz_e), percentile_among(sp_e, sm_e)
    runs["E25"] = [ens]

    def summ(name):
        rs = runs[name]
        return {"dev": float(np.mean([roc_auc_score(y, r["oof"]) for r in rs])), "novel": float(np.mean([roc_auc_score(y[nov_mask], r["oof"][nov_mask]) for r in rs])),
                "gc": float(np.mean([r["gc"].mean() for r in rs])), "gc3": float(np.mean([r["gc3"].mean() for r in rs]))}

    S = {n: summ(n) for n in ("BASE", "S25", "S10", "E25")}
    print("\n== Results (means over draws) ==")
    print(f"{'':6s}{'dev AUC':>9s}{'novel stratum':>15s}{'G-C':>8s}{'G-C3':>8s}")
    for n, v in S.items():
        print(f"{n:6s}{v['dev']:9.4f}{v['novel']:15.4f}{v['gc']:8.3f}{v['gc3']:8.3f}")

    # paired bootstraps S25 (mean of single models) - BASE
    uc = np.unique(dcl)
    idx = {c: np.where(dcl == c)[0] for c in uc}
    dn, dd = [], []
    b0 = runs["BASE"][0]["oof"]
    for _ in range(a.n_boot):
        ii = np.concatenate([idx[c] for c in rng.choice(uc, len(uc))])
        nm = nov_mask[ii]
        if len(set(y[ii][nm])) < 2 or len(set(y[ii])) < 2:
            continue
        base_n, base_d = roc_auc_score(y[ii][nm], b0[ii][nm]), roc_auc_score(y[ii], b0[ii])
        dn.append(np.mean([roc_auc_score(y[ii][nm], r["oof"][ii][nm]) for r in runs["S25"]]) - base_n)
        dd.append(np.mean([roc_auc_score(y[ii], r["oof"][ii]) for r in runs["S25"]]) - base_d)
    ci_n, ci_d = (float(np.mean(dn)), *np.percentile(dn, [2.5, 97.5])), (float(np.mean(dd)), *np.percentile(dd, [2.5, 97.5]))
    g_s = np.mean([r["gc"] for r in runs["S25"]], axis=0)
    g3_s = np.mean([r["gc3"] for r in runs["S25"]], axis=0)
    dgc, cgc = boot_mean_diff(g_s, runs["BASE"][0]["gc"], ncl, a.n_boot, rng)
    dg3, cg3 = boot_mean_diff(g3_s, runs["BASE"][0]["gc3"], ncl, a.n_boot, rng)
    print(f"\nS25 - BASE: novel stratum {ci_n[0]:+.4f} [{ci_n[1]:+.4f}, {ci_n[2]:+.4f}]; dev AUC {ci_d[0]:+.4f} [{ci_d[1]:+.4f}, {ci_d[2]:+.4f}]; "
          f"G-C {dgc:+.3f} [{cgc[0]:+.3f}, {cgc[1]:+.3f}]; G-C3 {dg3:+.3f} [{cg3[0]:+.3f}, {cg3[1]:+.3f}]")
    print(f"Ensemble effect (E25 minus mean single S25): G-C {S['E25']['gc'] - S['S25']['gc']:+.3f}, G-C3 {S['E25']['gc3'] - S['S25']['gc3']:+.3f}, novel stratum {S['E25']['novel'] - S['S25']['novel']:+.4f}")
    ok = {"a_novel": ci_n[0] >= 0.02 and ci_n[1] > 0, "b_dev": S["S25"]["dev"] - S["BASE"]["dev"] >= -0.01, "c_gc": dgc >= 0.02 and cgc[0] > 0, "c_gc3": dg3 >= 0.02 and cg3[0] > 0}
    print("\n== PRE-DECLARED VERDICT ==")
    print(", ".join(f"{k_} {'PASS' if v else 'FAIL'}" for k_, v in ok.items()))
    verdict = "ACCEPT as a candidate: re-test on NEW G-C positives before any adoption" if all(ok.values()) else "REJECT: plain C2 stays"
    print(verdict)
    (R / "negative_subsampling_test.json").write_text(json.dumps({"summary": S, "novel_diff": ci_n, "dev_diff": ci_d, "gc_diff": [dgc, *cgc], "gc3_diff": [dg3, *cg3], "ok": {k_: bool(v) for k_, v in ok.items()}, "verdict": verdict, "quick": a.quick}, indent=2))
    print("Saved reports/negative_subsampling_test.json")


if __name__ == "__main__":
    main()
