#!/usr/bin/env python
"""
E101: independent replication of E100 (top-N purity) on the DEV retested hits, using out-of-fold scores. Declared in docs/experiment_log.md BEFORE it is run.
E100 used the 462 non-dev retested hits (P 129, H_art 333). Here the pool is the retested hits that ARE in the dev HTS (about 156 P + 177 H_art; disjoint from E100's pool). They were used to train the final models, so their scores are made out-of-fold: the whole dev HTS is split into 5 folds by leader clusters (Tanimoto >= 0.5, Morgan r2 2048), and each fold's compounds are scored by models trained on the other four folds (BAG8-equivalent: 8 stratified bootstraps, frozen C2 parameters; B0: 8-property logistic; NN: max Tanimoto to training-fold positives). Labels used in training are the original dev labels (artefact positives included, as in BAG8).
Pool labels: reports/e78_pubchem_groups.csv (cid, group in P/H_art), matched to dev rows by CID.
Usage: python scripts/topn_oof_eval.py [--workers 8] [--n-boot 3000] [--quick]
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator as G
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from artefact_signals_eval import folds_for
from bagged_c2 import bag_logit, fit_bag
from common import DIRS, ensure_directories
from gc_v2_decoys import props
from transfer_chembl_test import SEED, dev_features, matrix

RDLogger.DisableLog("rdApp.*")
MG = G.GetMorganGenerator(radius=2, fpSize=2048)
MODELS = ["BAG8", "B0", "NN"]
KS = [25, 50, 100, 200]
PRIMARY_K, GATE_DROP = 50, 0.10


def leader_labels(fps, thr=0.5):
    leaders, lab = [], np.zeros(len(fps), int)
    for i, f in enumerate(fps):
        if leaders:
            sims = DataStructs.BulkTanimotoSimilarity(f, leaders)
            j = int(np.argmax(sims))
            if sims[j] >= thr:
                lab[i] = j
                continue
        lab[i] = len(leaders)
        leaders.append(f)
    return lab


def share_top(art, score, k):
    k = int(max(1, min(k, len(art))))
    return float(art[np.argsort(-score, kind="stable")[:k]].mean())


def boot_diff(art, score, lab, k, n_boot, rng):
    ids = np.unique(lab)
    mem = {c: np.where(lab == c)[0] for c in ids}
    n = len(art)
    out = []
    for _ in range(n_boot):
        ix = np.concatenate([mem[c] for c in rng.choice(ids, len(ids))])
        out.append(share_top(art[ix], score[ix], round(k * len(ix) / n)) - art[ix].mean())
    return np.percentile(out, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--n-boot", type=int, default=3000)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    ensure_directories()
    P_, R = DIRS["processed"], DIRS["reports"]
    rng = np.random.default_rng(SEED)

    sp = pd.read_csv(P_ / "hts_split.csv")
    dev = sp[sp["split"] == "dev"].reset_index(drop=True)
    cidc = [c for c in dev.columns if c.lower() in ("cid", "pubchem_cid")]
    if not cidc:
        raise SystemExit("hts_split.csv has no CID column; E101 needs it (stop)")
    dev["cid"] = pd.to_numeric(dev[cidc[0]], errors="coerce")
    dev = dev.dropna(subset=["cid"]).reset_index(drop=True)
    dev["cid"] = dev["cid"].astype(int)
    y = dev["label"].to_numpy().astype(int)
    g = pd.read_csv(R / "e78_pubchem_groups.csv")
    g = g[g["group"].isin(["P", "H_art"])].drop_duplicates("cid")
    g["cid"] = g["cid"].astype(int)
    lab_of = dict(zip(g["cid"], g["group"]))
    pool = np.array([c in lab_of for c in dev["cid"]])
    art_all = np.array([lab_of.get(c) == "H_art" for c in dev["cid"]])
    n_p, n_a = int((pool & ~art_all).sum()), int((pool & art_all).sum())
    print(f"dev rows {len(dev)} (label-1 {int(y.sum())}); dev retested hits in the pool: P {n_p}, H_art {n_a} (n {n_p + n_a}); artefact share {100 * n_a / max(n_p + n_a, 1):.1f} %")
    if n_p < 60 or n_a < 60:
        raise SystemExit("fewer than 60 in a class: no verdict (stop)")

    par = dict(json.loads((R / "hts_final_candidate.json").read_text())["params"])
    nb = 8
    if a.quick:
        par["iters"] = min(par["iters"], 30)
        nb = 3
    counts, desc = dev_features(dev, a.workers)
    kidx = np.where((counts > 0).sum(axis=0) >= 10)[0]
    X = matrix(counts, desc, kidx)
    mols = [Chem.MolFromSmiles(s) for s in dev["smiles_std"]]
    fps = [MG.GetFingerprint(m) if m is not None else DataStructs.ExplicitBitVect(2048) for m in mols]
    print("leader clustering of the dev set (Tanimoto >= 0.5) ...")
    lab = leader_labels(fps)
    print(f"clusters {len(np.unique(lab))}")
    fold = folds_for(lab, 0)
    P = props(dev["smiles_std"])
    oof = {m: np.full(len(dev), np.nan) for m in MODELS}
    for k in range(5):
        tr, te = fold != k, (fold == k) & pool
        print(f"fold {k + 1}/5: train {int(tr.sum())} (positives {int(y[tr].sum())}), scored pool compounds {int(te.sum())}")
        if te.sum() == 0:
            continue
        bags = fit_bag(X[tr], y[tr], par, n=nb)
        oof["BAG8"][te] = bag_logit(bags, X[te])
        sc = StandardScaler().fit(P[tr])
        b0 = LogisticRegression(max_iter=2000, class_weight="balanced").fit(sc.transform(P[tr]), y[tr])
        oof["B0"][te] = b0.decision_function(sc.transform(P[te]))
        posf = [fps[i] for i in np.where(tr & (y == 1))[0]]
        oof["NN"][te] = [max(DataStructs.BulkTanimotoSimilarity(fps[i], posf)) for i in np.where(te)[0]]
    ix = np.where(pool)[0]
    art = art_all[ix].astype(float)
    labp = lab[ix]
    base = float(art.mean())
    print(f"\n== artefact share among the top k by out-of-fold score (lower = purer); pool n {len(ix)}, pool share {100 * base:.1f} %; difference to pool [cluster-bootstrap 95 %]")
    res = {}
    for m in MODELS:
        sc_ = oof[m][ix]
        for k in KS:
            if k >= len(ix):
                continue
            sh = share_top(art, sc_, k)
            lo, hi = boot_diff(art, sc_, labp, k, a.n_boot, rng)
            res[(m, k)] = (sh, sh - base, lo, hi)
            print(f"   {m:5s} top {k:3d}: {100 * sh:5.1f} %  ({100 * (sh - base):+5.1f} pp) [{100 * lo:+.1f}, {100 * hi:+.1f}]")
    pd.DataFrame({"cid": dev.loc[ix, "cid"].to_numpy(), "artefact": art, **{m: oof[m][ix] for m in MODELS}}).to_csv(R / "e101_oof_scores.csv", index=False)
    sh, d, lo, hi = res[("BAG8", PRIMARY_K)]
    ok = d <= -GATE_DROP and hi < 0
    print("\n== PRE-DECLARED READING (E101), descriptive; nothing adopted ==")
    print(f"   BAG8 (out-of-fold) top {PRIMARY_K}: artefact share {100 * sh:.1f} % vs pool {100 * base:.1f} %: difference {100 * d:+.1f} pp [{100 * lo:+.1f}, {100 * hi:+.1f}]; gate (difference <= -{int(100 * GATE_DROP)} pp AND upper bound < 0): {ok}")
    print("   scope: dev retested hits only; out-of-fold models are trained on 80 % of dev; leader clusters at 0.5 do not remove all analogs of a test compound")


if __name__ == "__main__":
    main()
