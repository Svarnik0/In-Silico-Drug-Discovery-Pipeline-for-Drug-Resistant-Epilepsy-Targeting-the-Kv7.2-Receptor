#!/usr/bin/env python
"""
E104: does series leakage explain why E101 (dev, out-of-fold) did not reproduce E100? Declared in docs/experiment_log.md BEFORE it is run. Reads only reports/e101_oof_scores.csv (cid, artefact, BAG8, B0, NN; NN = max Tanimoto to the training-fold positives) and reports/e78_pubchem_groups.csv (cid -> smiles). No model is trained, no network.
Hypothesis H: BAG8 puts artefact SERIES at the top in dev because members of the series in other folds are training positives. If H is right, removing the compounds that have a close training analog (NN >= 0.5) and the 2-sulfonylpyrimidine series should remove the excess of artefacts at the top.
Usage: python scripts/oof_series_check_eval.py [--n-boot 3000]
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from sklearn.metrics import roc_auc_score

from artefact_rules_eval import SEED, butina_labels
from common import DIRS, ensure_directories

RDLogger.DisableLog("rdApp.*")
SULF = Chem.MolFromSmarts("[#6]S(=O)(=O)c1ncccn1")
NN_THR, FRAC = 0.5, 50 / 362
H_TRUE, H_FALSE, MIN_N = 0.03, 0.08, 150


def share_top(art, score, k):
    k = int(max(1, min(k, len(art))))
    return float(art[np.argsort(-score, kind="stable")[:k]].mean())


def top_diff(art, score, lab, n_boot, rng):
    n = len(art)
    pt = share_top(art, score, round(FRAC * n)) - art.mean()
    ids = np.unique(lab)
    mem = {c: np.where(lab == c)[0] for c in ids}
    out = []
    for _ in range(n_boot):
        ix = np.concatenate([mem[c] for c in rng.choice(ids, len(ids))])
        out.append(share_top(art[ix], score[ix], round(FRAC * len(ix))) - art[ix].mean())
    return pt, np.percentile(out, [2.5, 97.5])


def auc_p(art, score, lab, n_boot, rng):
    a = float(roc_auc_score(1 - art, score))
    ids = np.unique(lab)
    mem = {c: np.where(lab == c)[0] for c in ids}
    out = []
    for _ in range(n_boot):
        ix = np.concatenate([mem[c] for c in rng.choice(ids, len(ids))])
        if 0 < art[ix].sum() < len(ix):
            out.append(roc_auc_score(1 - art[ix], score[ix]))
    return a, np.percentile(out, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-boot", type=int, default=3000)
    a = ap.parse_args()
    ensure_directories()
    R = DIRS["reports"]
    rng = np.random.default_rng(SEED)
    s = pd.read_csv(R / "e101_oof_scores.csv")
    g = pd.read_csv(R / "e78_pubchem_groups.csv").drop_duplicates("cid").set_index("cid")["smiles"]
    s["smiles"] = s["cid"].map(g)
    s = s.dropna(subset=["smiles"]).reset_index(drop=True)
    mols = [Chem.MolFromSmiles(x) for x in s["smiles"]]
    ok = np.array([m is not None for m in mols])
    s, mols = s[ok].reset_index(drop=True), [m for m in mols if m is not None]
    s["sulf"] = [m.HasSubstructMatch(SULF) for m in mols]
    s["nn_close"] = s["NN"].to_numpy(float) >= NN_THR
    art_all = s["artefact"].to_numpy(float)
    print(f"out-of-fold pool {len(s)}: P {int((art_all == 0).sum())}, H_art {int(art_all.sum())}; 2-sulfonylpyrimidine {int(s['sulf'].sum())} ({int(s.loc[s['sulf'], 'artefact'].sum())} artefacts); with a close training analog (NN >= {NN_THR}) {int(s['nn_close'].sum())} ({int(s.loc[s['nn_close'], 'artefact'].sum())} artefacts)")
    strata = {"full pool": np.ones(len(s), bool), "without 2-sulfonylpyrimidines": ~s["sulf"].to_numpy(),
              f"without close training analogs (NN < {NN_THR})": ~s["nn_close"].to_numpy(),
              "without both": (~s["sulf"] & ~s["nn_close"]).to_numpy(), f"only close training analogs (NN >= {NN_THR})": s["nn_close"].to_numpy()}
    lab_all = butina_labels(mols)
    res = {}
    print(f"\n== BAG8 (out-of-fold): artefact share in the top {100 * FRAC:.1f} % of each stratum (= top 50 of 362), difference to the stratum share [cluster bootstrap], and P vs H_art AUC (P positive)")
    for nm, m in strata.items():
        ix = np.where(m)[0]
        if len(ix) < 30 or art_all[ix].sum() < 10 or (1 - art_all[ix]).sum() < 10:
            print(f"   {nm:44s} n {len(ix)}: too small")
            continue
        art, lab = art_all[ix], lab_all[ix]
        d, ci = top_diff(art, s["BAG8"].to_numpy(float)[ix], lab, a.n_boot, rng)
        au = {k: auc_p(art, s[k].to_numpy(float)[ix], lab, a.n_boot, rng) for k in ("BAG8", "B0", "NN")}
        res[nm] = (len(ix), d, ci)
        print(f"   {nm:44s} n {len(ix):3d} (artefact share {100 * art.mean():.1f} %): top-k diff {100 * d:+.1f} pp [{100 * ci[0]:+.1f}, {100 * ci[1]:+.1f}];  AUC BAG8 {au['BAG8'][0]:.3f} [{au['BAG8'][1][0]:.3f}, {au['BAG8'][1][1]:.3f}], B0 {au['B0'][0]:.3f}, NN {au['NN'][0]:.3f}")
    top = s.assign(r=s["BAG8"].rank(ascending=False)).sort_values("r").head(50)
    print(f"\n== composition of the BAG8 top 50 (out-of-fold): artefacts {int(top['artefact'].sum())}; 2-sulfonylpyrimidines {int(top['sulf'].sum())}; with a close training analog {int(top['nn_close'].sum())}; artefacts among those with a close analog {int((top['artefact'] * top['nn_close']).sum())} of {int(top['nn_close'].sum())}")
    print("\n== PRE-DECLARED READING (E104), descriptive; nothing adopted ==")
    if "without both" in res and res["without both"][0] >= MIN_N and "full pool" in res:
        n_, d, ci = res["without both"]
        verdict = "H SUPPORTED (excess disappears)" if d <= H_TRUE else ("H NOT SUPPORTED (excess remains)" if d >= H_FALSE else "INCONCLUSIVE")
        print(f"   full pool {100 * res['full pool'][1]:+.1f} pp; without both {100 * d:+.1f} pp [{100 * ci[0]:+.1f}, {100 * ci[1]:+.1f}] (n {n_}); rule: <= {100 * H_TRUE:+.0f} pp supports H, >= {100 * H_FALSE:+.0f} pp does not  ->  {verdict}")
    else:
        print(f"   restricted pool smaller than {MIN_N} or missing: no verdict")


if __name__ == "__main__":
    main()
