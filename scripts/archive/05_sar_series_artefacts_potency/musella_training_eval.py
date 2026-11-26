#!/usr/bin/env python
"""
E83: does adding the Musella 2022 retigabine-analogue series (26 labelled compounds, reports/e81_musella_compounds.csv) to the training data help or harm BAG8?
Declared in docs/experiment_log.md BEFORE it is run. Frozen C2 parameters (reports/hts_final_candidate.json). Variants: BASE = dev HTS only (as everywhere); +M(R) = dev HTS plus the Musella compounds each replicated R times (primary R = 20; sensitivity R = 5 and 100, reported, never selected from).
Checks: G1 HTS discrimination (P vs R of E78, dev removed), G2 within-series AUC on S_G and S_A, T-split (train Table 1 -> test Table 2 and the reverse; n tiny, descriptive).
Usage: python scripts/musella_training_eval.py [--workers 8] [--n-boot 5000] [--quick]
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from bagged_c2 import bag_logit, fit_bag
from common import DIRS, ensure_directories
from gc_v2_decoys import props
from train_hts_models import compute_features
from transfer_chembl_test import SEED, dev_features, matrix

RDLogger.DisableLog("rdApp.*")
T2_IDS = {"25", "26", "27", "28", "31", "59", "60", "67", "68"}


def load_panel(R, f):
    d = pd.read_csv(R / f, dtype=str, keep_default_na=False)
    d = d[d["label"].isin(["A", "I"])].copy()
    d["y"] = (d["label"] == "A").astype(int)
    return d.groupby("inchikey").agg(smiles=("smiles", "first"), y=("y", "max"), compound=("compound", lambda s: ",".join(s))).reset_index()


def auc(y, s):
    return float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else np.nan


def paired_boot(y, a, b, n, rng):
    """95% interval of AUC(b) - AUC(a), stratified bootstrap of compounds"""
    ia, ib = np.where(y == 1)[0], np.where(y == 0)[0]
    out = []
    for _ in range(n):
        ix = np.concatenate([rng.choice(ia, len(ia)), rng.choice(ib, len(ib))])
        out.append(roc_auc_score(y[ix], b[ix]) - roc_auc_score(y[ix], a[ix]))
    return np.percentile(out, [2.5, 97.5])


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
    nb = 3 if a.quick else 8
    sp = pd.read_csv(P_ / "hts_split.csv")
    dev = sp[sp["split"] == "dev"].reset_index(drop=True)
    ydev = dev["label"].to_numpy().astype(int)
    counts, desc = dev_features(dev, a.workers)
    keep = np.where((counts > 0).sum(axis=0) >= 10)[0]
    X = matrix(counts, desc, keep)

    mus = load_panel(R, "e81_musella_compounds.csv")
    cc, dd = compute_features(list(mus["smiles"]), a.workers)
    Xm = matrix(cc, dd, keep)
    ym = mus["y"].to_numpy()
    is_t2 = np.array([any(c in T2_IDS for c in cs.split(",")) for cs in mus["compound"]])
    print(f"Musella: {len(mus)} labelled compounds ({int(ym.sum())} A / {int((1 - ym).sum())} I); Table 2 part {int(is_t2.sum())} ({int(ym[is_t2].sum())} A / {int((1 - ym[is_t2]).sum())} I), Table 1 part {int((~is_t2).sum())}")

    # evaluation sets
    panels = {}
    for tag, f in (("S_G", "e75_compounds.csv"), ("S_A", "e77b_amato_compounds.csv")):
        p = load_panel(R, f)
        c, d_ = compute_features(list(p["smiles"]), a.workers)
        panels[tag] = (p["y"].to_numpy(), matrix(c, d_, keep))
    g = pd.read_csv(R / "e78_scores.csv")
    g = g[g["group"].isin(["P", "R"])].reset_index(drop=True)
    cg, dg = compute_features(list(g["smi"]), a.workers)
    Xg = matrix(cg, dg, keep)
    yg = (g["group"] == "P").astype(int).to_numpy()
    print(f"E78 P vs R after dev removal: {int(yg.sum())} P, {int((1 - yg).sum())} R")

    def variant(Xtr_extra, ytr_extra, R_rep):
        if Xtr_extra is None:
            return fit_bag(X, ydev, par, n=nb)
        Xa = np.vstack([X] + [Xtr_extra] * R_rep)
        ya = np.concatenate([ydev] + [ytr_extra] * R_rep)
        return fit_bag(Xa, ya, par, n=nb)

    rng = np.random.default_rng(SEED)
    base = variant(None, None, 0)
    sc = lambda m, Xe: bag_logit(m, Xe)
    base_s = {"P_R": sc(base, Xg), **{t: sc(base, v[1]) for t, v in panels.items()}, "Mus": sc(base, Xm)}
    print(f"\nBASE BAG8: P vs R {auc(yg, base_s['P_R']):.3f}; S_G {auc(panels['S_G'][0], base_s['S_G']):.3f}; S_A {auc(panels['S_A'][0], base_s['S_A']):.3f}; Musella (E81 baseline, not a test of the variants) {auc(ym, base_s['Mus']):.3f}")
    summary = {}
    for Rrep in (20, 5, 100):
        mv = variant(Xm, ym, Rrep)
        s = {"P_R": sc(mv, Xg), **{t: sc(mv, v[1]) for t, v in panels.items()}}
        tag = "PRIMARY" if Rrep == 20 else "sensitivity"
        print(f"\n== +M with each Musella compound replicated {Rrep}x ({tag}) ==")
        d_pr = auc(yg, s["P_R"]) - auc(yg, base_s["P_R"])
        ci = paired_boot(yg, base_s["P_R"], s["P_R"], a.n_boot, rng)
        print(f"   G1 HTS P vs R: {auc(yg, s['P_R']):.3f} (base {auc(yg, base_s['P_R']):.3f}), diff {d_pr:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}]")
        g2 = {}
        for t, (yt, _) in panels.items():
            dd_ = auc(yt, s[t]) - auc(yt, base_s[t])
            ci2 = paired_boot(yt, base_s[t], s[t], a.n_boot, rng)
            g2[t] = dd_
            print(f"   G2 {t}: {auc(yt, s[t]):.3f} (base {auc(yt, base_s[t]):.3f}), diff {dd_:+.3f} [{ci2[0]:+.3f}, {ci2[1]:+.3f}]")
        # Table-split (descriptive)
        for name, trn, tst in (("Table 1 -> Table 2", ~is_t2, is_t2), ("Table 2 -> Table 1", is_t2, ~is_t2)):
            mt = variant(Xm[trn], ym[trn], Rrep)
            st = sc(mt, Xm[tst])
            bt = base_s["Mus"][tst]
            print(f"   T-split {name}: n {int(tst.sum())} ({int(ym[tst].sum())} A / {int((1 - ym[tst]).sum())} I), +M {auc(ym[tst], st):.3f} vs BASE {auc(ym[tst], bt):.3f}")
            summary[(Rrep, name)] = (auc(ym[tst], st), auc(ym[tst], bt))
        summary[(Rrep, "G1")], summary[(Rrep, "G2")] = d_pr, g2
    d_pr, g2 = summary[(20, "G1")], summary[(20, "G2")]
    g1ok = d_pr >= -0.02
    g2ok = all(v >= -0.05 for v in g2.values())
    t12, b12 = summary[(20, "Table 1 -> Table 2")]
    benefit = t12 >= 0.75 and t12 - b12 >= 0.15
    if not (g1ok and g2ok):
        v = "HARMFUL / not adopted (a no-harm gate failed)"
    elif benefit:
        v = "no harm; consistent with benefit on the Table 1 -> Table 2 split (n = 8, not statistically testable); candidate only, needs its own confirmation"
    else:
        v = "no harm, no benefit shown"
    print(f"\n== PRE-DECLARED READING (E83), primary R = 20 ==\n   G1 (HTS P vs R diff >= -0.02): {g1ok}   G2 (S_G and S_A diff >= -0.05 each): {g2ok}   benefit (T1->T2 AUC >= 0.75 and +0.15 over base): {benefit}\n   {v}\nNothing adopted; Musella is now training data for the +M variants and is no longer a test series for them.")


if __name__ == "__main__":
    main()
