#!/usr/bin/env python
"""
E126 (declared in docs/experiment_log.md BEFORE it is run): are the other-amide members of the sulfonylpyrimidine series (Kv7.2-inactive, over-scored in E121: BAG8 median percentile 0.93) usable as hard negatives?
Group: OTH only (5-Cl-2-sulfonylpyrimidine-4-carboxamides with a non-thiadiazole amide), AID 2239 inactive, not in the dev HTS (28 in E121). The reactive non-series family (ACT) is NOT used (it was not over-scored). Reference: 3,000 random non-dev primary inactives, not 2-X-pyrimidines. Model: C2 fitted on the dev HTS.
Folds: the OTH compounds are split in two by Butina 0.50 clusters (balanced). For each fold C2 is refitted on dev + the OTHER fold's OTH compounds as extra negatives; the held fold and the reference are re-scored with the refitted model.
H1: median paired percentile drop of the held-out compounds >= 0.15.
H2: dev OOF AUC cost <= 0.01 (5 random group-fold assignments, extra negatives always in training; mean).
H3 (guard, new): C2 refitted on dev + ALL OTH negatives; AUC of the non-dev confirmed clean openers (E78 group P, dev structures removed) vs the reference must not fall by more than 0.01 against the unmodified C2.
H4 (guard, new): the same refit must not push more than 10 % of the P compounds below the 5th percentile of the reference score distribution beyond where they were (share-below-5th-percentile increase <= 0.05).
ADOPT only if H1, H2, H3 and H4. Adoption would mean OTH inactives added as training negatives (HTS inactives, within the frozen roles) in the next final refit; nothing else changes.
Fixed before running: n >= 20 evaluable OTH compounds (else CANNOT BE RESOLVED). Predictions: H1 met ~55%; H2 met ~85%; H3 met ~75%; H4 met ~85%; adopt ~30%.
Usage: python scripts\\e126_oth_hard_negatives.py [--workers 8] [--quick]
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from sklearn.metrics import roc_auc_score

from chem_utils import standardize
from chembl_variant_eval import vstack
from common import DIRS, ensure_directories
from company_eval import butina
from e121_reactive_negatives import PYR, SERIES, TDA, lg, pct_in
from pubchem_kcnq2_fetch import outcome, table
from train_hts_models import compute_features
from transfer_chembl_test import SEED, dev_features, fit, matrix

RDLogger.DisableLog("rdApp.*")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--n-ref", type=int, default=3000)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    ensure_directories()
    R, P = DIRS["reports"], DIRS["processed"]
    ext = R.parent / "data" / "external" / "pubchem"
    par = dict(json.loads((R / "hts_final_candidate.json").read_text())["params"])
    if a.quick:
        par["iters"] = min(par["iters"], 30)
    raw = table(2239, ext)
    raw["out"] = outcome(raw)
    raw["cid"] = pd.to_numeric(raw["PUBCHEM_CID"], errors="coerce")
    raw = raw.dropna(subset=["cid"]).drop_duplicates("cid")
    smi_col = [c for c in raw.columns if "SMILES" in c.upper()][0]
    sp = pd.read_csv(P / "hts_split.csv")
    dev = sp[sp["split"] == "dev"].reset_index(drop=True)
    y = dev["label"].to_numpy().astype(int)
    devset = set(dev["smiles_std"].dropna())

    def std(s):
        m = standardize(s) if isinstance(s, str) else None
        return Chem.MolToSmiles(m) if m is not None else None

    oth = []
    for s, o in zip(raw[smi_col], raw["out"]):
        if o == "inactive" and isinstance(s, str) and "S" in s:
            m = Chem.MolFromSmiles(s)
            if m is not None and m.HasSubstructMatch(SERIES) and not m.HasSubstructMatch(TDA):
                t = std(s)
                if t is not None and t not in devset:
                    oth.append(t)
    oth = sorted(set(oth))
    print(f"OTH inactive, non-dev: {len(oth)}")
    if len(oth) < 20:
        print("fewer than 20: CANNOT BE RESOLVED")
        return
    inact = raw[raw["out"] == "inactive"].sample(n=min(40000, int((raw["out"] == "inactive").sum())), random_state=SEED)
    ref = []
    for s in inact[smi_col]:
        m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
        if m is None or m.HasSubstructMatch(PYR):
            continue
        t = std(s)
        if t is not None and t not in devset:
            ref.append(t)
        if len(ref) >= a.n_ref:
            break
    sc = pd.read_csv(R / "e78_scores.csv")
    sc = sc[sc["group"] == "P"]
    pos = sorted({t for t in (std(s) for s in sc["smi"]) if t is not None and t not in devset})
    print(f"reference {len(ref)}; non-dev confirmed clean openers P: {len(pos)}")
    counts, desc = dev_features(dev, a.workers)
    keep = np.where((counts > 0).sum(axis=0) >= 10)[0]
    X = matrix(counts, desc, keep)
    feats = lambda smi: matrix(*compute_features(list(smi), a.workers), keep)
    Xg, Xr, Xp = feats(oth), feats(ref), feats(pos)
    c2 = fit(X, y, par)
    sr0, sg0, sp0 = (lg(c2.predict_proba(M)[:, 1]) for M in (Xr, Xg, Xp))
    pg0 = pct_in(sr0)(sg0)
    print(f"baseline C2: OTH median percentile {np.median(pg0):.3f}; AUC P vs reference {roc_auc_score(np.r_[np.ones(len(pos)), np.zeros(len(ref))], np.r_[sp0, sr0]):.4f}")
    lab, _ = butina(list(oth), 0.5)
    order = sorted(np.unique(lab), key=lambda c: -np.sum(lab == c))
    fold, load = np.zeros(len(oth), int), [0, 0]
    for c in order:
        k = int(np.argmin(load))
        fold[lab == c] = k
        load[k] += int(np.sum(lab == c))
    print(f"clusters {len(order)}; fold sizes {load}")
    drops = np.full(len(oth), np.nan)
    for k in (0, 1):
        tr, te = np.where(fold != k)[0], np.where(fold == k)[0]
        if len(tr) == 0 or len(te) == 0:
            continue
        m2 = fit(vstack(X, Xg[tr]), np.r_[y, np.zeros(len(tr), int)], par)
        drops[te] = pg0[te] - pct_in(lg(m2.predict_proba(Xr)[:, 1]))(lg(m2.predict_proba(Xg[te])[:, 1]))
    dm = float(np.nanmedian(drops))
    h1 = dm >= 0.15
    print(f"H1 median paired percentile drop of held-out OTH compounds: {dm:+.3f} (needs >= 0.15): {'MET' if h1 else 'NOT MET'}")
    gcol = [x for x in dev.columns if "cluster" in x.lower()]
    groups = pd.factorize(dev[gcol[0]])[0] if gcol else pd.factorize(dev["smiles_std"])[0]
    ug = np.unique(groups)
    Xa = vstack(X, Xg)
    ya = np.r_[y, np.zeros(len(oth), int)]
    costs = []
    for sd_ in range(5):
        rg = np.random.default_rng(SEED + 13 * sd_)
        gfold = dict(zip(rg.permutation(ug), np.arange(len(ug)) % 5))
        fo = np.array([gfold[v] for v in groups])
        o0, o1 = np.zeros(len(y)), np.zeros(len(y))
        for f5 in range(5):
            te, tr = np.where(fo == f5)[0], np.where(fo != f5)[0]
            o0[te] = fit(X[tr], y[tr], par).predict_proba(X[te])[:, 1]
            idx = np.r_[tr, len(y) + np.arange(len(oth))]
            o1[te] = fit(Xa[idx], ya[idx], par).predict_proba(X[te])[:, 1]
        costs.append(roc_auc_score(y, o0) - roc_auc_score(y, o1))
        print(f"  assignment {sd_}: dev OOF AUC cost {costs[-1]:+.4f}")
    cm = float(np.mean(costs))
    h2 = cm <= 0.01
    print(f"H2 mean dev OOF AUC cost {cm:+.4f} (needs <= 0.01): {'MET' if h2 else 'NOT MET'}")
    mall = fit(Xa, ya, par)
    sr1, sp1 = lg(mall.predict_proba(Xr)[:, 1]), lg(mall.predict_proba(Xp)[:, 1])
    lab01 = np.r_[np.ones(len(pos)), np.zeros(len(ref))]
    a0, a1 = roc_auc_score(lab01, np.r_[sp0, sr0]), roc_auc_score(lab01, np.r_[sp1, sr1])
    h3 = (a0 - a1) <= 0.01
    print(f"H3 AUC P vs reference: {a0:.4f} -> {a1:.4f} (cost {a0 - a1:+.4f}, needs <= 0.01): {'MET' if h3 else 'NOT MET'}")
    b0, b1 = float(np.mean(sp0 < np.quantile(sr0, 0.05))), float(np.mean(sp1 < np.quantile(sr1, 0.05)))
    h4 = (b1 - b0) <= 0.05
    print(f"H4 share of P below the reference 5th percentile: {b0:.3f} -> {b1:.3f} (increase {b1 - b0:+.3f}, needs <= 0.05): {'MET' if h4 else 'NOT MET'}")
    ok = h1 and h2 and h3 and h4
    print("DECISION (as declared): " + ("ADOPT the OTH inactives as extra HTS negatives in the next final refit" if ok else "not adopted"))
    (R / "e126_result.json").write_text(json.dumps(dict(n_oth=len(oth), H1=bool(h1), H2=bool(h2), H3=bool(h3), H4=bool(h4), drop=dm, cost=cm, p_auc_before=a0, p_auc_after=a1, adopt=bool(ok)), indent=1))


if __name__ == "__main__":
    main()
