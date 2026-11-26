#!/usr/bin/env python
"""
E131 (declared in docs/experiment_log.md BEFORE it is run): does weighting the dev positives by confirmation strength make C2 order strength better without hurting hit recognition?
Arms (C2, same parameters as the frozen HTS model): BASE = unweighted; WSTR = dev positives that are CONFIRMED CLEAN (E93 tiers 2 and 3: active in 2287, not active in parental 2282) and have an AID 2287 'Percentage' get weight w = clip(Percentage / M, 0.5, 2.0), where M is the dev-confirmed median Percentage (29.2 in E93; recomputed and printed); all other dev positives (parental-active artefacts, inconclusive) and all negatives keep weight 1. Weights fixed now; no tuning.
Evaluation (non-dev, as E130): population = non-dev clean confirmed openers (P rule) with a Percentage; reference = 3,000 random non-dev primary inactives.
W1 strength ordering: Spearman(score, Percentage) among the non-dev positives, WSTR - BASE >= +0.05 with the paired cluster-bootstrap (Butina 0.50, 2,000 resamples) 95 % lower bound > 0.
W2 hit recognition: AUC of the non-dev positives vs the reference, WSTR >= BASE - 0.01.
W3 HTS cost: dev out-of-fold AUC (5 random group-fold assignments, 5 folds each, same fold assignments for both arms), mean cost BASE - WSTR <= 0.01.
ADOPT (as the weighting recipe for the next final refit) only if W1, W2 and W3. Otherwise not adopted.
Predictions: W1 ~25%; W2 ~80%; W3 ~85%; adopt ~20%. Limits: strength is the 2287 single-assay percentage, the same readout E93 found to be assay-specific (it did not rank ChEMBL potency), so a pass would mean 'orders screen strength', not 'ranks potency'; the weighted dev positives are the confirmed-clean ones (about 287); the other 189 dev positives (parental artefacts) keep weight 1.
Usage: python scripts\\e131_strength_weighting.py [--workers 8] [--quick]
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.base import clone
from sklearn.metrics import roc_auc_score

from common import DIRS, ensure_directories
from company_eval import butina
from e130_strength_recovery import auc, population, reference, setup
from potency_graded_eval import assign_tier
from train_hts_models import compute_features
from transfer_chembl_test import SEED, dev_features, fit, matrix


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--n-ref", type=int, default=3000)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    ensure_directories()
    R, raw, smi_col, dev, devcids, devset, par = setup(a.workers, a.quick)
    tier_all, med = assign_tier(raw, devcids)
    dev["tier"] = dev["cid"].map(raw.assign(tier=tier_all).set_index("cid")["tier"]).fillna(-1).astype(int)
    dev["pct"] = dev["cid"].map(raw.set_index("cid")["pct87"])
    y = dev["label"].to_numpy().astype(int)
    w = np.ones(len(dev))
    has = (y == 1) & dev["pct"].notna().to_numpy() & (dev["tier"].to_numpy() >= 2)
    w[has] = np.clip(dev.loc[has, "pct"].to_numpy() / med, 0.5, 2.0)
    print(f"dev-confirmed median Percentage {med:.1f}; positives {int(y.sum())}, confirmed clean with a Percentage (weighted) {int(has.sum())}; weights min {w[has].min():.2f}, median {np.median(w[has]):.2f}, max {w[has].max():.2f}")
    p = population(raw, smi_col, devcids, devset)
    ref = reference(raw, smi_col, devset, a.n_ref)
    print(f"non-dev positives {len(p)}; reference {len(ref)}")
    if len(p) < 40:
        print("READING: CANNOT BE RESOLVED (fewer than 40 non-dev positives)")
        return
    counts, desc = dev_features(dev, a.workers)
    keep = np.where((counts > 0).sum(axis=0) >= 10)[0]
    X = matrix(counts, desc, keep)
    feats = lambda s: matrix(*compute_features(list(s), a.workers), keep)
    Xp, Xr = feats(p["std"]), feats(ref)
    base = fit(X, y, par)
    try:
        clone(base).fit(X[:300], y[:300], sample_weight=np.ones(300))
    except Exception as e:
        raise SystemExit(f"PREFLIGHT FAILED: {type(base).__name__} cannot be cloned/fitted with sample_weight ({e}). Send this message; do not run further.")
    wstr = clone(base).fit(X, y, sample_weight=w)
    sb, sw = base.predict_proba(Xp)[:, 1], wstr.predict_proba(Xp)[:, 1]
    rb, rw = base.predict_proba(Xr)[:, 1], wstr.predict_proba(Xr)[:, 1]
    pct = p["pct87"].to_numpy(float)
    lab, _ = butina(list(p["std"]), 0.5)
    ucl = np.unique(lab)
    rng = np.random.default_rng(SEED)
    d_rho = spearmanr(sw, pct)[0] - spearmanr(sb, pct)[0]
    bs = []
    for _ in range(a.n_boot):
        idx = np.concatenate([np.where(lab == c)[0] for c in rng.choice(ucl, size=len(ucl), replace=True)])
        bs.append(spearmanr(sw[idx], pct[idx])[0] - spearmanr(sb[idx], pct[idx])[0])
    lo = float(np.nanpercentile(bs, 2.5))
    w1 = d_rho >= 0.05 and lo > 0
    print(f"W1 Spearman with Percentage: BASE {spearmanr(sb, pct)[0]:+.3f}, WSTR {spearmanr(sw, pct)[0]:+.3f}; difference {d_rho:+.3f} (lower bound {lo:+.3f}; needs >= +0.05 and > 0): {'MET' if w1 else 'NOT MET'}")
    ab, aw = auc(sb, rb), auc(sw, rw)
    w2 = aw >= ab - 0.01
    print(f"W2 AUC non-dev positives vs reference: BASE {ab:.4f}, WSTR {aw:.4f} (needs WSTR >= BASE - 0.01): {'MET' if w2 else 'NOT MET'}")
    gcol = [x for x in dev.columns if "cluster" in x.lower()]
    groups = pd.factorize(dev[gcol[0]])[0] if gcol else pd.factorize(dev["smiles_std"])[0]
    ug = np.unique(groups)
    costs = []
    for sd_ in range(5):
        rg = np.random.default_rng(SEED + 13 * sd_)
        gfold = dict(zip(rg.permutation(ug), np.arange(len(ug)) % 5))
        fo = np.array([gfold[v] for v in groups])
        o0, o1 = np.zeros(len(y)), np.zeros(len(y))
        for f5 in range(5):
            te, tr = np.where(fo == f5)[0], np.where(fo != f5)[0]
            o0[te] = clone(base).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
            o1[te] = clone(base).fit(X[tr], y[tr], sample_weight=w[tr]).predict_proba(X[te])[:, 1]
        costs.append(roc_auc_score(y, o0) - roc_auc_score(y, o1))
        print(f"  assignment {sd_}: dev OOF AUC cost {costs[-1]:+.4f}")
    cm = float(np.mean(costs))
    w3 = cm <= 0.01
    print(f"W3 mean dev OOF AUC cost {cm:+.4f} (needs <= 0.01): {'MET' if w3 else 'NOT MET'}")
    ok = w1 and w2 and w3
    print("DECISION (as declared): " + ("ADOPT the strength weighting recipe for the next final refit" if ok else "not adopted"))
    (R / "e131_result.json").write_text(json.dumps(dict(W1=bool(w1), W2=bool(w2), W3=bool(w3), d_rho=float(d_rho), auc_base=float(ab), auc_wstr=float(aw), cost=cm, adopt=bool(ok))))


if __name__ == "__main__":
    main()
