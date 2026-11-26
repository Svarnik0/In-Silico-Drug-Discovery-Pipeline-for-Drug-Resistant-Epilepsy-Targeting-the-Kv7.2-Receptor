#!/usr/bin/env python
"""
E142 (declared in docs/experiment_log.md BEFORE it is run): does a two-stage triage (stage 1 BAG8 picks the likely actives, stage 2 re-ranks that tier with a property-based potency score) put stronger hits higher without hurting the separation of hits from inactives? Evidence that motivates it: property baselines beat BAG8 on potency (E132b: PROPCH +0.347, B0 +0.340, BAG8 +0.223 pooled) and BAG8 rewards strength only weakly (E130: strong-vs-weak AUC gap +0.059, Spearman about 0.12). Evaluation only; BAG8 is not changed.
Data (as E130, plus the E133 lesson): non-dev clean confirmed openers with a 2287 Percentage (E78 P rule; dev removed by CID and by SMILES) and the 3,000-compound non-dev reference of inactives, both with every compound whose InChIKey block is in the dev set dropped. Series members are kept (descriptively also reported with the sulfonylpyrimidine series removed).
Scores: BAG8 (8 bags, fitted on dev). PROP_POT = ridge regression (alpha 10, standardised RDKit properties from gc_v2_decoys.props) fitted on the DEV confirmed-clean positives that have a Percentage (E93 tier >= 2) to predict Percentage; no non-dev information is used. Stage 1 tier = top 10 % of the pooled (positives + reference) BAG8 ranking. Stage 2 score S2 = z(BAG8) + z(PROP_POT), z over the tier, equal weights fixed now.
Gates (all four needed for TRIAGE HELPS): T1 strength: Spearman(S2, Percentage) minus Spearman(BAG8, Percentage) among the tier positives >= +0.08 with cluster-bootstrap (Butina 0.50, 2,000 resamples) lower bound > 0. T2 no loss of separation: AUC of tier positives vs tier reference for S2 >= that of BAG8 - 0.02. T3 potency-specific: the T1 gain with PROP_POT replaced by a ridge fitted on permuted Percentages (same training rows, 10 permutations, mean) is <= the T1 gain - 0.05. T4 lipophilicity guard: median Crippen logP of the top half of the tier positives by S2 is not more than 0.5 above that of the top half by BAG8.
Reading: TRIAGE HELPS if T1-T4; NOT SHOWN otherwise; CANNOT BE RESOLVED if fewer than 40 positives fall in the tier or fewer than 100 dev positives with a Percentage are available. Descriptive: Spearman of PROP_POT alone with Percentage among all non-dev positives (and among the tier), share of STRONG (Percentage >= 29.2) in the top half of the tier positives by S2 vs by BAG8, property medians of both top halves, the same with the sulfonylpyrimidine series removed.
Predictions: T1 met ~35 %; T2 met ~75 %; T3 met ~60 % (given T1); T4 met ~45 %; TRIAGE HELPS ~15 %.
Limits: Percentage is a single-concentration screening readout (noisy, not a potency); property trends can be lipophilicity trends (T4 guards the most obvious case); the tier positives are a selected subset (those BAG8 already ranks high); one train/test split by dev vs non-dev; no multiplicity correction across the four gates (all are needed, so this is conservative).
Usage: python scripts\\e142_two_stage_triage.py [--workers 8] [--n-boot 2000] [--quick]
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Crippen
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from bagged_c2 import bag_logit, fit_bag
from common import ensure_directories
from company_eval import butina
from e130_strength_recovery import STRONG_CUT, population, reference, setup, std
from e133_overlap_audit import key14
from gc_v2_decoys import props
from potency_graded_eval import assign_tier
from train_hts_models import compute_features
from transfer_chembl_test import SEED, dev_features, matrix

ALPHA, DELTA_RHO, TOL_AUC, LOGP_MAX, N_PERM = 10.0, 0.08, 0.02, 0.5, 10


def zs(v):
    sd = np.std(v)
    return (v - np.mean(v)) / (sd if sd > 0 else 1.0)


def rho(a, b):
    return float(spearmanr(a, b)[0])


def ridge_score(Xtr, ytr, Xte):
    sc = StandardScaler().fit(Xtr)
    return Ridge(alpha=ALPHA).fit(sc.transform(Xtr), ytr).predict(sc.transform(Xte))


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
    has = (y == 1) & dev["pct"].notna().to_numpy() & (dev["tier"].to_numpy() >= 2)
    print(f"dev positives with a Percentage (tier >= 2): {int(has.sum())}")
    if has.sum() < 100:
        print("READING: CANNOT BE RESOLVED (fewer than 100 dev positives with a Percentage)")
        return
    devkeys = {k for k in (key14(s) for s in dev["smiles_std"].dropna().unique()) if k}
    p = population(raw, smi_col, devcids, devset)
    p = p[[key14(s) not in devkeys for s in p["std"]]].reset_index(drop=True)
    ref = [s for s in reference(raw, smi_col, devset, a.n_ref) if key14(s) not in devkeys]
    print(f"non-dev positives (block-clean) {len(p)}; reference {len(ref)}")
    counts, desc = dev_features(dev, a.workers)
    keep = np.where((counts > 0).sum(axis=0) >= 10)[0]
    X = matrix(counts, desc, keep)
    feats = lambda s: matrix(*compute_features(list(s), a.workers), keep)
    bag = fit_bag(X, y, par, n=3 if a.quick else 8)
    bp, br = bag_logit(bag, feats(p["std"])), bag_logit(bag, feats(ref))
    Ptr = props(list(dev.loc[has, "smiles_std"]))
    ytr = dev.loc[has, "pct"].to_numpy(float)
    pp, pr = props(list(p["std"])), props(list(ref))
    pot_p = ridge_score(Ptr, ytr, pp)
    pct = p["pct87"].to_numpy(float)
    print(f"PROP_POT alone: Spearman with Percentage among all non-dev positives {rho(pot_p, pct):+.3f}; BAG8 {rho(bp, pct):+.3f}")
    pooled = np.r_[bp, br]
    thr = np.quantile(pooled, 0.90)
    tp, tr_ = bp >= thr, br >= thr
    n_tp = int(tp.sum())
    print(f"stage 1 tier (top 10 % of pooled by BAG8): {n_tp} positives, {int(tr_.sum())} reference compounds")
    if n_tp < 40:
        print("READING: CANNOT BE RESOLVED (fewer than 40 positives in the tier)")
        return
    pot_r = ridge_score(Ptr, ytr, pr)
    rng = np.random.default_rng(SEED)
    perm_pots = [ridge_score(Ptr, rng.permutation(ytr), pp) for _ in range(N_PERM)], [ridge_score(Ptr, rng.permutation(ytr), pr) for _ in range(N_PERM)]
    # (permutation scores for reference are not needed for gates; kept for symmetry)

    def stage2(bp_t, bt, pot_t, pot_rt):
        z_b = zs(np.r_[bp_t, bt])
        z_p = zs(np.r_[pot_t, pot_rt])
        return (z_b + z_p)[: len(bp_t)], (z_b + z_p)[len(bp_t):]

    s2p, s2r = stage2(bp[tp], br[tr_], pot_p[tp], pot_r[tr_])
    pc, bpt = pct[tp], bp[tp]
    g_rho = rho(s2p, pc) - rho(bpt, pc)
    lab, _ = butina(list(p.loc[tp, "std"]), 0.5)
    ucl = np.unique(lab)
    mem = {c: np.where(lab == c)[0] for c in ucl}
    bs = []
    for _ in range(a.n_boot):
        ix = np.concatenate([mem[c] for c in rng.choice(ucl, size=len(ucl), replace=True)])
        bs.append(rho(s2p[ix], pc[ix]) - rho(bpt[ix], pc[ix]))
    lo = float(np.nanpercentile(bs, 2.5))
    t1 = g_rho >= DELTA_RHO and lo > 0
    print(f"T1 Spearman with Percentage among tier positives: BAG8 {rho(bpt, pc):+.3f}, S2 {rho(s2p, pc):+.3f}; gain {g_rho:+.3f} (lower bound {lo:+.3f}; needs >= +{DELTA_RHO} and > 0): {'MET' if t1 else 'NOT MET'}")
    yy = np.r_[np.ones(len(bpt)), np.zeros(int(tr_.sum()))]
    a_b, a_s = roc_auc_score(yy, np.r_[bpt, br[tr_]]), roc_auc_score(yy, np.r_[s2p, s2r])
    t2 = a_s >= a_b - TOL_AUC
    print(f"T2 tier AUC positives vs reference: BAG8 {a_b:.3f}, S2 {a_s:.3f} (needs S2 >= BAG8 - {TOL_AUC}): {'MET' if t2 else 'NOT MET'}")
    gains = []
    for k in range(N_PERM):
        zb = zs(np.r_[bp[tp], br[tr_]])[: n_tp]
        zq = zs(np.r_[perm_pots[0][k][tp], perm_pots[1][k][tr_]])[: n_tp]
        gains.append(rho(zb + zq, pc) - rho(bpt, pc))
    g_perm = float(np.mean(gains))
    t3 = g_perm <= g_rho - 0.05
    print(f"T3 permuted-Percentage ridge: mean gain {g_perm:+.3f} vs real {g_rho:+.3f} (needs permuted <= real - 0.05): {'MET' if t3 else 'NOT MET'}")
    logp = np.array([Crippen.MolLogP(Chem.MolFromSmiles(s)) for s in p.loc[tp, "std"]])
    half = n_tp // 2
    top_s2, top_b = np.argsort(-s2p)[:half], np.argsort(-bpt)[:half]
    d_logp = float(np.median(logp[top_s2]) - np.median(logp[top_b]))
    t4 = d_logp <= LOGP_MAX
    print(f"T4 median logP of the top half of the tier positives: by S2 {np.median(logp[top_s2]):.2f}, by BAG8 {np.median(logp[top_b]):.2f}; difference {d_logp:+.2f} (needs <= +{LOGP_MAX}): {'MET' if t4 else 'NOT MET'}")
    strong = pc >= STRONG_CUT
    print(f"descriptive: STRONG share in the top half by S2 {strong[top_s2].mean():.2f}, by BAG8 {strong[top_b].mean():.2f}, whole tier {strong.mean():.2f}")
    ns = ~p.loc[tp, "series"].to_numpy()
    if ns.sum() >= 20:
        print(f"descriptive, series removed (n {int(ns.sum())}): Spearman BAG8 {rho(bpt[ns], pc[ns]):+.3f}, S2 {rho(s2p[ns], pc[ns]):+.3f}")
    ok = t1 and t2 and t3 and t4
    print("\nREADING (as declared): " + ("TRIAGE HELPS" if ok else "NOT SHOWN"))
    (R / "e142_result.json").write_text(json.dumps(dict(T1=bool(t1), T2=bool(t2), T3=bool(t3), T4=bool(t4), gain=g_rho, lo=lo, auc_b=float(a_b), auc_s=float(a_s), perm=g_perm, dlogp=d_logp, ok=bool(ok))))


if __name__ == "__main__":
    main()
