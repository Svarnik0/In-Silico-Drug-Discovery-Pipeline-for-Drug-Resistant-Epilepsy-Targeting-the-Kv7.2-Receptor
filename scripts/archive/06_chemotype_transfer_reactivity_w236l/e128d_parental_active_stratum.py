#!/usr/bin/env python
"""
E128d (declared in docs/experiment_log.md BEFORE it is run): does the W236L-retained gap of E128c (-0.091 [-0.183, -0.011], 39 retained) replicate in the compounds the E128 rules EXCLUDED because they are parental-active (AID 2282)? E154 found 26 retained compounds that fail only the parental filter (39 -> 65 if relaxed). Parental-active compounds act in cells without KCNQ2 (nonspecific, endogenous channels or flux artefact) but these are also active in W236L patch clamp, so they are scored as a SEPARATE stratum and never pooled into the E128c gap.
Population B (this test): primary active (2239), confirmed (2287 active), PARENTAL-ACTIVE (2282 active), tested in the W236L screen (2558), sulfonylpyrimidine series removed, duplicates removed (standardised SMILES; compounds already in the E128c population A keep their A label). RETAINED = active in 2558, LOST = inactive in 2558. Population A is rebuilt exactly as E128c (parental-clean) and scored in the same run as a sanity check (its pooled gap must reproduce -0.091; its bootstrap interval will differ because clusters are formed over all compounds).
Scores (as E128c): DEV compounds with a dev row and dev inactives: 5-fold group cross-validated OUT-OF-FOLD C2 (groups = dev cluster column, seed 2026); NON-DEV compounds and 3,000 random non-dev inactives: C2 fitted on all dev. Each compound's percentile is taken within ITS stratum's reference (DEV: out-of-fold dev inactives; NON-DEV: the 3,000 non-dev inactives). GAP_B = mean percentile(RETAINED_B) - mean percentile(LOST_B); cluster bootstrap (Butina 0.50 over all compounds A+B, 2,000 resamples, B indices only).
Reading (fixed now): needs >= 20 RETAINED in B, else CANNOT BE RESOLVED. REPLICATES if GAP_B <= -0.05 and the bootstrap upper bound < 0; DIRECTION ONLY if GAP_B <= -0.05 but the upper bound >= 0; NO GAP if GAP_B >= -0.02; UNRESOLVED otherwise (-0.05 < GAP_B < -0.02).
Descriptive (no gate): GAP by stratum (DEV/NON-DEV) within B; mean percentile of RETAINED and LOST in B vs in A; AUC of RETAINED vs LOST directly in B; pooled A+B gap with cluster bootstrap (not a gate; mixes populations with different artefact risk).
Predictions: REPLICATES ~25 %; DIRECTION ONLY ~30 %; UNRESOLVED ~20 %; NO GAP ~20 %; CANNOT BE RESOLVED ~5 %. Reasoning: E128c had -0.068 (dev) and -0.122 (non-dev); parental-active compounds are promiscuous and the HTS-trained model may rank them differently from parental-clean ones.
Limits: parental activity weakens the 'real KCNQ2 retained activity' label; 26 retained compounds give a wide interval (about +-0.1); same screen, so not independent of the HTS source; nothing is trained or adopted.
Usage: python scripts\\e128d_parental_active_stratum.py [--workers 8] [--quick]
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from rdkit import Chem

from common import DIRS, ensure_directories
from company_eval import butina
from e121_reactive_negatives import SERIES, pct_in
from e130_strength_recovery import reference, setup, std
from train_hts_models import compute_features
from transfer_chembl_test import SEED, dev_features, fit, matrix


def gap(pct, ret, idx=None):
    if idx is not None:
        pct, ret = pct[idx], ret[idx]
    if ret.sum() < 2 or (~ret).sum() < 2:
        return np.nan
    return float(pct[ret].mean() - pct[~ret].mean())


def reading(g, hi, n_ret):
    if n_ret < 20:
        return "CANNOT BE RESOLVED"
    if g <= -0.05 and hi < 0:
        return "REPLICATES"
    if g <= -0.05:
        return "DIRECTION ONLY"
    if g >= -0.02:
        return "NO GAP"
    return "UNRESOLVED"


def boot(pct, ret, mask, lab, n_boot):
    ucl = np.unique(lab)
    mem = {c: np.where(lab == c)[0] for c in ucl}
    rng = np.random.default_rng(SEED)
    bs = []
    for _ in range(n_boot):
        idx = np.concatenate([mem[c] for c in rng.choice(ucl, size=len(ucl), replace=True)])
        v = gap(pct, ret, idx[mask[idx]])
        if not np.isnan(v):
            bs.append(v)
    return tuple(np.percentile(bs, [2.5, 97.5])) if bs else (np.nan, np.nan)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--n-ref", type=int, default=3000)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    ensure_directories()
    R, raw, smi_col, dev, devcids, devset, par = setup(a.workers, a.quick)
    y = dev["label"].to_numpy().astype(int)
    base = raw["out"].eq("active") & raw["r87"].eq("active") & raw["r58"].notna()
    pa = raw[base & ~raw["r82"].eq("active")].copy()
    pb = raw[base & raw["r82"].eq("active")].copy()
    pa["pop"], pb["pop"] = "A", "B"
    p = pd.concat([pa, pb])
    p["std"] = [std(s) for s in p[smi_col]]
    p = p[p["std"].notna()].drop_duplicates("std")
    p["series"] = [bool(Chem.MolFromSmiles(s) is not None and Chem.MolFromSmiles(s).HasSubstructMatch(SERIES)) for s in p[smi_col]]
    p = p[~p["series"]].reset_index(drop=True)
    first_row = {}
    for i, s in enumerate(dev["smiles_std"]):
        if isinstance(s, str) and s not in first_row:
            first_row[s] = i
    p["dev_row"] = [first_row.get(s, -1) for s in p["std"]]
    p["is_dev"] = (p["dev_row"] >= 0) | p["cid"].isin(devcids)
    pdv = p[p["is_dev"] & (p["dev_row"] >= 0)].copy()
    pnd = p[~p["is_dev"]].copy()
    for nm, d_ in (("A (parental-clean, as E128c)", p[p["pop"] == "A"]), ("B (parental-active)", p[p["pop"] == "B"])):
        print(f"population {nm}: {len(d_)} compounds, RETAINED {int((d_['r58'] == 'active').sum())}")
    print(f"scored: DEV {len(pdv)}, NON-DEV {len(pnd)}; dropped (dev cid but no dev row) {int((p['is_dev'] & (p['dev_row'] < 0)).sum())}")
    counts, desc = dev_features(dev, a.workers)
    keep = np.where((counts > 0).sum(axis=0) >= 10)[0]
    X = matrix(counts, desc, keep)
    gcol = [x for x in dev.columns if "cluster" in x.lower()]
    groups = pd.factorize(dev[gcol[0]])[0] if gcol else pd.factorize(dev["smiles_std"])[0]
    ug = np.unique(groups)
    rg = np.random.default_rng(SEED)
    gfold = dict(zip(rg.permutation(ug), np.arange(len(ug)) % 5))
    fo = np.array([gfold[v] for v in groups])
    oof = np.zeros(len(y))
    for f5 in range(5):
        te, tr = np.where(fo == f5)[0], np.where(fo != f5)[0]
        oof[te] = fit(X[tr], y[tr], par).predict_proba(X[te])[:, 1]
        print(f"  fold {f5} done", flush=True)
    c2 = fit(X, y, par)
    ref = reference(raw, smi_col, devset, a.n_ref)
    feats = lambda s: matrix(*compute_features(list(s), a.workers), keep)
    s_ref, s_nd = c2.predict_proba(feats(ref))[:, 1], c2.predict_proba(feats(pnd["std"]))[:, 1]
    pct_dev = pct_in(oof[y == 0])(oof[pdv["dev_row"].to_numpy()])
    pct_nd = pct_in(s_ref)(s_nd)
    allp = pd.concat([pdv.assign(pct=pct_dev, stratum="DEV"), pnd.assign(pct=pct_nd, stratum="NONDEV")]).reset_index(drop=True)
    ret = allp["r58"].eq("active").to_numpy()
    pct = allp["pct"].to_numpy()
    isA, isB = (allp["pop"] == "A").to_numpy(), (allp["pop"] == "B").to_numpy()
    print(f"\nA: RETAINED {int((ret & isA).sum())}, LOST {int((~ret & isA).sum())}; gap {gap(pct[isA], ret[isA]):+.3f} (E128c pooled: -0.091, 39 retained)")
    print(f"B: RETAINED {int((ret & isB).sum())}, LOST {int((~ret & isB).sum())}")
    for st in ("DEV", "NONDEV"):
        m = isB & (allp["stratum"] == st).to_numpy()
        if (ret & m).sum() >= 2 and (~ret & m).sum() >= 2:
            print(f"  B stratum {st}: RETAINED {int((ret & m).sum())}, LOST {int((~ret & m).sum())}; mean percentile {pct[m & ret].mean():.3f} vs {pct[m & ~ret].mean():.3f}; gap {gap(pct[m], ret[m]):+.3f}")
    print(f"  mean percentile RETAINED: A {pct[isA & ret].mean():.3f}, B {pct[isB & ret].mean():.3f}; LOST: A {pct[isA & ~ret].mean():.3f}, B {pct[isB & ~ret].mean():.3f}")
    from scipy.stats import mannwhitneyu
    if (ret & isB).sum() >= 2 and (~ret & isB).sum() >= 2:
        u = mannwhitneyu(pct[isB & ret], pct[isB & ~ret]).statistic
        print(f"  direct AUC RETAINED vs LOST in B: {u / ((ret & isB).sum() * (~ret & isB).sum()):.3f}")
    lab, _ = butina(list(allp["std"]), 0.5)
    gB = gap(pct[isB], ret[isB])
    lo, hi = boot(pct, ret, isB, lab, a.n_boot)
    print(f"\nGAP_B {gB:+.3f} [{lo:+.3f}, {hi:+.3f}]")
    lo2, hi2 = boot(pct, ret, np.ones(len(allp), bool), lab, a.n_boot)
    print(f"pooled A+B gap (descriptive) {gap(pct, ret):+.3f} [{lo2:+.3f}, {hi2:+.3f}]; RETAINED {int(ret.sum())}")
    rd = reading(gB, hi, int((ret & isB).sum()))
    print(f"READING (as declared): {rd}")
    allp.drop(columns=[smi_col]).to_csv(R / "e128d_scores.csv", index=False)
    (R / "e128d_result.json").write_text(json.dumps(dict(reading=rd, gap_B=gB, lo=float(lo), hi=float(hi), n_ret_B=int((ret & isB).sum())), default=float))


if __name__ == "__main__":
    main()
