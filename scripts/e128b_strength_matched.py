#!/usr/bin/env python
"""
E128b (declared in docs/experiment_log.md BEFORE it is run): does the E128 gap (BAG8 ranks W236L-RETAINED confirmed hits 0.12 AUC below W236L-LOST ones) survive when retained and lost hits are matched on confirmation strength (AID 2287 'Percentage')?
Population: as E128 (primary active, 2287 active, not parental-active, tested in 2558; series and dev compounds removed; duplicates removed), additionally requiring a 2287 Percentage. RETAINED = active in 2558, LOST = inactive. BAG8 (8 bagged C2 models) fitted on the dev HTS; reference = 3,000 random non-dev inactives (as E128, E130).
Matching (fixed now): for each RETAINED compound, the (up to) 5 LOST compounds nearest in Percentage within a caliper of 5 percentage points (with replacement); RETAINED compounds with fewer than 2 matches are dropped. GAP_m = AUC(kept RETAINED vs reference) - AUC(matched LOST multiset vs reference). Also reported: the unmatched gap on the same kept RETAINED compounds (against all LOST), and the Percentage medians of RETAINED and LOST (Mann-Whitney).
Cluster bootstrap (Butina 0.50 over the evaluated positives, 2,000 resamples, matching redone inside each resample) for the 95 % CI of GAP_m.
Reading (fixed now): SURVIVES if GAP_m <= -0.07 and the CI upper bound < 0; ABSORBED if GAP_m >= -0.03; otherwise PARTLY. Needs >= 12 kept RETAINED compounds, else CANNOT BE RESOLVED.
Predictions (made after E130, where BAG8 rewarded strength weakly: SG +0.059, Spearman +0.124, and only among W236L-lost hits): retained hits are by construction active in a second assay and are probably at least as strong as lost ones, so strength should work against the gap, not for it. SURVIVES ~45%; PARTLY ~35%; ABSORBED ~20%.
Limits: about 18 RETAINED compounds before matching; the matching removes some of them; the CI will be wide.
Usage: python scripts\\e128b_strength_matched.py [--workers 8] [--quick]
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from rdkit import Chem
from scipy.stats import mannwhitneyu, spearmanr

from bagged_c2 import bag_logit, fit_bag
from company_eval import butina
from e121_reactive_negatives import SERIES
from e130_strength_recovery import auc, reference, setup, std
from pubchem_kcnq2_fetch import per_cid, table
from common import DIRS, ensure_directories
from train_hts_models import compute_features
from transfer_chembl_test import SEED, dev_features, matrix

K, CAL, MIN_KEPT = 5, 5.0, 12


def matched_gap(s, ret, pct, sr, rng=None):
    """returns (gap_m, gap_unmatched_on_kept, n_kept) or None"""
    ri, li = np.where(ret)[0], np.where(~ret)[0]
    if len(ri) == 0 or len(li) == 0:
        return None
    keep, pool = [], []
    for i in ri:
        d = np.abs(pct[li] - pct[i])
        o = np.argsort(d)[:K]
        o = o[d[o] <= CAL]
        if len(o) >= 2:
            keep.append(i)
            pool += list(li[o])
    if len(keep) < 3:
        return None
    a_r = auc(s[keep], sr)
    return a_r - auc(s[pool], sr), a_r - auc(s[li], sr), len(keep)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--n-ref", type=int, default=3000)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    ensure_directories()
    R, raw, smi_col, dev, devcids, devset, par = setup(a.workers, a.quick)
    conf = raw["out"].eq("active") & raw["r87"].eq("active") & ~raw["r82"].eq("active") & raw["r58"].notna()
    p = raw[conf & ~raw["cid"].isin(devcids)].copy()
    p["std"] = [std(s) for s in p[smi_col]]
    p = p[p["std"].notna() & ~p["std"].isin(devset)].drop_duplicates("std")
    p["series"] = [bool(Chem.MolFromSmiles(s) is not None and Chem.MolFromSmiles(s).HasSubstructMatch(SERIES)) for s in p[smi_col]]
    p = p[~p["series"]]
    n0 = len(p)
    p = p[p["pct87"].notna()].reset_index(drop=True)
    ret = p["r58"].eq("active").to_numpy()
    print(f"evaluated (as E128, series and dev removed) {n0}; with a Percentage {len(p)}: RETAINED {int(ret.sum())}, LOST {int((~ret).sum())}")
    if ret.sum() < MIN_KEPT:
        print("READING: CANNOT BE RESOLVED (fewer than 12 retained)")
        return
    pct = p["pct87"].to_numpy(float)
    print(f"Percentage median RETAINED {np.median(pct[ret]):.1f}, LOST {np.median(pct[~ret]):.1f}; Mann-Whitney p {mannwhitneyu(pct[ret], pct[~ret]).pvalue:.3g}")
    ref = reference(raw, smi_col, devset, a.n_ref)
    y = dev["label"].to_numpy().astype(int)
    counts, desc = dev_features(dev, a.workers)
    keep_f = np.where((counts > 0).sum(axis=0) >= 10)[0]
    X = matrix(counts, desc, keep_f)
    feats = lambda s: matrix(*compute_features(list(s), a.workers), keep_f)
    Xp, Xr = feats(p["std"]), feats(ref)
    bag = fit_bag(X, y, par, n=3 if a.quick else 8)
    s, sr = bag_logit(bag, Xp), bag_logit(bag, Xr)
    print(f"BAG8 Spearman with Percentage in this population: {spearmanr(s, pct)[0]:+.3f}; unmatched gap (all retained vs all lost): {auc(s[ret], sr) - auc(s[~ret], sr):+.3f}")
    res = matched_gap(s, ret, pct, sr)
    if res is None or res[2] < MIN_KEPT:
        print(f"READING: CANNOT BE RESOLVED (kept retained {0 if res is None else res[2]} < {MIN_KEPT} after matching)")
        return
    gm, gu, nk = res
    lab, _ = butina(list(p["std"]), 0.5)
    ucl = np.unique(lab)
    rng = np.random.default_rng(SEED)
    bs = []
    for _ in range(a.n_boot):
        idx = np.concatenate([np.where(lab == c)[0] for c in rng.choice(ucl, size=len(ucl), replace=True)])
        r_ = matched_gap(s[idx], ret[idx], pct[idx], sr)
        if r_ is not None:
            bs.append(r_[0])
    lo, hi = np.percentile(bs, [2.5, 97.5])
    print(f"matched: kept RETAINED {nk}; GAP_m {gm:+.3f} [{lo:+.3f}, {hi:+.3f}] ({len(bs)} usable resamples); unmatched gap on the same kept compounds {gu:+.3f}")
    reading = "SURVIVES" if (gm <= -0.07 and hi < 0) else "ABSORBED" if gm >= -0.03 else "PARTLY"
    print(f"READING (as declared): {reading}")
    (R / "e128b_result.json").write_text(json.dumps(dict(reading=reading, gap_matched=float(gm), lo=float(lo), hi=float(hi), gap_unmatched=float(gu), n_kept=int(nk))))


if __name__ == "__main__":
    main()
