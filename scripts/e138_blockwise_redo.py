#!/usr/bin/env python
"""
E138 (declared in docs/experiment_log.md BEFORE it is run): E133 found that 13 % of the E78 P rows, 12 % of H_sel, 3.6 % of H_art and 2.5 % of R share an InChIKey block with the dev HTS (the training data of BAG8, C2 and GF), because 'non-dev' had been defined by SMILES. The two AUCs recomputed there moved by -0.013 and -0.010. E138 restates the headline numbers built on reports/e78_scores.csv with 'non-dev' defined by structure key: rows whose InChIKey block (first 14 characters, standardised structure) is in the dev set are dropped. No model is trained or refitted; GF scores come from the existing network/cache as in E105 and E135.
Figures (each computed on ALL rows and on BLOCK-CLEAN rows in this script; cluster bootstrap, Butina 0.50 over the evaluated rows, 2,000 resamples, 95 % intervals on the clean rows):
 F1 BAG8 AUC P vs R; F2 BAG8 AUC P vs H_art; F3 C2 AUC P vs R; F4 GF AUC P vs R (descriptive, no status); G3 agreement ratio (P rate in the top 10 % of both BAG8 and GF / P rate in exactly one; E105 original 4.09); E135 AGREE - best same-size control (original -0.020).
Status (fixed now): AUC figures F1-F3: STANDS if the clean value is no more than 0.02 below the all-rows value, WEAKENED if 0.02 to 0.05 below, BROKEN if more than 0.05 below. G3: STANDS if the clean ratio >= 1.25 with lower bound > 1 (the E105 gate), else WEAKENED; E135: STANDS if the reading is again NO ADDED VALUE (same rule as E135). Overall: ALL STAND / SOME WEAKENED / BROKEN (any BROKEN).
New gate B1 (descriptive lead, NOT a restatement; the data are the same rows as E105 and E135, so it is not an independent test): on the clean rows, P rate of TOP_MEAN (top N0 by the mean rank of BAG8 and GF, N0 = size of the agreement tier) minus P rate of TOP_BAG8 at the same size >= +0.05 with the lower bound of the paired cluster bootstrap > 0 -> BLEND LEAD; otherwise NO BLEND LEAD. Also printed: AUC P vs R of the rank mean versus BAG8, paired difference with interval.
Predictions: overall ALL STAND ~80 %, SOME WEAKENED ~18 %, BROKEN ~2 %; B1 BLEND LEAD ~35 % (E135 point values: TOP_MEAN 0.643 vs TOP_BAG8 0.541, difference +0.10, interval not computed; the clean rows lose about 17 P).
What it can change: confidence in E78-based claims; if B1 passes, a rank-average of BAG8 and GF becomes a candidate screening score to replicate on data not used here (nothing adopted from this run alone).
Usage: python scripts\\e138_blockwise_redo.py [--workers 8] [--n-boot 2000]
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

SEED = 2026
STAND, WEAK = 0.02, 0.05


def auc(y, s):
    return float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else float("nan")


def agree_ratio(y, sb, sg, q=0.90):
    a, b = sb >= np.quantile(sb, q), sg >= np.quantile(sg, q)
    both, one = a & b, a ^ b
    if both.sum() < 5 or one.sum() < 5:
        return np.nan
    ro = float(y[one].mean())
    return float(y[both].mean()) / ro if ro > 0 else np.nan


def metrics(g, sb, sc, sg):
    """g: group array; returns dict of figures for one set of rows"""
    from e135_matched_agreement import tiers
    out = {}
    pr = np.isin(g, ["P", "R"])
    ph = np.isin(g, ["P", "H_art"])
    out["F1"] = auc((g[pr] == "P").astype(int), sb[pr])
    out["F2"] = auc((g[ph] == "P").astype(int), sb[ph])
    out["F3"] = auc((g[pr] == "P").astype(int), sc[pr])
    out["F4"] = auc((g[pr] == "P").astype(int), sg[pr])
    y = (g[pr] == "P").astype(int)
    out["G3"] = agree_ratio(y, sb[pr], sg[pr])
    t = tiers(y, sb[pr], sg[pr])
    out["E135"] = t["diff"] if t else np.nan
    out["B1"] = (t["TOP_MEAN"] - t["TOP_BAG8"]) if t else np.nan
    if len(y):
        rb, rg = rankdata(sb[pr]), rankdata(sg[pr])
        out["AUC_MEAN_minus_BAG8"] = auc(y, rb + rg) - auc(y, sb[pr])
    return out, t


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--n-boot", type=int, default=2000)
    a = ap.parse_args()
    from common import DIRS, ensure_directories
    from company_eval import butina
    from e133_overlap_audit import key14
    from gf_followup_eval import GF
    ensure_directories()
    R, P_ = DIRS["reports"], DIRS["processed"]
    sp = pd.read_csv(P_ / "hts_split.csv")
    devkeys = {k for k in (key14(s) for s in sp.loc[sp["split"] == "dev", "smiles_std"].dropna().unique()) if k}
    s = pd.read_csv(R / "e78_scores.csv")
    s = s[s["group"].isin(["P", "H_art", "R"])].reset_index(drop=True)
    s["key"] = [key14(x) for x in s["smi"]]
    s["in_dev"] = s["key"].isin(devkeys)
    print("rows (all / block-clean): " + ", ".join(f"{g_} {int((s['group'] == g_).sum())}/{int(((s['group'] == g_) & ~s['in_dev']).sum())}" for g_ in ("P", "H_art", "R")))
    gfm = GF(R, a.workers)
    pr = s["group"].isin(["P", "R"]).to_numpy()
    sg = np.full(len(s), np.nan)
    sg[pr] = np.asarray(gfm(list(s.loc[pr, "smi"])), float)
    grp, sb, sc = s["group"].to_numpy(), s["BAG8"].to_numpy(float), s["C2"].to_numpy(float)
    ok = np.isfinite(sb) & np.isfinite(sc) & (np.isfinite(sg) | ~pr)
    s, grp, sb, sc, sg = s[ok].reset_index(drop=True), grp[ok], sb[ok], sc[ok], sg[ok]
    clean = ~s["in_dev"].to_numpy()
    m_all, t_all = metrics(grp, sb, sc, sg)
    m_cl, t_cl = metrics(grp[clean], sb[clean], sc[clean], sg[clean])
    lab, _ = butina(list(s.loc[clean, "smi"]), 0.5)
    ucl = np.unique(lab)
    mem = {c: np.where(lab == c)[0] for c in ucl}
    rng = np.random.default_rng(SEED)
    gc, bc, cc, gg = grp[clean], sb[clean], sc[clean], sg[clean]
    bs = {k: [] for k in m_cl}
    for _ in range(a.n_boot):
        ix = np.concatenate([mem[c] for c in rng.choice(ucl, size=len(ucl), replace=True)])
        m, _t = metrics(gc[ix], bc[ix], cc[ix], gg[ix])
        for k, v in m.items():
            if np.isfinite(v):
                bs[k].append(v)
    ci = {k: tuple(np.percentile(v, [2.5, 97.5])) if len(v) > 100 else (np.nan, np.nan) for k, v in bs.items()}
    names = {"F1": "BAG8 AUC P vs R", "F2": "BAG8 AUC P vs H_art", "F3": "C2 AUC P vs R", "F4": "GF AUC P vs R (descr.)", "G3": "agreement ratio (E105 4.09)", "E135": "E135 AGREE - best control", "B1": "TOP_MEAN - TOP_BAG8 (P rate)", "AUC_MEAN_minus_BAG8": "AUC rank-mean - BAG8, P vs R"}
    print(f"\n{'figure':34s} {'all rows':>9s} {'clean':>8s} {'shift':>7s}   clean 95 % CI")
    for k, nm in names.items():
        print(f"{nm:34s} {m_all[k]:9.3f} {m_cl[k]:8.3f} {m_cl[k] - m_all[k]:+7.3f}   [{ci[k][0]:.3f}, {ci[k][1]:.3f}]")
    stat = {}
    for k in ("F1", "F2", "F3"):
        sh = m_cl[k] - m_all[k]
        stat[k] = "STANDS" if sh >= -STAND else "WEAKENED" if sh > -WEAK else "BROKEN"
    stat["G3"] = "STANDS" if (m_cl["G3"] >= 1.25 and ci["G3"][0] > 1.0) else "WEAKENED"
    d, lo = m_cl["E135"], ci["E135"][0]
    stat["E135"] = "STANDS" if not (d >= 0.03 and lo > 0) else "WEAKENED"
    print("\nstatus: " + ", ".join(f"{k} {v}" for k, v in stat.items()))
    overall = "BROKEN" if "BROKEN" in stat.values() else "SOME WEAKENED" if "WEAKENED" in stat.values() else "ALL STAND"
    print(f"OVERALL (as declared): {overall}")
    b1 = "BLEND LEAD" if (m_cl["B1"] >= 0.05 and ci["B1"][0] > 0) else "NO BLEND LEAD"
    print(f"B1 (as declared): {b1}   (clean tier size N0 = {t_cl['n0'] if t_cl else 'NA'}; tier P rates " + (", ".join(f"{k} {t_cl[k]:.3f}" for k in ('AGREE', 'TOP_BAG8', 'TOP_GF', 'TOP_MEAN')) if t_cl else "") + ")")
    s.assign(in_dev=~clean).drop(columns=["smi"]).to_csv(R / "e138_rows.csv", index=False)
    (R / "e138_result.json").write_text(json.dumps(dict(overall=overall, status=stat, b1=b1, all=m_all, clean=m_cl, ci=ci), default=float))


if __name__ == "__main__":
    main()
