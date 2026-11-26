#!/usr/bin/env python
"""
E157 (declared in docs/experiment_log.md BEFORE it is run): the three ChEMBL confirmatory follow-ups logged after E116, run on ONE scoring pass of the 238 ChEMBL literature positives (reports/e116_rows_e116_chembl.csv, column smiles; E152: none shares an InChIKey block with dev; BAG8 and GF are trained on dev HTS only). Evaluation only; nothing is trained or changed. Protocol = E143/E146: cluster-weighted AUC (Butina 0.50) of each positive against 50 property-matched decoys from the 28,965-compound pool (share of decoys scored below), z over the pool; CONS = (z(BAG8)+z(GF))/2.
R1 ROUTING (E143 rule, fixed): style detector (logistic regression on log1p Morgan-2 counts, MEDCHEM vs MLSMR, 15,000 each, as E143); set style = median detector probability over the positives; rule picks GF if style >= 0.5, else BAG8. Gates (all needed): G0a detector 5-fold cross-fit AUC >= 0.90; G1 chosen - BAG8 >= +0.02 with cluster-bootstrap lower bound > 0 (5,000); G2 chosen - CONS >= +0.02; G3 chosen >= max(BAG8, GF, CONS) - 0.01. Reading: ROUTING CONFIRMED (G0a-G3) / NOT CONFIRMED otherwise (including 'rule chose BAG8').
R2 BLEND LEAD: CONS - BAG8 >= +0.02 with cluster-bootstrap lower bound > 0 -> BLEND LEAD CONFIRMED (vs BAG8); else NOT CONFIRMED. Descriptive only: CONS - GF with interval (on a med-chem set a lead over BAG8 can come entirely from GF, so a pass does not show the blend beats GF).
R3 ABSTAIN FLAG (E146 flag, fixed): d = |z(BAG8) - z(GF)| above the pool's 80th percentile is FLAGGED; metric CONS on kept compounds only (flagged decoys removed from each positive's decoy list; positives flagged are dropped). Gates: A1 FLAG - ALL >= +0.02 with cluster-bootstrap lower bound > 0; A2 FLAG - RAND >= +0.015 (RAND = random removal at the same fractions, 100 repeats, point estimate) and FLAG - EXTR >= 0 (EXTR = flag by max(|zB|,|zG|) above its pool 80th percentile); A3 positive retention >= 0.60. Reading: ABSTAIN FLAG CONFIRMED (A1, A2, A3) / HELPS BUT COSTS COVERAGE (A1, A2) / NOT SHOWN otherwise.
Predictions: G0a ~85 %; GF > BAG8 by >= 0.02 with lb > 0 ~85 %; GF - CONS >= +0.02 ~35 %; ROUTING CONFIRMED ~35 %; BLEND LEAD CONFIRMED (vs BAG8) ~70 %; ABSTAIN NOT SHOWN ~70 %, A3 fails ~60 % (med-chem positives are far from the MLSMR pool).
Limits: ONE set (238 positives, 23 chemotype groups, a few groups dominate), so every gate rests on cluster-bootstrap intervals; these positives were used to select the literature route (E112b-E116) but BAG8 and GF never saw them; GF starts from CheMeleon, whose pretraining data may include ChEMBL-like compounds (not checked); the decoy protocol differs from E116's (not comparable to E116's cw-AUC values: BASE 0.680, W 0.801, L2 0.829); arms W and L2 are NOT scored here (no GF counterpart); confirmatory for E143/E146 only in the sense of a new set, one look per rule, nothing adopted from this run.
Usage: python scripts\\e157_chembl_confirmatory.py [--workers 8] [--per-pos 50] [--n-boot 5000] [--n-rand 100]
"""
from __future__ import annotations

import argparse
import json
import warnings

import numpy as np
import pandas as pd
from rdkit import Chem
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

SEED = 2026
N_TRAIN = 15000
KEYS = ("BAG8", "GF", "CONS")
Q = 80.0


def disagreement(zb, zg):
    return np.abs(np.asarray(zb, float) - np.asarray(zg, float))


def extremity(zb, zg):
    return np.maximum(np.abs(np.asarray(zb, float)), np.abs(np.asarray(zg, float)))


def cmeans(v, lab, ucl):
    """per-cluster mean of the non-missing per-positive values (nan if a cluster has none)"""
    out = []
    for c in ucl:
        x = v[lab == c]
        x = x[~np.isnan(x)]
        out.append(x.mean() if len(x) else np.nan)
    return np.array(out, float)


def point(cm):
    return float(np.nanmean(cm))


def bootd(cmA, cmB, n, rng):
    """95 % interval of mean(cmA[s]) - mean(cmB[s]) over resamples s of clusters (nan clusters skipped)"""
    out = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for _ in range(n):
            s = rng.integers(0, len(cmA), len(cmA))
            out.append(np.nanmean(cmA[s]) - (np.nanmean(cmB[s]) if cmB is not None else 0.0))
    out = np.array([x for x in out if not np.isnan(x)])
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def readings(cw, ci, sty, auc_d, flag, ret):
    """cw: {key: cw-AUC}; ci: {name: (lo, hi)} for 'GF-BAG8'-style keys; flag: dict(all, flag, rand, extr) with ci 'FLAG-ALL'"""
    choice = "GF" if sty >= 0.5 else "BAG8"
    g0a = auc_d >= 0.90
    g1 = choice != "BAG8" and cw[choice] - cw["BAG8"] >= 0.02 and ci[choice + "-BAG8"][0] > 0
    g2 = cw[choice] - cw["CONS"] >= 0.02
    g3 = cw[choice] >= max(cw.values()) - 0.01
    r1 = "ROUTING CONFIRMED" if (g0a and g1 and g2 and g3) else "NOT CONFIRMED"
    r2 = "BLEND LEAD CONFIRMED (vs BAG8)" if (cw["CONS"] - cw["BAG8"] >= 0.02 and ci["CONS-BAG8"][0] > 0) else "NOT CONFIRMED"
    a1 = flag["flag"] - flag["all"] >= 0.02 and ci["FLAG-ALL"][0] > 0
    a2 = flag["flag"] - flag["rand"] >= 0.015 and flag["flag"] - flag["extr"] >= 0
    a3 = ret >= 0.60
    r3 = "ABSTAIN FLAG CONFIRMED" if (a1 and a2 and a3) else "HELPS BUT COSTS COVERAGE" if (a1 and a2) else "NOT SHOWN"
    return dict(choice=choice, G0a=bool(g0a), G1=bool(g1), G2=bool(g2), G3=bool(g3), R1=r1, R2=r2, A1=bool(a1), A2=bool(a2), A3=bool(a3), R3=r3)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--per-pos", type=int, default=50)
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--n-rand", type=int, default=100)
    a = ap.parse_args()
    from analog_ranking_suite import build_scorer, counts_fp
    from chembl_variant_eval import build_decoys
    from chem_utils import standardize
    from common import DIRS, ensure_directories
    from company_eval import butina, share
    from gc_v2_decoys import props
    from gf_followup_eval import GF
    ensure_directories()
    P_, R = DIRS["processed"], DIRS["reports"]
    rng = np.random.default_rng(SEED)
    scorer, _ = build_scorer(R, P_, a.workers, False)
    gf = GF(R, a.workers)
    sp = pd.read_csv(P_ / "hts_split.csv")
    pool = []
    for s in pd.read_csv(P_ / "hts_unused_inactives.csv")["smiles"]:
        m_ = standardize(s)
        if m_ is not None:
            pool.append(Chem.MolToSmiles(m_))
    locked = [x for x in sp.loc[(sp["split"] == "locked") & (sp["label"] == 0), "smiles_std"] if isinstance(x, str) and Chem.MolFromSmiles(x) is not None]
    pool = list(dict.fromkeys(pool + locked))
    pm = props(pool)
    print(f"decoy pool {len(pool)}: scoring ...")
    S_pool, g_pool = scorer(pool), gf(pool)
    mu = {"BAG8": S_pool["BAG8"].mean(), "GF": np.nanmean(g_pool)}
    sd = {"BAG8": S_pool["BAG8"].std() + 1e-9, "GF": np.nanstd(g_pool) + 1e-9}
    zf = lambda S, g: ((np.asarray(S["BAG8"], float) - mu["BAG8"]) / sd["BAG8"], (np.asarray(g, float) - mu["GF"]) / sd["GF"])
    zbp, zgp = zf(S_pool, g_pool)
    Zd = {"BAG8": zbp, "GF": zgp, "CONS": (zbp + zgp) / 2}
    Td, Te = float(np.percentile(disagreement(zbp, zgp), Q)), float(np.percentile(extremity(zbp, zgp), Q))
    print(f"flag thresholds from the pool ({Q:.0f}th percentile): disagreement {Td:.3f}, extremity {Te:.3f}")

    # ---------------- style detector (E143)
    mc = pd.read_csv(P_ / "e63_medchem_pool.csv")
    mc_smi = []
    for s in mc["smiles"].dropna().unique():
        m_ = standardize(s)
        if m_ is not None:
            mc_smi.append(Chem.MolToSmiles(m_))
    mc_smi = list(dict.fromkeys(mc_smi))
    sub = lambda v: [v[i] for i in rng.permutation(len(v))[:N_TRAIN]]
    tr_mc, tr_ml = sub(mc_smi), sub(pool)
    Xd = np.log1p(counts_fp(tr_mc + tr_ml))
    yd = np.r_[np.ones(len(tr_mc)), np.zeros(len(tr_ml))]
    oof = np.zeros(len(yd))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=SEED).split(Xd, yd):
        oof[te] = LogisticRegression(C=0.1, class_weight="balanced", max_iter=2000).fit(Xd[tr], yd[tr]).predict_proba(Xd[te])[:, 1]
    auc_d = float(roc_auc_score(yd, oof))
    det = LogisticRegression(C=0.1, class_weight="balanced", max_iter=2000).fit(Xd, yd)
    print(f"style detector: MEDCHEM {len(tr_mc)} vs MLSMR {len(tr_ml)}; 5-fold cross-fit AUC {auc_d:.3f}")

    # ---------------- the ChEMBL positives
    pos = [s for s in pd.read_csv(R / "e116_rows_e116_chembl.csv")["smiles"].dropna() if Chem.MolFromSmiles(s) is not None]
    sty = float(np.median(det.predict_proba(np.log1p(counts_fp(pos)))[:, 1]))
    lab = butina(pos)[0]
    lab = np.asarray(lab)
    ucl = np.unique(lab)
    n = len(pos)
    print(f"ChEMBL positives {n}; Butina-0.50 clusters {len(ucl)}; set style {sty:.2f}")
    own, _ = build_decoys(pos, pool, pm, a.per_pos)
    S, g = scorer(pos), gf(pos)
    zbq, zgq = zf(S, g)
    Zp = {"BAG8": zbq, "GF": zgq, "CONS": (zbq + zgq) / 2}

    def shares(key, keep_pos, keep_pool):
        v = np.full(n, np.nan)
        for i in np.flatnonzero(keep_pos):
            o = np.asarray(own[i])
            o = o[keep_pool[o]]
            if len(o):
                v[i] = share(Zp[key][i], Zd[key][o])
        return v

    allp, alld = np.ones(n, bool), np.ones(len(pool), bool)
    V = {k: shares(k, allp, alld) for k in KEYS}
    CM = {k: cmeans(V[k], lab, ucl) for k in KEYS}
    cw = {k: point(CM[k]) for k in KEYS}
    brng = np.random.default_rng(SEED)
    ci = {}
    for nm, (x, y) in {"GF-BAG8": ("GF", "BAG8"), "GF-CONS": ("GF", "CONS"), "CONS-BAG8": ("CONS", "BAG8"), "CONS-GF": ("CONS", "GF")}.items():
        ci[nm] = bootd(cmeans(V[x] - V[y], lab, ucl), None, a.n_boot, brng)
    print("\ncw-AUC vs 50 property-matched decoys: " + "  ".join(f"{k} {cw[k]:.3f}" for k in KEYS))
    for nm in ci:
        d = cw[nm.split("-")[0]] - cw[nm.split("-")[1]]
        print(f"  {nm:10s} {d:+.3f} [{ci[nm][0]:+.3f}, {ci[nm][1]:+.3f}]")

    # ---------------- R3 flag
    fp, fd = disagreement(zbq, zgq) <= Td, disagreement(zbp, zgp) <= Td
    ep, ed = extremity(zbq, zgq) <= Te, extremity(zbp, zgp) <= Te
    Vf, Ve = shares("CONS", fp, fd), shares("CONS", ep, ed)
    cmf, cme = cmeans(Vf, lab, ucl), cmeans(Ve, lab, ucl)
    rr = []
    for _ in range(a.n_rand):
        kp = np.zeros(n, bool)
        kp[rng.permutation(n)[: max(1, int(round(fp.mean() * n)))]] = True
        rr.append(point(cmeans(shares("CONS", kp, rng.random(len(pool)) < fd.mean()), lab, ucl)))
    flag = dict(all=cw["CONS"], flag=point(cmf), rand=float(np.nanmean(rr)), extr=point(cme))
    ci["FLAG-ALL"] = bootd(cmf, CM["CONS"], a.n_boot, brng)
    ret = float(fp.mean())
    print(f"\nR3 CONS cw-AUC: ALL {flag['all']:.3f}, FLAG {flag['flag']:.3f} (FLAG-ALL {flag['flag'] - flag['all']:+.3f} [{ci['FLAG-ALL'][0]:+.3f}, {ci['FLAG-ALL'][1]:+.3f}]), RAND {flag['rand']:.3f}, EXTR {flag['extr']:.3f}; positive retention {ret:.2f}")
    rd = readings(cw, ci, sty, auc_d, flag, ret)
    print(f"\nR1 ROUTING: rule picks {rd['choice']} (style {sty:.2f}); G0a {rd['G0a']} (detector AUC {auc_d:.3f}), G1 {rd['G1']}, G2 {rd['G2']}, G3 {rd['G3']} -> {rd['R1']}")
    print(f"R2 BLEND LEAD: CONS - BAG8 {cw['CONS'] - cw['BAG8']:+.3f} [{ci['CONS-BAG8'][0]:+.3f}, {ci['CONS-BAG8'][1]:+.3f}] -> {rd['R2']} (descriptive CONS - GF {cw['CONS'] - cw['GF']:+.3f} [{ci['CONS-GF'][0]:+.3f}, {ci['CONS-GF'][1]:+.3f}])")
    print(f"R3 ABSTAIN: A1 {rd['A1']}, A2 {rd['A2']}, A3 {rd['A3']} -> {rd['R3']}")
    (R / "e157_result.json").write_text(json.dumps(dict(cw=cw, ci=ci, style=sty, auc_detector=auc_d, flag=flag, retention=ret, readings=rd), default=float, indent=1))
    pd.DataFrame({"smiles": pos, "cluster": lab, **{k: V[k] for k in KEYS}, "flagged": ~fp}).to_csv(R / "e157_rows.csv", index=False)


if __name__ == "__main__":
    main()
