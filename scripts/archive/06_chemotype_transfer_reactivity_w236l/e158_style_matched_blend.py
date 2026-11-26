#!/usr/bin/env python
"""
E158 (declared in docs/experiment_log.md BEFORE it is run): is the E157 blend lead (CONS - BAG8 = +0.058 [+0.018, +0.098] on the 238 ChEMBL positives) still there when the decoys have the same med-chem style as the positives? E157 used property-matched MLSMR library compounds as decoys; the positives are med-chem-like (style detector cross-fit AUC 0.968, set style 0.59), so GF and CONS may gain from recognising med-chem style. (Correction to the E157 log note: E116's EVALUATION decoys are also MLSMR compounds, matched on a property baseline; the E116 MEDCHEM pool is used for its training negatives. The lower E116 BASE value, 0.680, comes mainly from that tighter property matching, not from med-chem decoys.)
Design: same 238 positives (reports/e116_rows_e116_chembl.csv), same scorers and z-constants as E157 (BAG8, GF, CONS = (z(BAG8)+z(GF))/2, z over the MLSMR pool), but each positive's 50 decoys are property-matched compounds from the MEDCHEM pool (data\\processed\\e63_medchem_pool.csv, standardised, 12-50 heavy atoms, removed if Morgan-2 Tanimoto >= 0.50 to any of the 238 positives or to a dev HTS positive). Metric: cluster-weighted AUC (Butina 0.50), share of own decoys scored below, as E157.
Style check (fixed now): the E157 style detector (logistic regression on log1p Morgan-2 counts, MEDCHEM vs MLSMR, 15,000 each) is applied to positives and to their MEDCHEM decoys; probe cw-AUC = how well style alone separates them. INCONCLUSIVE if the probe is outside [0.30, 0.70] (style not matched in either direction); the detector is expected to place positives below the MEDCHEM decoys (probe < 0.5) because the decoys are the detector's own training class, which makes this a conservative test for GF and CONS.
Gate (fixed now): STYLE-MATCHED BLEND LEAD HOLDS if CONS - BAG8 >= +0.02 with cluster-bootstrap (5,000) lower bound > 0 and the probe is inside [0.30, 0.70]; NOT CONFIRMED if the interval includes 0 or the point estimate < +0.02; INCONCLUSIVE if the probe is outside. Descriptive: GF - BAG8, CONS - GF with intervals; E157's values for reference (BAG8 0.807, GF 0.860, CONS 0.864).
Predictions: HOLDS ~45 %; NOT CONFIRMED ~45 %; INCONCLUSIVE ~10 %. Limits: one set; MEDCHEM decoys are not guaranteed to be inactive on Kv7 (they are drawn from a med-chem pool, guarded only by similarity to known actives); the pool is the same one used as W's training negatives; decoy availability per positive may be lower than 50 for unusual positives (build_decoys reduces k); nothing adopted.
Usage: python scripts\\e158_style_matched_blend.py [--workers 8] [--per-pos 50] [--n-boot 5000]
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score

from e157_chembl_confirmatory import N_TRAIN, SEED, bootd, cmeans, point

KEYS = ("BAG8", "GF", "CONS")


def reading(d, lo, probe):
    if not (0.30 <= probe <= 0.70):
        return "INCONCLUSIVE"
    return "STYLE-MATCHED BLEND LEAD HOLDS" if (d >= 0.02 and lo > 0) else "NOT CONFIRMED"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--per-pos", type=int, default=50)
    ap.add_argument("--n-boot", type=int, default=5000)
    a = ap.parse_args()
    from analog_ranking_suite import build_scorer, counts_fp
    from chembl_variant_eval import build_decoys
    from chem_utils import standardize
    from common import DIRS, ensure_directories
    from company_eval import butina, share
    from gc_v2_decoys import props
    from gf_followup_eval import GF
    from icagen_eval import MG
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
    print(f"MLSMR pool {len(pool)} (z-constants only): scoring ...")
    S_pool, g_pool = scorer(pool), gf(pool)
    mu = {"BAG8": S_pool["BAG8"].mean(), "GF": np.nanmean(g_pool)}
    sd = {"BAG8": S_pool["BAG8"].std() + 1e-9, "GF": np.nanstd(g_pool) + 1e-9}
    zf = lambda S, g: ((np.asarray(S["BAG8"], float) - mu["BAG8"]) / sd["BAG8"], (np.asarray(g, float) - mu["GF"]) / sd["GF"])

    pos = [s for s in pd.read_csv(R / "e116_rows_e116_chembl.csv")["smiles"].dropna() if Chem.MolFromSmiles(s) is not None]
    n = len(pos)
    lab = np.asarray(butina(pos)[0])
    ucl = np.unique(lab)
    # ---------------- guarded MEDCHEM pool
    guard = [MG.GetFingerprint(Chem.MolFromSmiles(s)) for s in pos] + [MG.GetFingerprint(Chem.MolFromSmiles(s)) for s in sp.loc[sp["label"] == 1, "smiles_std"] if isinstance(s, str) and Chem.MolFromSmiles(s) is not None]
    med = []
    for s in pd.read_csv(P_ / "e63_medchem_pool.csv")["smiles"].dropna().unique():
        m_ = standardize(s)
        if m_ is None or not (12 <= m_.GetNumHeavyAtoms() <= 50):
            continue
        if max(DataStructs.BulkTanimotoSimilarity(MG.GetFingerprint(m_), guard)) >= 0.50:
            continue
        med.append(Chem.MolToSmiles(m_))
    med = list(dict.fromkeys(med))
    print(f"MEDCHEM pool after guard: {len(med)}; scoring ...")
    S_med, g_med = scorer(med), gf(med)
    zbm, zgm = zf(S_med, g_med)
    Zd = {"BAG8": zbm, "GF": zgm, "CONS": (zbm + zgm) / 2}
    S, g = scorer(pos), gf(pos)
    zbq, zgq = zf(S, g)
    Zp = {"BAG8": zbq, "GF": zgq, "CONS": (zbq + zgq) / 2}
    own, _ = build_decoys(pos, med, props(med), a.per_pos)

    # ---------------- style detector (E157 / E143)
    mc_smi = list(dict.fromkeys(med))
    sub = lambda v: [v[i] for i in rng.permutation(len(v))[:N_TRAIN]]
    tr_mc, tr_ml = sub(mc_smi), sub(pool)
    Xd = np.log1p(counts_fp(tr_mc + tr_ml))
    yd = np.r_[np.ones(len(tr_mc)), np.zeros(len(tr_ml))]
    oof = np.zeros(len(yd))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=SEED).split(Xd, yd):
        oof[te] = LogisticRegression(C=0.1, class_weight="balanced", max_iter=2000).fit(Xd[tr], yd[tr]).predict_proba(Xd[te])[:, 1]
    det = LogisticRegression(C=0.1, class_weight="balanced", max_iter=2000).fit(Xd, yd)
    print(f"style detector (guarded MEDCHEM vs MLSMR): cross-fit AUC {roc_auc_score(yd, oof):.3f}")
    sp_pos = det.predict_proba(np.log1p(counts_fp(pos)))[:, 1]
    sp_med = det.predict_proba(np.log1p(counts_fp(med)))[:, 1]

    def shares(zp, zd):
        v = np.full(n, np.nan)
        for i in range(n):
            o = np.asarray(own.get(i, []) if isinstance(own, dict) else own[i])
            if len(o):
                v[i] = share(zp[i], zd[o])
        return v

    Vp = shares(sp_pos, sp_med)
    probe = point(cmeans(Vp, lab, ucl))
    V = {k: shares(Zp[k], Zd[k]) for k in KEYS}
    CM = {k: cmeans(V[k], lab, ucl) for k in KEYS}
    cw = {k: point(CM[k]) for k in KEYS}
    brng = np.random.default_rng(SEED)
    ci = {nm: bootd(cmeans(V[x] - V[y], lab, ucl), None, a.n_boot, brng) for nm, (x, y) in {"CONS-BAG8": ("CONS", "BAG8"), "GF-BAG8": ("GF", "BAG8"), "CONS-GF": ("CONS", "GF")}.items()}
    print(f"\npositives {n}, clusters {len(ucl)}; decoys per positive median {int(np.median([len(own[i]) for i in range(n)]))}")
    print(f"style probe cw-AUC (detector, positives vs MEDCHEM decoys): {probe:.3f} (valid range 0.30-0.70)")
    print("cw-AUC vs MEDCHEM decoys: " + "  ".join(f"{k} {cw[k]:.3f}" for k in KEYS) + "   (E157, MLSMR decoys: BAG8 0.807, GF 0.860, CONS 0.864)")
    for nm in ci:
        d = cw[nm.split("-")[0]] - cw[nm.split("-")[1]]
        print(f"  {nm:10s} {d:+.3f} [{ci[nm][0]:+.3f}, {ci[nm][1]:+.3f}]")
    d = cw["CONS"] - cw["BAG8"]
    rd = reading(d, ci["CONS-BAG8"][0], probe)
    print(f"\nREADING (as declared): {rd} (CONS - BAG8 {d:+.3f}, lower bound {ci['CONS-BAG8'][0]:+.3f}; probe {probe:.3f})")
    (R / "e158_result.json").write_text(json.dumps(dict(reading=rd, cw=cw, ci=ci, probe=probe), default=float, indent=1))


if __name__ == "__main__":
    main()
