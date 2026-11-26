#!/usr/bin/env python
"""
E211 (declared in docs/experiment_log.md BEFORE it is run): NEGATIVES CHECK on the new inactive analogues of E208 (Biohaven US12351559 benzimidazoles, label I = +/- in Table 2) that are NOT flat-identical to a pool compound (E209: 40 rows, 36 unique, 39 I and 1 A). Nothing is trained, no gate moves.
Question: does the production scoring rank these inactive analogues of a family it knows high (false positives)? Scorers as E210: bagged production W (ranking), single W, C, GF.
Metric: share of the unique inactives with percentile vs the whole MLSMR set >= 0.90 and >= 0.95 (MLSMR baseline by construction 10 % and 5 %), W bag and C. Context only (in training, leaky): the same shares for the 24 A and 76 G compounds of E208 that are flat-identical to the pool.
Declared reading: W (or C) DISCRIMINATES if its share >= 0.90 is <= 25 %; is FALSE-POSITIVE-PRONE if >= 50 %; MIXED between. C is BETTER than W on this check if its share >= 0.90 is lower by >= 10 percentage points. Caveat declared: the I class is "+/-" (below the 1.2-fold-to-+ bins, not necessarily inert) and the compounds are close analogues of training actives, so a high share is expected for any similarity-based model; this is a stress test of selectivity within a family, not a generalization result, and it cannot confirm C.
Refuses to run twice (reports\\e211_result.json) without --force-rescore.
Usage: python scripts\\e211_negatives_e208.py --workers 8     (needs E197)
"""
from __future__ import annotations
import argparse
import json
import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem.inchi import MolToInchiKey

from chem_utils import standardize
from chembl_variant_eval import addcol
from common import DIRS, ensure_directories
from icagen_eval import MG
from train_hts_models import compute_features
from transfer_chembl_test import dev_features, matrix

RDLogger.DisableLog("rdApp.*")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--force-rescore", action="store_true")
    a = ap.parse_args()
    ensure_directories()
    import joblib
    P, R = DIRS["processed"], DIRS["reports"]
    if (R / "e211_result.json").exists() and not a.force_rescore:
        raise SystemExit("reports\\e211_result.json exists: E211 already ran (--force-rescore needs a logged reason)")
    mp = R.parent / "models" / "c_production.joblib"
    if not mp.exists():
        raise SystemExit("models\\c_production.joblib not found: run scripts\\e197_production_wc.py first")
    M = joblib.load(mp)
    pool = list(M["pool"])
    pfp = [MG.GetFingerprint(Chem.MolFromSmiles(s_)) for s_ in pool]

    # ---- the sets ----
    fn = next((d / "e208_biohaven_us12351559_rows.csv" for d in (R, P, R.parent / "data", R.parent) if (d / "e208_biohaven_us12351559_rows.csv").exists()), None)
    if fn is None:
        raise SystemExit("e208_biohaven_us12351559_rows.csv not found in reports\\ or processed\\")
    df = pd.read_csv(fn, dtype=str, keep_default_na=False)
    pik = {MolToInchiKey(Chem.MolFromSmiles(s_))[:14] for s_ in pool}
    groups = {"I_new": [], "ctx_A": [], "ctx_G": [], "ctx_I_inpool": []}
    seen = set()
    for lab_, s_ in zip(df["label"], df["smiles"]):
        m_ = standardize(s_)
        if m_ is None:
            continue
        k_ = MolToInchiKey(m_)[:14]
        if k_ in seen:
            continue
        seen.add(k_)
        smi = Chem.MolToSmiles(m_)
        if k_ in pik:
            groups["ctx_" + lab_ if lab_ in ("A", "G") else "ctx_I_inpool"].append(smi)
        elif lab_ == "I":
            groups["I_new"].append(smi)
    print({k: len(v) for k, v in groups.items()}, flush=True)
    if not groups["I_new"]:
        raise SystemExit("no new inactives found")
    sp = pd.read_csv(P / "hts_split.csv")
    dev = sp[sp["split"] == "dev"].reset_index(drop=True)
    counts, desc = dev_features(dev, a.workers)
    keep = np.where((counts > 0).sum(axis=0) >= 10)[0]
    # ---- production scoring (as E197 prod_feat) ----
    lgit = lambda p_: np.log(np.clip(p_, 1e-6, 1 - 1e-6) / (1 - np.clip(p_, 1e-6, 1 - 1e-6)))
    lg = lambda p_: np.log(np.clip(p_, 0.005, 0.995) / (1 - np.clip(p_, 0.005, 0.995)))
    pct_of = lambda srt, v: (np.searchsorted(srt, v, "left") + np.searchsorted(srt, v, "right")) / (2.0 * len(srt))

    def member_logits(ms, Xm):
        Z = addcol(Xm, np.zeros(Xm.shape[0]))
        return np.vstack([lgit(m.predict_proba(Z)[:, 1]) for m in ms])

    from gf_followup_eval import GF
    gf = GF(R, a.workers)
    dpos_fp = [MG.GetFingerprint(Chem.MolFromSmiles(s_)) for s_ in M["dpos_smiles"] if isinstance(s_, str) and Chem.MolFromSmiles(s_) is not None]

    def score(smiles):
        cc, dd = compute_features(list(smiles), a.workers)
        Xn = matrix(cc, dd, keep)
        lwB = member_logits(M["prodB"], Xn).mean(axis=0)
        pwB = pct_of(M["wB_srt"], lwB)
        lw = member_logits(M["prod"], Xn).mean(axis=0)
        pw = pct_of(M["w_srt"], lw)
        Ls = member_logits(M["subs"], Xn)
        u = np.std([pct_of(M["mem_srts"][i_], Ls[i_]) for i_ in range(Ls.shape[0])], axis=0)
        g_raw = np.asarray(gf(list(smiles)), float)
        pg = np.where(np.isfinite(g_raw), pct_of(M["g_sorted"], g_raw), 0.5)
        fps = [MG.GetFingerprint(Chem.MolFromSmiles(s_)) for s_ in smiles]
        mh = np.array([max(DataStructs.BulkTanimotoSimilarity(f_, dpos_fp)) for f_ in fps])
        ml = np.array([max(DataStructs.BulkTanimotoSimilarity(f_, pfp)) for f_ in fps])
        lw_, lgf = lg(pw), lg(pg)
        F = np.c_[lw_, lgf, mh, ml, u, lw_ * ml, lgf * (mh - ml)]
        cm = M["meta"].decision_function(M["sc_m"].transform(F))
        return dict(Wbag=pwB, Wsingle=pw, C=pct_of(M["c_srt"], cm), GF=pg, Craw=cm, lwB=lwB)

    res, rows = {}, []
    for g_, smis in groups.items():
        if not smis:
            continue
        S = score(smis)
        res[g_] = dict(n=len(smis), **{f"{k_}_ge90": float((S[k_] >= 0.90).mean()) for k_ in ("Wbag", "C", "GF")},
                       **{f"{k_}_ge95": float((S[k_] >= 0.95).mean()) for k_ in ("Wbag", "C", "GF")},
                       **{f"{k_}_median": float(np.median(S[k_])) for k_ in ("Wbag", "C", "GF")})
        print(f"{g_:14s} n={len(smis):3d}  W>=0.90 {res[g_]['Wbag_ge90']:.2f} >=0.95 {res[g_]['Wbag_ge95']:.2f} median {res[g_]['Wbag_median']:.3f} | C>=0.90 {res[g_]['C_ge90']:.2f} >=0.95 {res[g_]['C_ge95']:.2f} median {res[g_]['C_median']:.3f} | GF>=0.90 {res[g_]['GF_ge90']:.2f}", flush=True)
        for j, s_ in enumerate(smis):
            rows.append(dict(group=g_, smiles=s_, pctW=S["Wbag"][j], pctW_single=S["Wsingle"][j], pctC=S["C"][j], pctGF=S["GF"][j]))
    r = res["I_new"]
    def verdict(x):
        return "DISCRIMINATES" if x <= 0.25 else "FALSE-POSITIVE-PRONE" if x >= 0.50 else "MIXED"
    reading = f"W {verdict(r['Wbag_ge90'])} (share >= 0.90: {r['Wbag_ge90']:.2f}); C {verdict(r['C_ge90'])} ({r['C_ge90']:.2f}); C {'BETTER' if r['Wbag_ge90'] - r['C_ge90'] >= 0.10 else 'NOT BETTER'} than W on this check"
    res["reading"] = reading
    print("\nREADING (as declared): " + reading)
    pd.DataFrame(rows).to_csv(R / "e211_negatives_scores.csv", index=False)
    (R / "e211_result.json").write_text(json.dumps(res, indent=1))
    print("wrote reports\\e211_negatives_scores.csv, e211_result.json")


if __name__ == "__main__":
    main()
