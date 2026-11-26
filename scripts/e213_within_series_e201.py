#!/usr/bin/env python
"""
E213 (declared in docs/experiment_log.md BEFORE it is run): WITHIN-SERIES DISCRIMINATION on E201 (Biohaven WO2023164536, labels A / G / I) with the E197 v1 production models (models\\c_production.joblib, trained before E201 entered the pool; the sibling E192 is in training: disclosed). Nothing is trained, no gate moves.
Set: unique E201 structures not flat-identical to a v1 pool compound. Scores: raw W bag logit (lwB), raw C score, GF percentile, and the baseline maxsim_lit (nearest-neighbour similarity to the v1 pool). Metrics: AUC A vs I (primary), A vs G, G vs I, with a Butina-0.60 group bootstrap (2000 resamples of groups) 95 % interval; also the same AUC on the subset with maxsim_lit < 0.70 (the compounds that are really new) and the AUC of the PERCENTILE W (ties at the top) next to the raw W.
Declared reading (A vs I, raw W bag): PRESENT if AUC >= 0.70 and the lower bound > 0.50; WEAK if the point is 0.60-0.70 or the lower bound <= 0.50 with the point >= 0.60; ABSENT if the point < 0.60. W ADDS BEYOND SIMILARITY if its AUC exceeds the maxsim_lit AUC by >= 0.05. C is compared with W the same way (C BETTER if +0.05).
Caveats (declared): one family, a sibling in training; I is the "-" bin of the Biohaven symbols and G the middle; A includes compounds of high similarity to training actives. Descriptive; not a generalization claim and C stays NOT CONFIRMED whatever the result.
Refuses to run twice (reports\\e213_result.json) without --force-rescore.
Usage: python scripts\\e213_within_series_e201.py --workers 8     (needs E197 v1 models)
"""
from __future__ import annotations
import argparse
import json
import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem.inchi import MolToInchiKey

from sklearn.metrics import roc_auc_score
from company_eval import butina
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
    if (R / "e213_result.json").exists() and not a.force_rescore:
        raise SystemExit("reports\\e213_result.json exists: E213 already ran (--force-rescore needs a logged reason)")
    mp = R.parent / "models" / "c_production.joblib"
    if not mp.exists():
        raise SystemExit("models\\c_production.joblib not found: run scripts\\e197_production_wc.py first")
    M = joblib.load(mp)
    pool = list(M["pool"])
    pfp = [MG.GetFingerprint(Chem.MolFromSmiles(s_)) for s_ in pool]

    # ---- the set ----
    fn = next((d / "e201_biohaven_wo2023164536_rows.csv" for d in (R, P, R.parent / "data", R.parent) if (d / "e201_biohaven_wo2023164536_rows.csv").exists()), None)
    if fn is None:
        raise SystemExit("e201_biohaven_wo2023164536_rows.csv not found in reports\\ or processed\\")
    df = pd.read_csv(fn, dtype=str, keep_default_na=False)
    pik = {MolToInchiKey(Chem.MolFromSmiles(s_))[:14] for s_ in pool}
    smis, labs, seen = [], [], set()
    for lab_, s_ in zip(df["label"], df["smiles"]):
        m_ = standardize(s_)
        if m_ is None or lab_ not in ("A", "G", "I"):
            continue
        k_ = MolToInchiKey(m_)[:14]
        if k_ in pik or k_ in seen:
            continue
        seen.add(k_)
        smis.append(Chem.MolToSmiles(m_))
        labs.append(lab_)
    labs = np.array(labs)
    print({l_: int((labs == l_).sum()) for l_ in "AGI"}, flush=True)
    if (labs == "I").sum() < 10 or (labs == "A").sum() < 10:
        raise SystemExit("too few A or I compounds: stop and report")
    grp, _ = butina(smis, 0.60)
    grp = np.asarray(grp)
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
        return dict(Wbag=pwB, Wsingle=pw, C=pct_of(M["c_srt"], cm), GF=pg, Craw=cm, lwB=lwB, ML=ml)

    S = score(smis)
    sc = {"W_raw": S["lwB"], "W_pct": S["Wbag"], "C_raw": S["Craw"], "C_pct": S["C"], "GF_pct": S["GF"], "maxsim_lit": S["ML"]}
    rng_ = np.random.default_rng(213)
    ug = np.unique(grp)
    byg = {g_: np.where(grp == g_)[0] for g_ in ug}

    def auc(v, pos_l, neg_l, idx=None):
        ix = np.arange(len(smis)) if idx is None else idx
        p_, n_ = ix[labs[ix] == pos_l], ix[labs[ix] == neg_l]
        if len(p_) < 5 or len(n_) < 5:
            return float("nan")
        return float(roc_auc_score(np.r_[np.ones(len(p_)), np.zeros(len(n_))], np.r_[v[p_], v[n_]]))

    def boot(v, pos_l, neg_l, n=2000):
        out_ = []
        for _ in range(n):
            ix = np.concatenate([byg[g_] for g_ in rng_.choice(ug, len(ug))])
            a_ = auc(v, pos_l, neg_l, ix)
            if np.isfinite(a_):
                out_.append(a_)
        return (float(np.percentile(out_, 2.5)), float(np.percentile(out_, 97.5))) if len(out_) > 50 else (float("nan"), float("nan"))

    new_ = np.where(S["ML"] < 0.70)[0]
    res = dict(n=dict(zip("AGI", [int((labs == l_).sum()) for l_ in "AGI"])), groups=int(len(ug)), n_new_lt70={l_: int((labs[new_] == l_).sum()) for l_ in "AGI"})
    print(f"E201 not in the v1 pool: {res['n']} in {len(ug)} Butina groups; maxsim_lit < 0.70: {res['n_new_lt70']}", flush=True)
    for pl, nl in (("A", "I"), ("A", "G"), ("G", "I")):
        for nm_, v_ in sc.items():
            lo, hi = boot(v_, pl, nl)
            res[f"auc_{pl}v{nl}_{nm_}"] = dict(auc=auc(v_, pl, nl), lo=lo, hi=hi, auc_new_lt70=auc(v_, pl, nl, new_))
            print(f"AUC {pl} vs {nl}  {nm_:11s} {res[f'auc_{pl}v{nl}_{nm_}']['auc']:.3f}  [{lo:.3f}, {hi:.3f}]  maxsim<0.70 subset {res[f'auc_{pl}v{nl}_{nm_}']['auc_new_lt70']:.3f}", flush=True)
        print()
    w, b, c = res["auc_AvI_W_raw"], res["auc_AvI_maxsim_lit"], res["auc_AvI_C_raw"]
    if w["auc"] >= 0.70 and w["lo"] > 0.50:
        r1 = "PRESENT"
    elif w["auc"] >= 0.60:
        r1 = "WEAK"
    else:
        r1 = "ABSENT"
    r2 = "W ADDS BEYOND SIMILARITY" if w["auc"] - b["auc"] >= 0.05 else "W DOES NOT ADD BEYOND SIMILARITY"
    r3 = "C BETTER than W" if c["auc"] - w["auc"] >= 0.05 else ("C WORSE than W" if w["auc"] - c["auc"] >= 0.05 else "C ~ W")
    reading = f"within-series discrimination (A vs I, raw W) {r1} (AUC {w['auc']:.3f}, [{w['lo']:.3f}, {w['hi']:.3f}]); {r2} (maxsim_lit {b['auc']:.3f}); {r3} (C {c['auc']:.3f})"
    res["reading"] = reading
    print("READING (as declared): " + reading)
    pd.DataFrame(dict(smiles=smis, label=labs, group=grp, **sc)).to_csv(R / "e213_scores.csv", index=False)
    (R / "e213_result.json").write_text(json.dumps(res, indent=1))
    print("wrote reports\\e213_scores.csv, e213_result.json")


if __name__ == "__main__":
    main()
