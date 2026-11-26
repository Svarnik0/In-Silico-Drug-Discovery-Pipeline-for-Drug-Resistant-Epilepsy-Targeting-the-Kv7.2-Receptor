#!/usr/bin/env python
"""
E205 (declared in docs/experiment_log.md BEFORE it is run): ONE-TIME SCORING of the Lundbeck US10590067 extraction (E199, 21 compounds, all labelled A) with the E197 production scorers. Nothing is trained and no gate moves.
Scorers: production bagged W (ranking W), the single W that feeds C, production C, and GF, all from models\\c_production.joblib. E199 is NOT in the training pool (E204: median max-similarity 0.357, 0 % IN, none >= 0.70).
Metric (as E196, cw-AUC): for each positive the share of its 50 property-matched MLSMR decoys it outscores (same caliper 0.10 x std of the B0 score, nearest 50 in the standardised property space; ties half), cluster-weighted over Butina-0.60 groups of the positives. EVALUABLE if >= 70 % of the positives have 50 matched decoys and the plain B0 check is within [0.42, 0.58].
Deviation from E196 (declared): the property scaler for the matching is fitted on the pool plus the MLSMR set (E196 also used the MEDCHEM pool); the matched decoys are scored with the same features as the positives.
Also reported: percentile of every compound against the whole MLSMR reference (W bag, C), share of the 21 at >= 0.90 and >= 0.95, per-group cw values, the compounds with the lowest percentiles.
Declared reading: NOT EVALUABLE -> percentiles only. Evaluable: W cw-AUC >= 0.90 -> UNINFORMATIVE (W already ranks this family); W < 0.90 -> INFORMATIVE; then C is SUPPORTED on this set only if C - W >= +0.05, otherwise NOT SUPPORTED. With 3 chemotype groups there is no bootstrap interval: this is a single descriptive read of one small all-active set, not a proof of generalization.
Refuses to run twice (reports\\e205_result.json) without --force-rescore.
Usage: python scripts\\e205_score_lundbeck.py --workers 8     (needs E197)
"""
from __future__ import annotations
import argparse
import json
import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem.inchi import MolToInchiKey
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from chem_utils import standardize
from chembl_variant_eval import addcol
from common import DIRS, ensure_directories
from company_eval import butina, share
from gc_v2_decoys import props
from icagen_eval import MG, cw_mean
from train_hts_models import compute_features
from transfer_chembl_test import dev_features, matrix

RDLogger.DisableLog("rdApp.*")
NAME = "E199_Lundbeck"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--caliper", type=float, default=0.10)
    ap.add_argument("--force-rescore", action="store_true")
    a = ap.parse_args()
    ensure_directories()
    import joblib
    P, R = DIRS["processed"], DIRS["reports"]
    if (R / "e205_result.json").exists() and not a.force_rescore:
        raise SystemExit("reports\\e205_result.json exists: E205 already ran (--force-rescore needs a logged reason)")
    mp = R.parent / "models" / "c_production.joblib"
    if not mp.exists():
        raise SystemExit("models\\c_production.joblib not found: run scripts\\e197_production_wc.py first")
    M = joblib.load(mp)
    pool = list(M["pool"])
    pfp = [MG.GetFingerprint(Chem.MolFromSmiles(s_)) for s_ in pool]

    # ---- the set ----
    fn = next((d / "e199_lundbeck_us10590067_rows.csv" for d in (R, P, R.parent / "data", R.parent) if (d / "e199_lundbeck_us10590067_rows.csv").exists()), None)
    if fn is None:
        raise SystemExit("e199_lundbeck_us10590067_rows.csv not found in reports\\ or processed\\")
    df = pd.read_csv(fn, dtype=str, keep_default_na=False)
    df = df[df["label"] == "A"]
    pos, seen = [], set()
    for s_ in df["smiles"]:
        m_ = standardize(s_)
        if m_ is None:
            continue
        k_ = MolToInchiKey(m_)[:14]
        if k_ in seen:
            continue
        seen.add(k_)
        pos.append(Chem.MolToSmiles(m_))
    pf = [MG.GetFingerprint(Chem.MolFromSmiles(s_)) for s_ in pos]
    ml_pos = np.array([max(DataStructs.BulkTanimotoSimilarity(f_, pfp)) for f_ in pf])
    if (ml_pos >= 0.70).any():
        raise SystemExit(f"{int((ml_pos >= 0.70).sum())} of {len(pos)} compounds are >= 0.70 to the pool: the set is not unseen; stop and report")
    print(f"{NAME}: {len(pos)} unique actives; max similarity to the pool: median {np.median(ml_pos):.3f}, max {ml_pos.max():.3f}", flush=True)
    lab, _ = butina(pos, 0.60)
    print(f"Butina-0.60 groups: {len(np.unique(lab))} (sizes {np.bincount(lab).tolist()})", flush=True)

    # ---- dev set, B0 and feature columns (as E196) ----
    sp = pd.read_csv(P / "hts_split.csv")
    dev = sp[sp["split"] == "dev"].reset_index(drop=True)
    y = dev["label"].to_numpy().astype(int)
    counts, desc = dev_features(dev, a.workers)
    keep = np.where((counts > 0).sum(axis=0) >= 10)[0]
    scal = StandardScaler().fit(props(dev["smiles_std"]))
    b0 = LogisticRegression(max_iter=2000, class_weight="balanced").fit(scal.transform(props(dev["smiles_std"])), y)
    b0s = lambda smi: b0.decision_function(scal.transform(props(list(smi))))
    mls = []
    for s in pd.read_csv(P / "hts_unused_inactives.csv")["smiles"]:
        m_ = standardize(s)
        if m_ is not None:
            mls.append(Chem.MolToSmiles(m_))
    locked = [x for x in sp.loc[(sp["split"] == "locked") & (sp["label"] == 0), "smiles_std"] if isinstance(x, str) and Chem.MolFromSmiles(x) is not None]
    mls = list(dict.fromkeys(mls + locked))
    print(f"MLSMR pool {len(mls)}", flush=True)
    mls_props = props(mls)
    mls_b = b0s(mls)
    sc_all = StandardScaler().fit(np.vstack([props(pool), mls_props]))
    z_mls = sc_all.transform(mls_props)

    # ---- matched decoys ----
    zk, bk = sc_all.transform(props(pos)), b0s(pos)
    own = []
    for j in range(len(pos)):
        cand = np.where(np.abs(mls_b - bk[j]) <= a.caliper * mls_b.std())[0]
        own.append(None if len(cand) < 50 else cand[np.argsort(np.linalg.norm(z_mls[cand] - zk[j], axis=1))[:50]])
    idk = np.array([j for j in range(len(pos)) if own[j] is not None])
    b0p = float(np.mean([share(bk[j], mls_b[own[j]]) for j in idk])) if len(idk) else float("nan")
    evalble = len(idk) >= 0.7 * len(pos) and len(idk) > 0 and 0.42 <= b0p <= 0.58
    print(f"positives with 50 matched decoys: {len(idk)} of {len(pos)}; plain B0 check {b0p:.3f}; EVALUABLE {evalble}", flush=True)
    union = sorted({int(i) for j in idk for i in own[j]})
    dsmi = [mls[i] for i in union]
    pos_in = {i: k for k, i in enumerate(union)}
    print(f"scoring {len(pos)} positives and {len(dsmi)} matched decoys with the production models ...", flush=True)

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

    Sp, Sd = score(pos), score(dsmi)
    res = dict(family=NAME, n=len(pos), groups=int(len(np.unique(lab))), matched=int(len(idk)), B0_plain=b0p, evaluable=bool(evalble))
    arms = {"W (bagged, production)": "Wbag", "W single (C input)": "Wsingle", "C": "C", "GF": "GF"}
    for nm_, k_ in arms.items():
        sh = np.array([share(Sp[k_][j], Sd[k_][[pos_in[i] for i in own[j]]]) if own[j] is not None else np.nan for j in range(len(pos))])
        res["cw_" + k_] = cw_mean(sh, lab, idk) if len(idk) else float("nan")
        res["plain_" + k_] = float(np.nanmean(sh))
        res["groups_" + k_] = {int(c_): float(np.nanmean(sh[(lab == c_) & np.isfinite(sh)])) if np.isfinite(sh[lab == c_]).any() else None for c_ in np.unique(lab)}
    print("\ncw-AUC vs 50 matched MLSMR decoys (cluster-weighted):")
    for nm_, k_ in arms.items():
        print(f"  {nm_:26s} cw {res['cw_' + k_]:.3f}  plain {res['plain_' + k_]:.3f}  per group {res['groups_' + k_]}")
    for k_ in ("Wbag", "C"):
        res["ge90_" + k_] = float((Sp[k_] >= 0.90).mean())
        res["ge95_" + k_] = float((Sp[k_] >= 0.95).mean())
        res["median_pct_" + k_] = float(np.median(Sp[k_]))
    print(f"\npercentile vs the whole MLSMR set: W bag median {res['median_pct_Wbag']:.3f}, >= 0.90 {res['ge90_Wbag']:.2f}, >= 0.95 {res['ge95_Wbag']:.2f}; C median {res['median_pct_C']:.3f}, >= 0.90 {res['ge90_C']:.2f}, >= 0.95 {res['ge95_C']:.2f}")
    out = pd.DataFrame(dict(smiles=pos, group=lab, maxsim_pool=ml_pos, pctW=Sp["Wbag"], pctW_single=Sp["Wsingle"], pctC=Sp["C"], pctGF=Sp["GF"]))
    print("\nlowest 6 by W percentile:")
    print(out.sort_values("pctW").head(6).round(3).to_string(index=False))
    if not evalble:
        reading = "NOT EVALUABLE (too few matched decoys or B0 check outside [0.42, 0.58]): percentiles only; no cw-AUC reading"
    else:
        w, c = res["cw_Wbag"], res["cw_C"]
        if w >= 0.90:
            reading = f"UNINFORMATIVE: W cw-AUC {w:.3f} >= 0.90, W already ranks this family; C {c:.3f}"
        else:
            reading = f"INFORMATIVE: W cw-AUC {w:.3f} < 0.90; C - W = {c - w:+.3f} -> C {'SUPPORTED' if c - w >= 0.05 else 'NOT SUPPORTED'} on this set (single descriptive read, 3 groups, all actives)"
    res["reading"] = reading
    print("\nREADING (as declared): " + reading)
    out.to_csv(R / "e205_lundbeck_scores.csv", index=False)
    (R / "e205_result.json").write_text(json.dumps(res, indent=1))
    print("wrote reports\\e205_lundbeck_scores.csv, e205_result.json")


if __name__ == "__main__":
    main()
