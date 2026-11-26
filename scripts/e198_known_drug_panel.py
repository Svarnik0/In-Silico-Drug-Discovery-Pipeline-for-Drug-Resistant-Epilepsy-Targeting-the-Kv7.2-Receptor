#!/usr/bin/env python
"""
E198 (declared in docs/experiment_log.md BEFORE it is run): KNOWN-DRUG PANEL. Does the production scorer rank known Kv7 openers high, and approved drugs / antiseizure drugs / Kv7 blockers low?
Panel = reports\\e198_known_drug_panel.csv (55 compounds): role A potent clinical/tool Kv7 openers (11), B weak or repurposed openers (4: diclofenac, meclofenamic acid, niflumic acid, celecoxib), BLK Kv7 blockers (2), AED antiseizure drugs (14), DRUG other approved drugs (24).
Scorers: the E197 production W (w_production_v2 inside models\\c_production.joblib) and production C. Descriptive only, no gate; nothing is trained here.
Per compound: percentile of W and of C against the MLSMR reference set (what a library screen would see), rank inside the panel, max Tanimoto to the training pool and to the dev HTS positives, and a TRAINED flag (>= 0.70 to either, or an exact structure match): trained compounds are scored in-sample and are reported separately.
Reported: for all and for the not-trained subset: AUC of openers (A+B, and A alone) vs non-openers (BLK+AED+DRUG), share of openers at percentile >= 0.95 and >= 0.90, median percentile, share of non-openers at >= 0.90 (false hits).
Declared reading ('ranks high enough'): the not-trained A compounds have median W (or C) percentile >= 0.90 AND the share of non-openers at >= 0.90 is <= 0.15; with fewer than 4 not-trained A compounds the reading is 'too few unseen compounds: in-sample check only'.
Usage: python scripts\\e198_known_drug_panel.py --workers 8     (needs E197 to have run)
"""
from __future__ import annotations
import argparse
import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from sklearn.metrics import roc_auc_score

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
    a = ap.parse_args()
    ensure_directories()
    import joblib
    P, R = DIRS["processed"], DIRS["reports"]
    mp = R.parent / "models" / "c_production.joblib"
    if not mp.exists():
        raise SystemExit("models\\c_production.joblib not found: run scripts\\e197_production_wc.py first")
    M = joblib.load(mp)
    panel = pd.read_csv(R / "e198_known_drug_panel.csv")
    smi = []
    for s_ in panel["smiles"]:
        m_ = standardize(s_)
        smi.append(Chem.MolToSmiles(m_) if m_ is not None else None)
    panel["smiles_std"] = smi
    panel = panel[panel["smiles_std"].notna()].reset_index(drop=True)
    smi = list(panel["smiles_std"])

    sp = pd.read_csv(P / "hts_split.csv")
    dev = sp[sp["split"] == "dev"].reset_index(drop=True)
    counts, desc = dev_features(dev, a.workers)
    keep = np.where((counts > 0).sum(axis=0) >= 10)[0]
    cc, dd = compute_features(smi, a.workers)
    Xn = matrix(cc, dd, keep)

    lg = lambda p_: np.log(np.clip(p_, 0.005, 0.995) / (1 - np.clip(p_, 0.005, 0.995)))
    lgit = lambda p_: np.log(np.clip(p_, 1e-6, 1 - 1e-6) / (1 - np.clip(p_, 1e-6, 1 - 1e-6)))
    pct_of = lambda srt, v: (np.searchsorted(srt, v, "left") + np.searchsorted(srt, v, "right")) / (2.0 * len(srt))

    def member_logits(ms, Xm):
        Z = addcol(Xm, np.zeros(Xm.shape[0]))
        return np.vstack([lgit(m.predict_proba(Z)[:, 1]) for m in ms])

    def feat_mat(pw, pg, mh, ml, u):
        lw, lgf = lg(pw), lg(pg)
        return np.c_[lw, lgf, mh, ml, u, lw * ml, lgf * (mh - ml)]

    Ln = member_logits(M["prod"], Xn)
    lw = Ln.mean(axis=0)
    pw = pct_of(M["w_srt"], lw)
    pwB = pct_of(M["wB_srt"], member_logits(M["prodB"], Xn).mean(axis=0))
    if M["u_bag"]:
        u = np.std([pct_of(M["mem_srts"][i_], Ln[i_]) for i_ in range(Ln.shape[0])], axis=0)
    else:
        Ls = member_logits(M["subs"], Xn)
        u = np.std([pct_of(M["mem_srts"][i_], Ls[i_]) for i_ in range(Ls.shape[0])], axis=0)
    from gf_followup_eval import GF
    gf = GF(R, a.workers)
    g_sorted = M["g_sorted"]
    g_raw = np.asarray(gf(smi), float)
    pg = np.where(np.isfinite(g_raw), pct_of(g_sorted, g_raw), 0.5)
    fps = [MG.GetFingerprint(Chem.MolFromSmiles(s_)) for s_ in smi]
    pool_fp = [MG.GetFingerprint(Chem.MolFromSmiles(s_)) for s_ in M["pool"]]
    dpos_fp = [MG.GetFingerprint(Chem.MolFromSmiles(s_)) for s_ in M["dpos_smiles"] if isinstance(s_, str) and Chem.MolFromSmiles(s_) is not None]
    mh = np.array([max(DataStructs.BulkTanimotoSimilarity(f_, dpos_fp)) for f_ in fps])
    ml = np.array([max(DataStructs.BulkTanimotoSimilarity(f_, pool_fp)) for f_ in fps])
    cm = M["meta"].decision_function(M["sc_m"].transform(feat_mat(pw, pg, mh, ml, u)))
    pc = pct_of(M["c_srt"], cm)
    panel["pctW"], panel["pctC"], panel["pctGF"] = pwB, pc, pg
    panel["pctW_single"] = pw
    panel["maxsim_pool"], panel["maxsim_HTS"] = ml, mh
    panel["trained"] = (ml >= 0.70) | (mh >= 0.70)
    panel["rank_W"] = panel["pctW"].rank(ascending=False, method="first").astype(int)
    panel["rank_C"] = panel["pctC"].rank(ascending=False, method="first").astype(int)
    panel.to_csv(R / "e198_panel_scores.csv", index=False)
    print(f"production recipe: W ranking = 8-member bag; C input W {'bagged' if M['use_bag'] else 'single'}, feature variant {M['vkey']}; panel {len(panel)} compounds, {int(panel['trained'].sum())} flagged TRAINED (>= 0.70 to the pool or the HTS positives)\n")
    show = panel.sort_values("pctW", ascending=False)[["name", "role", "trained", "maxsim_pool", "pctW", "pctC", "pctGF", "rank_W", "rank_C"]]
    print(show.round(3).to_string(index=False))

    op = panel["role"].isin(["A", "B"])
    for tag, sub in (("ALL", np.ones(len(panel), bool)), ("NOT TRAINED", ~panel["trained"].to_numpy())):
        d = panel[sub]
        o = d["role"].isin(["A", "B"]).to_numpy()
        oa = (d["role"] == "A").to_numpy()
        ne = d["role"].isin(["BLK", "AED", "DRUG"]).to_numpy()
        print(f"\n{tag}: openers {int(o.sum())} (A {int(oa.sum())}), non-openers {int(ne.sum())}")
        if o.sum() == 0 or ne.sum() == 0:
            print("  nothing to compare")
            continue
        for sc in ("pctW", "pctC", "pctGF"):
            v = d[sc].to_numpy()
            yy = np.r_[np.ones(int(o.sum())), np.zeros(int(ne.sum()))]
            auc = roc_auc_score(yy, np.r_[v[o], v[ne]])
            aucA = roc_auc_score(np.r_[np.ones(int(oa.sum())), np.zeros(int(ne.sum()))], np.r_[v[oa], v[ne]]) if oa.sum() else float("nan")
            print(f"  {sc:6s} AUC openers vs non-openers {auc:.3f} (A only {aucA:.3f}); openers >= 0.95: {(v[o] >= 0.95).mean():.2f}, >= 0.90: {(v[o] >= 0.90).mean():.2f}, median {np.median(v[o]):.3f}; non-openers >= 0.90: {(v[ne] >= 0.90).mean():.2f}, median {np.median(v[ne]):.3f}")
    d = panel[~panel["trained"] & (panel["role"] == "A")]
    ne = panel[panel["role"].isin(["BLK", "AED", "DRUG"])]
    print("\nREADING (as declared):")
    if len(d) < 4:
        print(f"  too few unseen A compounds ({len(d)}): in-sample check only; the table above shows whether the trained openers are at least recovered")
    else:
        for sc in ("pctW", "pctC"):
            ok = np.median(d[sc]) >= 0.90 and (ne[sc] >= 0.90).mean() <= 0.15
            print(f"  {sc}: unseen A median {np.median(d[sc]):.3f}, non-openers >= 0.90 {(ne[sc] >= 0.90).mean():.2f} -> {'RANKS HIGH ENOUGH' if ok else 'NOT HIGH ENOUGH'}")
    print("\nwrote reports\\e198_panel_scores.csv")


if __name__ == "__main__":
    main()
