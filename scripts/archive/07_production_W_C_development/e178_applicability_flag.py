#!/usr/bin/env python
"""
E178 (declared in docs/experiment_log.md BEFORE it is run): "know what the model does not know" (improvement item 3). Does distance to the training positives tell how far to trust a score, and can the vendor shortlist carry that confidence?
Signal: max Tanimoto (Morgan r2, 2048) to any TRAINING positive = dev HTS positives + literature positives (fresh-58 sample: the 238 literature rows that trained E168's W; Knopp sample: all 297 rows that trained production). Also reported: mean of the top-5 similarities and the spread (SD) of the 8 bag-member logits of models\\w_production.joblib.
Reliability sample (pooled, positives only): the 58 fresh actives (reports\\e168_rows.csv, column W1 = share of 50 matched decoys scored below, out-of-sample at that time) and the 101 Knopp actives (reports\\e175_locked_rows.csv, column PROD). Bands (fixed now, before any output): IN-DOMAIN max similarity >= 0.50; BORDERLINE 0.35-0.50; OUT-OF-DOMAIN < 0.35.
Declared reading: FLAG USEFUL if the mean score share of the IN-DOMAIN positives exceeds that of BORDERLINE + OUT-OF-DOMAIN positives by >= 0.10 with a group-cluster bootstrap (groups = set + Butina group, 5,000) lower bound > 0, and the mean share decreases monotonically IN > BORDERLINE > OUT. Predictions: FLAG USEFUL ~70 % (the fresh-58 curve and the Knopp failure both point the same way); monotone ~60 %.
Then (annotation, no gate): reports\\phase3_table_newW.csv (E175) gets the three signals and the band -> reports\\phase3_table_newW_ad.csv; the script prints how many compounds of the top 50 and top 100 by W (and by the original C2 rank) fall in each band. Limits: the flag finds false positives (high score, unknown chemistry) but cannot find false negatives: a compound from an unseen chemotype that the model ranks low stays unseen. The Knopp set is spent for the production model; here it is only described, nothing is refitted or tuned on it. Similarity to training positives is a proxy for domain, not a guarantee; with 159 positives in 2 sets the band edges are descriptive.
Usage: python scripts\\e178_applicability_flag.py --workers 8
"""
from __future__ import annotations
import argparse, json
import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem.inchi import MolToInchiKey
from scipy.stats import rankdata
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from chem_utils import standardize
from chembl_variant_eval import FILES, addcol, load_smiles, vstack
from common import DIRS, ensure_directories
from company_eval import butina, share
from gc_v2_decoys import props
from icagen_eval import MG, PASSED, boot, col, cw_mean
from loco_company_eval import match_idx
from train_hts_models import compute_features
from transfer_chembl_test import SEED, dev_features, fit, matrix

RDLogger.DisableLog("rdApp.*")
TH = 0.45


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--assign", type=int, default=10)
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--folds", type=int, default=6)
    ap.add_argument("--ladder", action="store_true")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--drop-borderline", action="store_true")
    ap.add_argument("--source", choices=["chembl", "e112b"], default="chembl")
    ap.add_argument("--caliper", type=float, default=0.10)
    ap.add_argument("--score-locked", action="store_true")
    a = ap.parse_args()
    ensure_directories()
    sfx = "_e116_" + a.source + ("_noborderline" if a.drop_borderline else "")
    P, R = DIRS["processed"], DIRS["reports"]
    par = dict(json.loads((R / "hts_final_candidate.json").read_text())["params"])
    if a.quick:
        par["iters"] = min(par["iters"], 30)
    rng = np.random.default_rng(SEED)
    sp = pd.read_csv(P / "hts_split.csv")
    dev = sp[sp["split"] == "dev"].reset_index(drop=True)
    y = dev["label"].to_numpy().astype(int)
    counts, desc = dev_features(dev, a.workers)
    keep = np.where((counts > 0).sum(axis=0) >= 10)[0]
    X = matrix(counts, desc, keep)
    scal = StandardScaler().fit(props(dev["smiles_std"]))
    b0 = LogisticRegression(max_iter=2000, class_weight="balanced").fit(scal.transform(props(dev["smiles_std"])), y)
    b0s = lambda smi: b0.decision_function(scal.transform(props(list(smi))))

    # ---- frozen patent sets: guard only ----
    c = pd.read_csv(R / "bindingdb_candidates.csv", dtype=str, keep_default_na=False)
    src, smi = col(c, "source"), col(c, "smiles", "bindingdb_smiles", "smiles_std")
    c = c[c[src].isin(PASSED)]
    if "new_positive" in c.columns:
        c = c[c["new_positive"].str.lower().isin(["true", "1", "yes"])]
    icagen = list(c[c[smi].map(lambda s: Chem.MolFromSmiles(s) is not None)][smi].drop_duplicates())
    ang = []
    for n_, f in FILES.items():
        ang += load_smiles(R / f)
    bh_path = R / "e54_s4_parsed_novel.csv"
    if bh_path.exists():
        bio = load_smiles(bh_path)
    else:
        d = pd.read_csv(R / "e54_s4_parsed.csv", dtype=str, keep_default_na=False)
        d = d[pd.to_numeric(d["ec50_uM"], errors="coerce") <= 1.0]
        bio = [s for s in d["smiles"] if Chem.MolFromSmiles(s) is not None]
    pat_fp = [MG.GetFingerprint(Chem.MolFromSmiles(s)) for s in icagen + ang + bio]

    # ---- literature positives (E112b) ----
    bmk = pd.read_csv(P / "kv7_benchmark_compounds.csv")
    if a.source == "chembl":
        tab = bmk[bmk["class"] == "opener_potent"].copy()
        tab["family"] = "chembl"
    else:
        tab = pd.read_csv(R / "e112b_trainable.csv")
        tab = tab[tab["label"] == "opener"].copy()
        if a.drop_borderline:
            tab = tab[tab["borderline"].astype(int) == 0]
    ik, lit, fam = set(), [], []
    for s, fm in zip(tab["smiles"], tab["family"]):
        m_ = standardize(s)
        if m_ is None:
            continue
        k = MolToInchiKey(m_)[:14]
        if k in ik:
            continue
        ik.add(k)
        lit.append(Chem.MolToSmiles(m_))
        fam.append(fm)
    n_unique = len(lit)
    keepm = np.array([max(DataStructs.BulkTanimotoSimilarity(MG.GetFingerprint(Chem.MolFromSmiles(s)), pat_fp)) < 0.70 for s in lit])
    lit = [s for s, k_ in zip(lit, keepm) if k_]
    fam = np.array([f for f, k_ in zip(fam, keepm) if k_])
    # ---- E169: the 58 fresh actives (E166 usable) join the literature block, same E116 guard (>= 0.70 to patent sets removed) ----
    aud = pd.read_csv(R / "e166_audit_rows.csv", dtype=str, keep_default_na=False)
    aud = aud[(aud["usable"].str.lower() == "true") & (aud["label"] == "A")]
    cat = pd.concat([pd.read_csv(R / f_, dtype=str, keep_default_na=False) for f_ in ("e166_new_paper_compounds.csv", "e167_new_paper_compounds_2.csv", "e171_wang_grtx_rows.csv")])
    cat = cat.merge(aud[["source", "compound"]], on=["source", "compound"], how="inner")
    n_fresh = 0
    for s_, src_n in zip(cat["smiles"], cat["source"]):
        m_ = standardize(s_)
        if m_ is None:
            continue
        sm_ = Chem.MolToSmiles(m_)
        if sm_ in lit or max(DataStructs.BulkTanimotoSimilarity(MG.GetFingerprint(m_), pat_fp)) >= 0.70:
            continue
        lit.append(sm_)
        fam = np.append(fam, src_n)
        n_fresh += 1
    print(f"fresh actives appended to the literature block: {n_fresh} (literature rows now {len(lit)})")
    pot = tab
    print(f"E112c positives {len(pot)}, unique {n_unique}, kept after removing >= 0.70 to patent sets {len(lit)}; drop_borderline={a.drop_borderline}")
    lab_all, lfp = butina(lit, 0.60)
    nclus = len(np.unique(lab_all))
    print(f"chemotype groups (Butina 0.60): {nclus}; largest {np.bincount(lab_all).max()}")
    fold_of = np.zeros(len(lit), int)
    a.folds = min(a.folds, nclus)
    for f_, (_, te) in enumerate(GroupKFold(a.folds).split(np.zeros(len(lit)), groups=lab_all)):
        fold_of[te] = f_
    print("fold sizes:", [int((fold_of == f_).sum()) for f_ in range(a.folds)])

    # ---- pools (as E66) ----
    mls = []
    for s in pd.read_csv(P / "hts_unused_inactives.csv")["smiles"]:
        m_ = standardize(s)
        if m_ is not None:
            mls.append(Chem.MolToSmiles(m_))
    locked = [x for x in sp.loc[(sp["split"] == "locked") & (sp["label"] == 0), "smiles_std"] if isinstance(x, str) and Chem.MolFromSmiles(x) is not None]
    mls = list(dict.fromkeys(mls + locked))
    raw = pd.read_csv(P / "e63_medchem_pool.csv")
    hts_fp = [MG.GetFingerprint(Chem.MolFromSmiles(s)) for s in sp.loc[sp["label"] == 1, "smiles_std"] if isinstance(s, str) and Chem.MolFromSmiles(s) is not None]
    bm_fp = [MG.GetFingerprint(Chem.MolFromSmiles(s)) for s in bmk["smiles"] if isinstance(s, str) and Chem.MolFromSmiles(s) is not None]
    guard = hts_fp + bm_fp + pat_fp
    med = []
    for s in raw["smiles"].dropna():
        m_ = standardize(s)
        if m_ is None or not (12 <= m_.GetNumHeavyAtoms() <= 50):
            continue
        if max(DataStructs.BulkTanimotoSimilarity(MG.GetFingerprint(m_), guard)) >= 0.50:
            continue
        med.append(Chem.MolToSmiles(m_))
    med = list(dict.fromkeys(med))
    print(f"MLSMR pool {len(mls)}, MEDCHEM pool {len(med)}")
    mls_props, med_props = props(mls), props(med)
    mls_b, med_b = b0s(mls), b0s(med)
    mc, md = compute_features(mls, a.workers)
    Xmls = matrix(mc, md, keep)
    mc, md = compute_features(med, a.workers)
    Xmed = matrix(mc, md, keep)
    sc_all = StandardScaler().fit(np.vstack([props(lit), mls_props, med_props]))
    z_med, z_mls = sc_all.transform(med_props), sc_all.transform(mls_props)

    def feats(smiles):
        cc, dd = compute_features(list(smiles), a.workers)
        return matrix(cc, dd, keep)

    Xlit = feats(lit)

    def block(idx, kind, seed=0):
        ext = [lit[i] for i in idx]
        zp, bp = sc_all.transform(props(ext)), b0s(ext)
        avail = np.ones(len(med), bool)
        if kind == "CTRL":
            r = np.random.default_rng(SEED + 7 * seed)
            pseudo, avail = match_idx(zp, z_med, med_b, bp, 1, 20, avail, rng=r, random_top=20)
            pidx = np.array([pseudo[i][0] for i in range(len(ext))])
            Xp, bz, bbp = Xmed[pidx], z_med[pidx], med_b[pidx]
        else:
            Xp, bz, bbp = Xlit[idx], zp, bp
        if kind == "L1":
            return Xp, np.ones(Xp.shape[0], int)
        negs, _ = match_idx(bz, z_med, med_b, bbp, 20, 200, avail)
        nidx = np.concatenate([negs[i] for i in range(len(bz))])
        return vstack(Xp, Xmed[nidx]), np.r_[np.ones(Xp.shape[0], int), np.zeros(len(nidx), int)]

    def train(Xb, yb):
        Xa = vstack(addcol(X, np.zeros(len(y))), addcol(Xb, np.ones(Xb.shape[0])))
        m = fit(Xa, np.concatenate([y, yb]), par)
        return lambda Xm: m.predict_proba(addcol(Xm, np.zeros(Xm.shape[0])))[:, 1]

    base = fit(X, y, par)
    base_pool = base.predict_proba(Xmls)[:, 1]

    # preflight: the weighted / ChEMBL-only arms rebuild the estimator with sklearn.clone(base); stop early if that does not work for this model type
    try:
        _t = clone(base).fit(X[:300], y[:300] if len(set(y[:300])) > 1 else y[:300], sample_weight=np.ones(300))
        _t.predict_proba(X[:5])
    except Exception as e_:
        raise SystemExit(f"PREFLIGHT FAILED: base model cannot be cloned/fitted with sample_weight ({type(base).__name__}: {e_}). Send this message; do not run further.")
    print(f"preflight ok: {type(base).__name__} clones and accepts sample_weight")
    WLIT = 0.3
    BLENDS = {"S25": 0.25, "S50": 0.50}

    def train_w(Xb, yb, w=WLIT):
        Xa = vstack(addcol(X, np.zeros(len(y))), addcol(Xb, np.ones(Xb.shape[0])))
        sw = np.r_[np.ones(len(y)), np.full(Xb.shape[0], w)]
        m = clone(base).fit(Xa, np.concatenate([y, yb]), sample_weight=sw)
        return lambda Xm: m.predict_proba(addcol(Xm, np.zeros(Xm.shape[0])))[:, 1]

    def train_ch(Xb, yb):
        m = clone(base).fit(Xb, yb)
        return lambda Xm: m.predict_proba(Xm)[:, 1]

    def pct(ref):
        s_ = np.sort(ref)
        return lambda v: (np.searchsorted(s_, v, "left") + np.searchsorted(s_, v, "right")) / (2.0 * len(s_))

    def arm_scores(fn_ch_or_base_h, base_h, ch_h, ch_pool, wch):
        pb, pc = pct(base_pool), pct(ch_pool)
        return (1 - wch) * pb(base_h) + wch * pc(ch_h), (1 - wch) * pb(base_pool) + wch * pc(ch_pool)

    n = len(lit)
    valid = np.zeros(n, bool)
    import joblib
    lg_ = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    dpos = [MG.GetFingerprint(Chem.MolFromSmiles(s_)) for s_ in dev.loc[y == 1, "smiles_std"]]
    nlit = len(lit) - n_fresh
    lit_fp = [MG.GetFingerprint(Chem.MolFromSmiles(s_)) for s_ in lit]
    fp0 = dpos + lit_fp[:nlit]      # training positives at the time of E168
    fp1 = dpos + lit_fp             # training positives of the production model

    def sig(smis, fps):
        out = []
        for s_ in smis:
            sims = np.sort(np.array(DataStructs.BulkTanimotoSimilarity(MG.GetFingerprint(Chem.MolFromSmiles(s_)), fps)))[::-1]
            out.append((sims[0], sims[:5].mean()))
        return np.array(out)

    band = lambda v: np.where(v >= 0.50, "IN", np.where(v >= 0.35, "BORDER", "OUT"))
    f58 = pd.read_csv(R / "e168_rows.csv")
    k101 = pd.read_csv(R / "e175_locked_rows.csv")
    sA, sB = sig(list(f58["smiles"]), fp0), sig(list(k101["smiles"]), fp1)
    P = pd.concat([
        pd.DataFrame(dict(set="fresh58", smiles=f58["smiles"], maxsim=sA[:, 0], top5=sA[:, 1], share=f58["W1"].to_numpy(), grp="f" + f58["group"].astype(str))),
        pd.DataFrame(dict(set="knopp", smiles=k101["smiles"], maxsim=sB[:, 0], top5=sB[:, 1], share=k101["PROD"].to_numpy(), grp="k" + k101["group"].astype(str)))], ignore_index=True)
    P = P.dropna(subset=["share"]).reset_index(drop=True)
    P["band"] = band(P["maxsim"].to_numpy())
    print("mean score share (share of matched decoys scored below) by band:")
    for st in ("fresh58", "knopp", "pooled"):
        q = P if st == "pooled" else P[P["set"] == st]
        print(f"  {st:8s} " + "  ".join(f"{b}: n={int((q['band'] == b).sum()):3d} mean {q.loc[q['band'] == b, 'share'].mean():.3f}" for b in ("IN", "BORDER", "OUT")))
    rng = np.random.default_rng(SEED)
    ug = P["grp"].unique()
    isin = (P["band"] == "IN").to_numpy()
    sh = P["share"].to_numpy()
    gidx = {g: np.where(P["grp"] == g)[0] for g in ug}
    ds = []
    for _ in range(5000):
        ii = np.concatenate([gidx[g] for g in rng.choice(ug, len(ug))])
        a_, b_ = ii[isin[ii]], ii[~isin[ii]]
        if len(a_) and len(b_):
            ds.append(sh[a_].mean() - sh[b_].mean())
    lo, hi = np.percentile(ds, [2.5, 97.5])
    d0 = sh[isin].mean() - sh[~isin].mean()
    mono = (lambda m: m[0] > m[1] > m[2])([P.loc[P["band"] == b, "share"].mean() for b in ("IN", "BORDER", "OUT")]) if all((P["band"] == b).any() for b in ("IN", "BORDER", "OUT")) else False
    print(f"\nIN minus (BORDER+OUT) = {d0:+.3f}  95% group-bootstrap [{lo:+.3f}, {hi:+.3f}]; monotone IN > BORDER > OUT: {mono}")
    print(f"READING (as declared): {'FLAG USEFUL' if (d0 >= 0.10 and lo > 0 and mono) else 'FLAG NOT SHOWN USEFUL'}")

    # ---- annotation of the vendor table
    prod = joblib.load(R.parent / "models" / "w_production.joblib")
    tab = pd.read_csv(R / "phase3_table_newW.csv")
    Xv = addcol(feats(list(tab["smiles"])), np.zeros(len(tab)))
    spread = np.vstack([lg_(m.predict_proba(Xv)[:, 1]) for m in prod["members"]]).std(axis=0)
    sv = sig(list(tab["smiles"]), fp1)
    tab["max_sim_train_pos"], tab["top5_sim_train_pos"], tab["bag_sd"] = sv[:, 0], sv[:, 1], spread
    tab["ad_band"] = band(sv[:, 0])
    tab.to_csv(R / "phase3_table_newW_ad.csv", index=False)
    print("\nvendor table (2,000) bands: " + ", ".join(f"{b} {int((tab['ad_band'] == b).sum())}" for b in ("IN", "BORDER", "OUT")))
    for nm, rcol in (("W rank", "rank"), ("original C2 rank", "rank_C2_orig")):
        for k in (50, 100):
            t = tab.nsmallest(k, rcol)
            print(f"  top {k:3d} by {nm}: " + ", ".join(f"{b} {int((t['ad_band'] == b).sum())}" for b in ("IN", "BORDER", "OUT")) + f"; median bag SD {t['bag_sd'].median():.2f}")
    print("wrote reports\\phase3_table_newW_ad.csv")


if __name__ == "__main__":
    main()
