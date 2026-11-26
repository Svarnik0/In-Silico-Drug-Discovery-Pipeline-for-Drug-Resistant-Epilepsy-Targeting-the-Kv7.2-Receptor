#!/usr/bin/env python
"""
E177 (declared in docs/experiment_log.md BEFORE it is run): DESCRIPTIVE diagnosis of the E175 locked-set failure (Knopp cw-AUC: BASE 0.236, PRODUCTION 0.428). No gate, no model change, no refit; nothing here may be used to tune the model on the Knopp set (the locked set was scored once; this only asks why).
Questions: (1) what do the HTS data say about the Knopp chemistry? For each of the 101 Knopp actives: max Tanimoto (Morgan r2, 2048) to any HTS compound (dev + locked rows of hts_split.csv), to HTS positives, to HTS inactives; number of HTS inactives and positives within Tanimoto >= 0.5 and >= 0.6. (2) How many HTS compounds carry the Knopp core, SMARTS O=C[NX3;H1]c1nc2ccccc2n1[#6] (2-acylamino-1-substituted benzimidazole), and how many of them are positives? (3) The same for any 2-acylaminobenzimidazole. (4) Max Tanimoto of the Knopp actives to the literature training rows. For contrast, the share of HTS positives with a thiocarbonyl.
Readings (descriptive hypotheses): H-A the core is present in the HTS as INACTIVES (>= 20 HTS compounds with the core and <= 2 positives) -> the model learned the core as inactive (label conflict between thallium-flux HTS and patch-clamp patent data); H-B the core is nearly absent from the HTS (< 5 compounds) -> lack of coverage, not conflict. Predictions: H-A ~35 %, H-B ~45 %, neither ~20 %.
Usage: python scripts\\e177_knopp_diagnosis.py --workers 8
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
    kn = pd.read_csv(R / "e172_knopp_patent_rows.csv", dtype=str, keep_default_na=False)
    kn = kn[kn["label"] == "A"].reset_index(drop=True)
    ks = [Chem.MolToSmiles(standardize(s_)) for s_ in kn["smiles"]]
    hs = sp.dropna(subset=["smiles_std"]).reset_index(drop=True)
    hm = [Chem.MolFromSmiles(s_) for s_ in hs["smiles_std"]]
    okh = np.array([m_ is not None for m_ in hm])
    hs = hs[okh].reset_index(drop=True)
    hm = [m_ for m_ in hm if m_ is not None]
    hfp = [MG.GetFingerprint(m_) for m_ in hm]
    hy = hs["label"].to_numpy().astype(int)
    print(f"HTS rows {len(hs)} (positives {int(hy.sum())})")
    rows_ = []
    for s_ in ks:
        sims = np.array(DataStructs.BulkTanimotoSimilarity(MG.GetFingerprint(Chem.MolFromSmiles(s_)), hfp))
        rows_.append(dict(smiles=s_, max_any=sims.max(), max_pos=sims[hy == 1].max(), max_inact=sims[hy == 0].max(),
                          n_inact_050=int(((sims >= 0.5) & (hy == 0)).sum()), n_pos_050=int(((sims >= 0.5) & (hy == 1)).sum()),
                          n_inact_060=int(((sims >= 0.6) & (hy == 0)).sum()), n_pos_060=int(((sims >= 0.6) & (hy == 1)).sum())))
    d = pd.DataFrame(rows_)
    print("\nKnopp actives vs HTS (101 compounds): quartiles")
    print(d[["max_any", "max_pos", "max_inact", "n_inact_050", "n_pos_050", "n_inact_060", "n_pos_060"]].describe().loc[["min", "25%", "50%", "75%", "max"]].round(2).to_string())
    print(f"\nKnopp actives with >= 1 HTS inactive within 0.5: {(d['n_inact_050'] > 0).sum()}; with >= 1 HTS positive within 0.5: {(d['n_pos_050'] > 0).sum()}; with >= 1 HTS inactive within 0.6: {(d['n_inact_060'] > 0).sum()}")
    pat = Chem.MolFromSmarts("O=C[NX3;H1]c1nc2ccccc2n1[#6]")
    has = np.array([m_.HasSubstructMatch(pat) for m_ in hm])
    print(f"\nHTS compounds with the Knopp core (2-acylamino-1-substituted benzimidazole): {int(has.sum())}; positives among them {int(hy[has].sum())}")
    print(f"Knopp actives carrying that SMARTS: {sum(Chem.MolFromSmiles(s_).HasSubstructMatch(pat) for s_ in ks)} of {len(ks)}")
    pat2 = Chem.MolFromSmarts("O=C[NX3;H1]c1nc2ccccc2n1")
    has2 = np.array([m_.HasSubstructMatch(pat2) for m_ in hm])
    print(f"HTS compounds with any 2-acylaminobenzimidazole: {int(has2.sum())}; positives {int(hy[has2].sum())}")
    lfp = [MG.GetFingerprint(Chem.MolFromSmiles(s_)) for s_ in lit]
    ml = np.array([max(DataStructs.BulkTanimotoSimilarity(MG.GetFingerprint(Chem.MolFromSmiles(s_)), lfp)) for s_ in ks])
    print(f"\nmax Tanimoto of Knopp actives to the {len(lit)} literature training rows: median {np.median(ml):.2f}, max {ml.max():.2f}")
    thio = Chem.MolFromSmarts("C=S")
    ht = np.array([m_.HasSubstructMatch(thio) for m_ in hm])
    print(f"for contrast: HTS positives with a thiocarbonyl {int(hy[ht].sum())} of {int(hy.sum())} positives")
    nh, npos = int(has.sum()), int(hy[has].sum())
    rd = "H-A (core present as HTS inactives)" if (nh >= 20 and npos <= 2) else ("H-B (core nearly absent from the HTS)" if nh < 5 else "neither")
    print(f"\nREADING (descriptive): {rd}")
    d.to_csv(R / "e177_knopp_neighbours.csv", index=False)


if __name__ == "__main__":
    main()
