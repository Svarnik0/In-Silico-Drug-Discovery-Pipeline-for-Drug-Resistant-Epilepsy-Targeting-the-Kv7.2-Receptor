#!/usr/bin/env python
"""
E173 (declared in docs/experiment_log.md BEFORE it is run): DESCRIPTIVE sensitivity of E170 evaluation (B). Same 58 fresh actives, same arms (W1, WQ3 = + Q rows at 0.3, WQ1 = + Q rows at 1.0), but Q rows with Tanimoto >= T to ANY fresh active are removed for T in {no limit, 0.60, 0.45, 0.35}. Purpose: how much of the E170 (B) gain (+0.080 / +0.106) is analogue help. No gate and no adoption; reading: if WQ3 - W1 keeps a positive point estimate at T = 0.45 the gain is at least partly transfer; if it falls to about 0 or below the (B) gain was analogue help and only (A) (+0.023, not significant) stands. Predictions: WQ3 - W1 at T = 0.45 positive point estimate ~65 %, lower bound above 0 ~30 %; the gain shrinks monotonically as T falls ~85 %.
Usage: python scripts\\e173_qualitative_sensitivity.py [--workers 8] [--n-boot 5000]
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
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--folds", type=int, default=6)
    ap.add_argument("--ladder", action="store_true")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--drop-borderline", action="store_true")
    ap.add_argument("--source", choices=["chembl", "e112b"], default="chembl")
    ap.add_argument("--caliper", type=float, default=0.10)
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


    # ================= E170 =================
    from e133_overlap_audit import key14
    qt = bmk[bmk["class"].isin(["opener_qualitative", "opener_weak"])]
    lit_keys = {key14(s_) for s_ in lit}
    q, qk = [], set()
    for s_ in qt["smiles"].dropna():
        m_ = standardize(s_)
        if m_ is None:
            continue
        sm_ = Chem.MolToSmiles(m_)
        k_ = key14(sm_)
        if k_ in lit_keys or k_ in qk or max(DataStructs.BulkTanimotoSimilarity(MG.GetFingerprint(m_), pat_fp)) >= 0.70:
            continue
        qk.add(k_)
        q.append(sm_)
    print(f"Q rows: {len(qt)} in file, {len(q)} kept after key14 dedupe vs the potent rows and the patent guard")
    Xq = feats(q)
    litfp = [MG.GetFingerprint(Chem.MolFromSmiles(s_)) for s_ in lit]
    qfp = [MG.GetFingerprint(Chem.MolFromSmiles(s_)) for s_ in q]

    def block_u(smis, Xp):
        zp, bp = sc_all.transform(props(smis)), b0s(smis)
        negs, _ = match_idx(zp, z_med, med_b, bp, 20, 200, np.ones(len(med), bool))
        nidx = np.concatenate([negs[i] for i in range(len(smis))])
        return vstack(Xp, Xmed[nidx]), np.r_[np.ones(Xp.shape[0], int), np.zeros(len(nidx), int)]

    def train_mix(parts):
        Xa = addcol(X, np.zeros(len(y)))
        ya, sw = y.copy(), np.ones(len(y))
        for (Xb_, yb_), w_ in parts:
            Xa = vstack(Xa, addcol(Xb_, np.ones(Xb_.shape[0])))
            ya = np.concatenate([ya, yb_])
            sw = np.r_[sw, np.full(Xb_.shape[0], w_)]
        m = clone(base).fit(Xa, ya, sample_weight=sw)
        return lambda Xm: m.predict_proba(addcol(Xm, np.zeros(Xm.shape[0])))[:, 1]

    def arms(Lsm, LX, Qsm, QX):
        bl = block_u(Lsm, LX)
        out = {"W1": train_mix([(bl, 1.0)])}
        if len(Qsm):
            bq = block_u(Qsm, QX)
            out["WQ3"] = train_mix([(bl, 1.0), (bq, 0.3)])
            out["WQ1"] = train_mix([(bl, 1.0), (bq, 1.0)])
        else:
            out["WQ3"] = out["WQ1"] = out["W1"]
        return out

    keys = ("BASE", "B0", "W1", "WQ3", "WQ1")
    rng2 = np.random.default_rng(SEED)
    # ---- (B) fresh 58
    aud = pd.read_csv(R / "e166_audit_rows.csv", dtype=str, keep_default_na=False)
    aud = aud[(aud["usable"].str.lower() == "true") & (aud["label"] == "A")]
    cat = pd.concat([pd.read_csv(R / f_, dtype=str, keep_default_na=False) for f_ in ("e166_new_paper_compounds.csv", "e167_new_paper_compounds_2.csv")])
    cat = cat.merge(aud[["source", "compound"]], on=["source", "compound"], how="inner")
    fs = [Chem.MolToSmiles(standardize(s_)) for s_ in cat["smiles"] if standardize(s_) is not None]
    fkeys = {key14(s_) for s_ in fs}
    labp = np.asarray(butina(fs, 0.60)[0])
    zp_, bp_ = sc_all.transform(props(fs)), b0s(fs)
    ownB = []
    for j in range(len(fs)):
        cand = np.where(np.abs(mls_b - bp_[j]) <= a.caliper * mls_b.std())[0]
        ownB.append(None if len(cand) < 50 else cand[np.argsort(np.linalg.norm(z_mls[cand] - zp_[j], axis=1))[:50]])
    validB = np.array([o is not None for o in ownB])
    sharesB = lambda sc, ps: np.array([share(sc[j], ps[ownB[j]]) if ownB[j] is not None else np.nan for j in range(len(fs))])
    Xf = feats(fs)
    ffp = [MG.GetFingerprint(Chem.MolFromSmiles(s_)) for s_ in fs]
    simq = np.array([max(DataStructs.BulkTanimotoSimilarity(qfp[i], ffp)) for i in range(len(q))])
    print(f"max Tanimoto of each Q row to the fresh actives: median {np.median(simq):.2f}; >= 0.45: {(simq >= 0.45).sum()}; >= 0.60: {(simq >= 0.60).sum()}; >= 0.70: {(simq >= 0.70).sum()}")
    idB = np.where(validB)[0]
    rows_out = []
    for thr in (1.01, 0.60, 0.45, 0.35):
        qB = [i for i in range(len(q)) if key14(q[i]) not in fkeys and simq[i] < thr]
        mB = arms(lit, Xlit, [q[i] for i in qB], Xq[qB])
        perB = {"BASE": sharesB(base.predict_proba(Xf)[:, 1], base_pool)}
        for k_, fn_ in mB.items():
            perB[k_] = sharesB(fn_(Xf), fn_(Xmls))
        line = f"Q rows kept {len(qB):3d} (sim to fresh < {thr if thr < 1 else 'any'}): cw-AUC W1 {cw_mean(perB['W1'], labp, idB):.3f} WQ3 {cw_mean(perB['WQ3'], labp, idB):.3f} WQ1 {cw_mean(perB['WQ1'], labp, idB):.3f}"
        for k_ in ("WQ3", "WQ1"):
            d = cw_mean(perB[k_] - perB["W1"], labp, idB)
            ci = boot(perB[k_], labp, idB, a.n_boot, rng2, w=perB["W1"])
            line += f" | {k_}-W1 {d:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}]"
            rows_out.append((thr, k_, float(d), float(ci[0]), float(ci[1])))
        print(line, flush=True)
    (R / "e173_result.json").write_text(json.dumps(rows_out))
    print("\nREADING (descriptive only; no adoption): see whether WQ3 - W1 keeps a positive point estimate and a lower bound above 0 once Q rows >= 0.45 to a fresh active are removed.")


if __name__ == "__main__":
    main()
