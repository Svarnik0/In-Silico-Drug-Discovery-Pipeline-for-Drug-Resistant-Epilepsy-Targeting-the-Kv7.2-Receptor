#!/usr/bin/env python
"""
E170 (declared in docs/experiment_log.md BEFORE it is run): do the weaker ChEMBL benchmark openers help as extra W training positives? (user item 2 of the goal list, 2026-11-21.)
Extra set Q = kv7_benchmark_compounds.csv rows of class opener_qualitative (165) and opener_weak (16), after: standardisation, unique key14, removal of any key14 already in the 238 potent literature positives, removal of rows >= 0.70 Tanimoto to the patent sets (E116 guard). Q rows have no usable EC50 (qualitative or weak), so their labels are less certain than the 238 potent ones.
Arms (all with dev HTS, E116 construction, 20 matched MEDCHEM negatives per positive): W1 = dev + potent literature rows at weight 1.0 (the adopted weight); WQ3 = W1 + Q rows at weight 0.3; WQ1 = W1 + Q rows at weight 1.0; BASE. Single models (no bag).
Evaluations: (A) E161 transfer CV on the 238 potent positives (6 group folds, 3 repeats, same E116 external-row rule: external rows >= 0.45 to the held-out fold removed; the same rule is applied to Q rows), cw-AUC by Butina 0.60 group, bootstrap 5,000. (B) the 58 fresh E166 actives, never trained on here (E168 scoring: 50 matched MLSMR decoys, 6 groups); Q rows whose key14 equals a fresh active are removed from training for this evaluation and counted. (C) library check: E78 structure-key-clean P vs R AUC, models trained on dev + all potent rows (+ Q).
Gates (fixed now). An arm X in {WQ3, WQ1} is Q HELPS if (X - W1 >= +0.02 with cluster-bootstrap lower bound > 0 in (A) OR in (B)) AND point differences in (A) and (B) are both > -0.01 AND library X - W1 >= -0.01. Q HARMS if X - W1 <= -0.02 with upper bound < 0 in (A) or (B). Otherwise NO GAIN. INCONCLUSIVE if the matching check fails (B0 plain outside 0.42-0.58 in A or B) or > 30 % off-support. An arm that HELPS is only ELIGIBLE: it still needs its own dev-HTS gate (c) (a later script) before production.
Predictions: NO GAIN ~60 %, Q HELPS ~30 % (more chemotypes, but noisy labels), Q HARMS ~10 %; WQ3 >= WQ1 in (A) ~60 %.
Limits: Q labels are qualitative; 6 groups in (B), 23 in (A); single models; nothing is adopted or saved by this script.
Usage: python scripts\\e170_qualitative_positives_test.py [--workers 8] [--repeats 3] [--n-boot 5000]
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

    n = len(lit)
    keys = ("BASE", "B0", "W1", "WQ3", "WQ1")
    reps = []
    fold0 = fold_of.copy()
    sizes = np.bincount(lab_all)
    valid = np.zeros(n, bool)
    for rep in range(a.repeats):
        if rep == 0:
            fold_of = fold0.copy()
        else:
            rg = np.random.default_rng(SEED + 101 * rep)
            order = sorted(range(len(sizes)), key=lambda g: (-sizes[g], rg.random()))
            load = np.zeros(a.folds)
            gfm = {}
            for g in order:
                f_ = int(np.argmin(load + 1e-6 * rg.random(a.folds)))
                gfm[g] = f_
                load[f_] += sizes[g]
            fold_of = np.array([gfm[g] for g in lab_all])
        per = {k: np.full(n, np.nan) for k in keys}
        for f_ in range(a.folds):
            held = np.where(fold_of == f_)[0]
            other = np.where(fold_of != f_)[0]
            hsm = [lit[i] for i in held]
            zh, bh = sc_all.transform(props(hsm)), b0s(hsm)
            own = []
            for j in range(len(held)):
                cand = np.where(np.abs(mls_b - bh[j]) <= a.caliper * mls_b.std())[0]
                own.append(None if len(cand) < 50 else cand[np.argsort(np.linalg.norm(z_mls[cand] - zh[j], axis=1))[:50]])
            valid[held] = np.array([o is not None for o in own])
            shares = lambda sc, ps, own=own, held=held: np.array([share(sc[j], ps[own[j]]) if own[j] is not None else np.nan for j in range(len(held))])
            hfp = [litfp[i] for i in held]
            k45 = other[np.array([max(DataStructs.BulkTanimotoSimilarity(litfp[i], hfp)) for i in other]) < TH]
            qsel = np.array([i for i in range(len(q)) if max(DataStructs.BulkTanimotoSimilarity(qfp[i], hfp)) < TH], int)
            Xh = Xlit[held]
            per["BASE"][held] = shares(base.predict_proba(Xh)[:, 1], base_pool)
            per["B0"][held] = shares(b0s(hsm), mls_b)
            mdl = arms([lit[i] for i in k45], Xlit[k45], [q[i] for i in qsel], Xq[qsel])
            for k_, fn_ in mdl.items():
                per[k_][held] = shares(fn_(Xh), fn_(Xmls))
            print(f"rep {rep} fold {f_}: held {len(held)}; potent external {len(k45)}; Q kept {len(qsel)} of {len(q)}", flush=True)
        reps.append({k: per[k].copy() for k in keys})
    per = {k: np.nanmean(np.vstack([r_[k] for r_ in reps]), axis=0) for k in keys}
    idx = np.where(valid)[0]
    n_off = int(n - len(idx))
    b0p = float(per["B0"][idx].mean())
    okA = (0.42 <= b0p <= 0.58) and n_off / n <= 0.30
    rng2 = np.random.default_rng(SEED)
    cwA = {k: cw_mean(per[k], lab_all, idx) for k in keys}
    print(f"\n(A) transfer CV: off-support {n_off} of {n}; B0 plain {b0p:.3f} ({'ok' if okA else 'FAILED'}); groups {len(np.unique(lab_all[idx]))}")
    print("cw-AUC  " + "  ".join(f"{k} {cwA[k]:.3f}" for k in keys))
    resA = {}
    for k_ in ("WQ3", "WQ1"):
        d = cw_mean(per[k_] - per["W1"], lab_all, idx)
        ci = boot(per[k_], lab_all, idx, a.n_boot, rng2, w=per["W1"])
        resA[k_] = (float(d), (float(ci[0]), float(ci[1])))
        print(f"  {k_} - W1 = {d:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}]")

    # ---- (B) fresh 58
    aud = pd.read_csv(R / "e166_audit_rows.csv", dtype=str, keep_default_na=False)
    aud = aud[(aud["usable"].str.lower() == "true") & (aud["label"] == "A")]
    cat = pd.concat([pd.read_csv(R / f_, dtype=str, keep_default_na=False) for f_ in ("e166_new_paper_compounds.csv", "e167_new_paper_compounds_2.csv")])
    cat = cat.merge(aud[["source", "compound"]], on=["source", "compound"], how="inner")
    fs = [Chem.MolToSmiles(standardize(s_)) for s_ in cat["smiles"] if standardize(s_) is not None]
    fkeys = {key14(s_) for s_ in fs}
    qB = [i for i in range(len(q)) if key14(q[i]) not in fkeys]
    print(f"\n(B) fresh actives {len(fs)}; Q rows with the same key14 as a fresh active removed: {len(q) - len(qB)}")
    labp = np.asarray(butina(fs, 0.60)[0])
    zp_, bp_ = sc_all.transform(props(fs)), b0s(fs)
    ownB = []
    for j in range(len(fs)):
        cand = np.where(np.abs(mls_b - bp_[j]) <= a.caliper * mls_b.std())[0]
        ownB.append(None if len(cand) < 50 else cand[np.argsort(np.linalg.norm(z_mls[cand] - zp_[j], axis=1))[:50]])
    validB = np.array([o is not None for o in ownB])
    sharesB = lambda sc, ps: np.array([share(sc[j], ps[ownB[j]]) if ownB[j] is not None else np.nan for j in range(len(fs))])
    Xf = feats(fs)
    mB = arms(lit, Xlit, [q[i] for i in qB], Xq[qB])
    perB = {"BASE": sharesB(base.predict_proba(Xf)[:, 1], base_pool), "B0": sharesB(b0s(fs), mls_b)}
    for k_, fn_ in mB.items():
        perB[k_] = sharesB(fn_(Xf), fn_(Xmls))
    idB = np.where(validB)[0]
    b0B = float(perB["B0"][idB].mean())
    okB = (0.42 <= b0B <= 0.58) and (len(fs) - len(idB)) / len(fs) <= 0.30
    print(f"B0 plain {b0B:.3f} ({'ok' if okB else 'FAILED'}); groups {len(np.unique(labp[idB]))}")
    print("cw-AUC  " + "  ".join(f"{k} {cw_mean(perB[k], labp, idB):.3f}" for k in keys))
    resB = {}
    for k_ in ("WQ3", "WQ1"):
        d = cw_mean(perB[k_] - perB["W1"], labp, idB)
        ci = boot(perB[k_], labp, idB, a.n_boot, rng2, w=perB["W1"])
        resB[k_] = (float(d), (float(ci[0]), float(ci[1])))
        print(f"  {k_} - W1 = {d:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}]")

    # ---- (C) library check
    devkeys = {k for k in (key14(s_) for s_ in dev["smiles_std"].dropna().unique()) if k}
    s78 = pd.read_csv(R / "e78_scores.csv")
    s78 = s78[s78["group"].isin(["P", "R"])].reset_index(drop=True)
    s78 = s78[[key14(x) not in devkeys for x in s78["smi"]]].reset_index(drop=True)
    X78 = feats(list(s78["smi"]))
    y78 = (s78["group"] == "P").to_numpy().astype(int)
    mC = arms(lit, Xlit, q, Xq)
    auc78 = {"BASE": float(roc_auc_score(y78, base.predict_proba(X78)[:, 1]))}
    for k_, fn_ in mC.items():
        auc78[k_] = float(roc_auc_score(y78, fn_(X78)))
    print("\n(C) E78 clean P vs R AUC: " + "  ".join(f"{k} {v:.3f}" for k, v in auc78.items()))

    # ---- reading
    if not (okA and okB):
        reading = {"WQ3": "INCONCLUSIVE", "WQ1": "INCONCLUSIVE"}
    else:
        reading = {}
        for k_ in ("WQ3", "WQ1"):
            (dA, (loA, hiA)), (dB, (loB, hiB)) = resA[k_], resB[k_]
            lib = auc78[k_] - auc78["W1"]
            if (dA <= -0.02 and hiA < 0) or (dB <= -0.02 and hiB < 0):
                reading[k_] = "Q HARMS"
            elif ((dA >= 0.02 and loA > 0) or (dB >= 0.02 and loB > 0)) and dA > -0.01 and dB > -0.01 and lib >= -0.01:
                reading[k_] = "Q HELPS (eligible for gate (c))"
            else:
                reading[k_] = "NO GAIN"
    print(f"\nREADING (as declared): WQ3 {reading['WQ3']}; WQ1 {reading['WQ1']}")
    (R / "e170_result.json").write_text(json.dumps(dict(reading=reading, cwA=cwA, resA=resA, resB=resB, auc78=auc78, nQ=len(q)), default=float, indent=1))


if __name__ == "__main__":
    main()
