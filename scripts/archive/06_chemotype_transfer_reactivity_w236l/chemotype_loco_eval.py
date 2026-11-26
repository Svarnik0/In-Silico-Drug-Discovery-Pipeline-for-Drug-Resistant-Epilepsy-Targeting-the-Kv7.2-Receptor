#!/usr/bin/env python
"""
E112: leave-one-chemotype-group-out training with ChEMBL-benchmark literature openers (item 3, transfer). Declared in docs/experiment_log.md BEFORE this script was run.
User decision (2026-11-18): narrow role-freeze change, ChEMBL benchmark 'opener_potent' positives only. Patent sets (Icagen, Angelini, Biohaven) stay frozen and are used here only as a similarity guard.
Positives: unique (InChIKey connectivity block) opener_potent rows of kv7_benchmark_compounds.csv, minus any with Tanimoto >= 0.70 to Icagen/Angelini/Biohaven positives.
Chemotype groups: Butina clustering (Morgan r2, distance 0.60 i.e. similarity >= 0.40 links), clusters assigned to --folds grouped folds (GroupKFold). Each fold is held out in turn.
Training external positives for a fold = all other positives with max Tanimoto < 0.45 to ANY held-out positive (primary; descriptive ladder 0.60 and 0.35 with --ladder).
Variants as in E66 (frozen C2 parameters, source column 0 HTS / 1 external): BASE; L1 positives only; L2 positives + 20 matched MEDCHEM negatives each; CTRL pseudo-positives from MEDCHEM with own matched negatives (--seeds draws).
Evaluation: held-out positives vs own MLSMR decoys (M2: 300 nearest on 8 z-scored properties, 50 closest in B0), pooled over folds, cluster-weighted AUC, cluster bootstrap. Matching check: B0 plain AUC in [0.42, 0.58].
GATES (L2, pooled over all folds): (a) L2 - BASE >= +0.03, lower bound > 0; (b) L2 - CTRL >= +0.02, lower bound > 0; (c) HTS OOF AUC L2 - BASE >= -0.01 (all external positives in training).
ACCEPT only if a, b, c all pass AND matching check ok. Diagnostic: L1 - BASE >= +0.03 with L2 - BASE < +0.03 = style leak. Per-fold values reported descriptively (one chemotype family per fold, small n).
Usage: python scripts\\chemotype_loco_eval.py [--workers 4] [--n-boot 5000] [--seeds 3] [--folds 6] [--ladder] [--quick]
"""
from __future__ import annotations
import argparse, json
import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem.inchi import MolToInchiKey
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
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--folds", type=int, default=6)
    ap.add_argument("--ladder", action="store_true")
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    ensure_directories()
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

    # ---- literature positives ----
    bmk = pd.read_csv(P / "kv7_benchmark_compounds.csv")
    pot = bmk[bmk["class"] == "opener_potent"].copy()
    ik, lit = set(), []
    for s in pot["smiles"]:
        m_ = standardize(s)
        if m_ is None:
            continue
        k = MolToInchiKey(m_)[:14]
        if k in ik:
            continue
        ik.add(k)
        lit.append(Chem.MolToSmiles(m_))
    n_unique = len(lit)
    lit = [s for s in lit if max(DataStructs.BulkTanimotoSimilarity(MG.GetFingerprint(Chem.MolFromSmiles(s)), pat_fp)) < 0.70]
    print(f"ChEMBL opener_potent rows {len(pot)}, unique {n_unique}, kept after removing >= 0.70 to patent sets {len(lit)}")
    lab_all, lfp = butina(lit, 0.60)
    nclus = len(np.unique(lab_all))
    print(f"chemotype groups (Butina 0.60): {nclus}; largest {np.bincount(lab_all).max()}")
    fold_of = np.zeros(len(lit), int)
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
    n = len(lit)
    per = {k: np.full(n, np.nan) for k in ("BASE", "B0", "L1", "L2", "CTRL", "L2_t60", "L2_t35")}
    for f_ in range(a.folds):
        held = np.where(fold_of == f_)[0]
        other = np.where(fold_of != f_)[0]
        hsm = [lit[i] for i in held]
        own, _ = match_idx(sc_all.transform(props(hsm)), z_mls, mls_b, b0s(hsm), 50, 300, np.ones(len(mls), bool))
        shares = lambda sc, ps: np.array([share(sc[j], ps[own[j]]) for j in range(len(held))])
        Xh = Xlit[held]
        per["BASE"][held] = shares(base.predict_proba(Xh)[:, 1], base_pool)
        per["B0"][held] = shares(b0s(hsm), mls_b)

        def kept(th):
            sim = np.array([max(DataStructs.BulkTanimotoSimilarity(lfp[i], [lfp[j] for j in held])) for i in other])
            return other[sim < th]

        k45 = kept(TH)
        print(f"fold {f_}: held out {len(held)} (groups {len(np.unique(lab_all[held]))}); external kept at <{TH}: {len(k45)} of {len(other)}")
        for kind in ("L1", "L2"):
            fn = train(*block(k45, kind))
            per[kind][held] = shares(fn(Xh), fn(Xmls))
        cs = []
        for sd in range(a.seeds):
            fn = train(*block(k45, "CTRL", sd))
            cs.append(shares(fn(Xh), fn(Xmls)))
        per["CTRL"][held] = np.mean(cs, axis=0)
        if a.ladder:
            for th, nm in ((0.60, "L2_t60"), (0.35, "L2_t35")):
                kk = kept(th)
                fn = train(*block(kk, "L2"))
                per[nm][held] = shares(fn(Xh), fn(Xmls))
                print(f"   ladder <{th}: kept {len(kk)}")
    idx = np.arange(n)
    res = {"n": n, "groups": int(nclus)}
    res["b0_plain"] = float(per["B0"].mean())
    ok = 0.42 <= res["b0_plain"] <= 0.58
    print(f"\n== pooled over folds: {n} positives, {nclus} groups ==\nmatching check: B0 plain {res['b0_plain']:.3f} (in [0.42, 0.58]): {'ok' if ok else 'FAILED'}")
    for k in ("BASE", "L1", "L2", "CTRL", "B0"):
        res[k] = cw_mean(per[k], lab_all, idx)
    print("cw-AUC  " + "  ".join(f"{k} {res[k]:.3f}" for k in ("BASE", "L1", "L2", "CTRL", "B0")))
    pairs = [("L2-BASE", "L2", "BASE"), ("L2-CTRL", "L2", "CTRL"), ("L1-BASE", "L1", "BASE"), ("L1-L2", "L1", "L2")]
    if a.ladder:
        pairs += [("L2t60-BASE", "L2_t60", "BASE"), ("L2t35-BASE", "L2_t35", "BASE")]
    for nm, v, w in pairs:
        res[nm] = cw_mean(per[v] - per[w], lab_all, idx)
        res[nm + "_ci"] = boot(per[v], lab_all, idx, a.n_boot, rng, w=per[w])
        print(f"  {nm:11s} {res[nm]:+.3f} [{res[nm + '_ci'][0]:+.3f}, {res[nm + '_ci'][1]:+.3f}]")
    print("per fold (descriptive, mean share outscored): fold n BASE L2 CTRL")
    for f_ in range(a.folds):
        m_ = fold_of == f_
        print(f"  {f_} {int(m_.sum()):3d} {per['BASE'][m_].mean():.3f} {per['L2'][m_].mean():.3f} {per['CTRL'][m_].mean():.3f}")

    # ---- gate (c): HTS OOF with ALL literature positives in training ----
    print("\n== gate (c): dev HTS out-of-fold ==")
    Xb, yb = block(np.arange(n), "L2")
    gcol = [x for x in dev.columns if "cluster" in x.lower()]
    groups = pd.factorize(dev[gcol[0]])[0] if gcol else pd.factorize(dev["smiles_std"])[0]
    oofb, oof2 = np.zeros(len(y)), np.zeros(len(y))
    for tr, te in GroupKFold(5).split(X, y, groups):
        oofb[te] = fit(X[tr], y[tr], par).predict_proba(X[te])[:, 1]
        Xa = vstack(addcol(X[tr], np.zeros(len(tr))), addcol(Xb, np.ones(Xb.shape[0])))
        oof2[te] = fit(Xa, np.concatenate([y[tr], yb]), par).predict_proba(addcol(X[te], np.zeros(len(te))))[:, 1]
    aucb, auc2 = roc_auc_score(y, oofb), roc_auc_score(y, oof2)
    gc = (auc2 - aucb) >= -0.01
    ga = ok and res["L2-BASE"] >= 0.03 and res["L2-BASE_ci"][0] > 0
    gb = ok and res["L2-CTRL"] >= 0.02 and res["L2-CTRL_ci"][0] > 0
    print(f"OOF pooled AUC: BASE {aucb:.3f}, L2 {auc2:.3f}, diff {auc2 - aucb:+.3f}: {'PASS' if gc else 'FAIL'}")
    leak = res["L1-BASE"] >= 0.03 and res["L2-BASE"] < 0.03
    print(f"\nGATES: (a) L2-BASE {'PASS' if ga else 'FAIL'}; (b) L2-CTRL {'PASS' if gb else 'FAIL'}; (c) HTS no-harm {'PASS' if gc else 'FAIL'}; style-leak diagnostic {leak}")
    print("VERDICT: " + ("ACCEPT as a training addition (still frozen-role review before any use)" if ga and gb and gc else "REJECTED (not adopted)"))
    out = {"res": {k: v for k, v in res.items()}, "oof": [aucb, auc2], "gates": [bool(ga), bool(gb), bool(gc)]}
    (R / "e112_chemotype_loco.json").write_text(json.dumps(out, default=float, indent=1))
    pd.DataFrame({"smiles": lit, "group": lab_all, "fold": fold_of, **{k: v for k, v in per.items()}}).to_csv(R / "e112_chemotype_loco_rows.csv", index=False)


if __name__ == "__main__":
    main()
