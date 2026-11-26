#!/usr/bin/env python
"""
E112c: E112/E112b machinery with TIGHT DECOY MATCHING so the matching check can pass. Declared in docs/experiment_log.md BEFORE this script was run.
Only change vs E112/E112b: each held-out positive's own decoys = the 50 MLSMR compounds nearest in 8-property z-space AMONG those whose B0 score is within +-CALIPER x SD(B0 over MLSMR) of the positive's B0 (default 0.10). Decoys may be shared between positives (not disjoint).
A positive with fewer than 50 caliper candidates is OFF-SUPPORT: kept in training, excluded from evaluation and from the matching check; counts reported. If > 30% of positives are off-support the run is INCONCLUSIVE and gates (a),(b) fail.
Everything else unchanged (Butina 0.60 groups, GroupKFold, external training < 0.45, L1/L2/CTRL, cw-AUC cluster bootstrap, gates (a)(b)(c), matching check B0 plain in [0.42, 0.58]). No second tightening is allowed after seeing results.
--source chembl : the 238 ChEMBL opener_potent positives of E112.  --source e112b : the 73 literature openers of reports\\e112b_trainable.csv.  Each source is judged on its own.
Usage: python scripts\\e112c_tight_eval.py --source chembl|e112b [--caliper 0.10] [--workers 4] [--n-boot 5000] [--seeds 3] [--folds 6] [--ladder] [--drop-borderline] [--quick]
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
    ap.add_argument("--drop-borderline", action="store_true")
    ap.add_argument("--source", choices=["chembl", "e112b"], required=True)
    ap.add_argument("--caliper", type=float, default=0.10)
    a = ap.parse_args()
    ensure_directories()
    sfx = "_" + a.source + ("_noborderline" if a.drop_borderline else "")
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
    n = len(lit)
    valid = np.zeros(n, bool)
    per = {k: np.full(n, np.nan) for k in ("BASE", "B0", "L1", "L2", "CTRL", "L2_t60", "L2_t35")}
    for f_ in range(a.folds):
        held = np.where(fold_of == f_)[0]
        other = np.where(fold_of != f_)[0]
        hsm = [lit[i] for i in held]
        zh, bh = sc_all.transform(props(hsm)), b0s(hsm)
        own = []
        for j in range(len(held)):
            cand = np.where(np.abs(mls_b - bh[j]) <= a.caliper * mls_b.std())[0]
            if len(cand) < 50:
                own.append(None)
            else:
                own.append(cand[np.argsort(np.linalg.norm(z_mls[cand] - zh[j], axis=1))[:50]])
        valid[held] = np.array([o is not None for o in own])
        shares = lambda sc, ps: np.array([share(sc[j], ps[own[j]]) if own[j] is not None else np.nan for j in range(len(held))])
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
    idx = np.where(valid)[0]
    n_off = int(n - len(idx))
    print(f"\noff-support positives (excluded from evaluation): {n_off} of {n} ({100 * n_off / n:.0f}%); evaluated {len(idx)} in {len(np.unique(lab_all[idx]))} groups")
    inconclusive = n_off / n > 0.30
    res = {"n": n, "n_eval": int(len(idx)), "off_support": n_off, "groups": int(nclus)}
    res["b0_plain"] = float(per["B0"][idx].mean())
    ok = (0.42 <= res["b0_plain"] <= 0.58) and not inconclusive
    print(f"\n== pooled over folds: {n} positives, {nclus} groups ==\nmatching check: B0 plain {res['b0_plain']:.3f} (in [0.42, 0.58]): {'ok' if ok else ('INCONCLUSIVE (off-support >30%)' if inconclusive else 'FAILED')}")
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
    print("L2-BASE by assay family (descriptive source effect):")
    for fm in ("oocyte", "fold", "patch"):
        ii = np.intersect1d(np.where(fam == fm)[0], idx)
        if len(ii) < 5 or len(np.unique(lab_all[ii])) < 2:
            print(f"  {fm:7s} n={len(ii)} (too few for a CI)")
            continue
        try:
            d_ = cw_mean(per["L2"] - per["BASE"], lab_all, ii)
            ci_ = boot(per["L2"], lab_all, ii, a.n_boot, rng, w=per["BASE"])
            print(f"  {fm:7s} n={len(ii):3d} L2-BASE {d_:+.3f} [{ci_[0]:+.3f}, {ci_[1]:+.3f}]")
        except Exception as e_:
            print(f"  {fm:7s} n={len(ii)} failed: {e_}")
    print("per fold (descriptive, mean share outscored): fold n BASE L2 CTRL")
    for f_ in range(a.folds):
        m_ = fold_of == f_
        print(f"  {f_} {int(m_.sum()):3d} {np.nanmean(per['BASE'][m_]):.3f} {np.nanmean(per['L2'][m_]):.3f} {np.nanmean(per['CTRL'][m_]):.3f}")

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
    (R / f"e112c_tight{sfx}.json").write_text(json.dumps(out, default=float, indent=1))
    pd.DataFrame({"smiles": lit, "group": lab_all, "fold": fold_of, "family": fam, **{k: v for k, v in per.items()}}).to_csv(R / f"e112c_tight_rows{sfx}.csv", index=False)


if __name__ == "__main__":
    main()
