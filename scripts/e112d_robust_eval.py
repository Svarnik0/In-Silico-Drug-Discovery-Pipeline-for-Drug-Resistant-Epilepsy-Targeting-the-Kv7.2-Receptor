#!/usr/bin/env python
"""
E112d: robustness test of the E112c ChEMBL result (gate (a) passed, gate (b) missed on its lower bound by 0.001). Declared in docs/experiment_log.md BEFORE this script was run.
Same machinery and decoys as E112c (caliper 0.10, 50 decoys), but: (1) R repeats of the group->fold assignment (repeat 0 = the E112c GroupKFold; repeats 1.. = random size-balanced assignment of Butina groups to folds), (2) CTRL drawn with --seeds seeds per fold (default 10, E112c used 3), (3) per-positive scores averaged over repeats before cw-AUC and the group bootstrap, (4) gate (c) repeated over 5 random group-fold assignments of the HTS OOF.
GATES (all four needed): (a) L2-BASE >= +0.03, lb>0, matching ok; (b) L2-CTRL >= +0.02, lb>0, matching ok; (c) HTS OOF L2-BASE mean over 5 assignments >= -0.01 (worst reported); (d) consistency: L2-BASE > 0 AND L2-CTRL > 0 in >= 80% of repeats.
Descriptive (cannot change the verdict): results excluding the largest chemotype group; per-repeat table.
Usage: python scripts\\e112d_robust_eval.py --source chembl [--repeats 5] [--seeds 10] [--caliper 0.10] [--workers 4] [--n-boot 5000] [--folds 6] [--quick]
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
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--folds", type=int, default=6)
    ap.add_argument("--ladder", action="store_true")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--drop-borderline", action="store_true")
    ap.add_argument("--source", choices=["chembl", "e112b"], default="chembl")
    ap.add_argument("--caliper", type=float, default=0.10)
    a = ap.parse_args()
    ensure_directories()
    sfx = "_d_" + a.source + ("_noborderline" if a.drop_borderline else "")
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
    keys = ("BASE", "B0", "L1", "L2", "CTRL")
    reps = []
    fold0 = fold_of.copy()
    sizes = np.bincount(lab_all)
    for rep in range(a.repeats):
        if rep == 0:
            fold_of = fold0.copy()
        else:
            rg = np.random.default_rng(SEED + 101 * rep)
            order = sorted(range(len(sizes)), key=lambda g: (-sizes[g], rg.random()))
            load = np.zeros(a.folds)
            gf = {}
            for g in order:
                f_ = int(np.argmin(load + 1e-6 * rg.random(a.folds)))
                gf[g] = f_
                load[f_] += sizes[g]
            fold_of = np.array([gf[g] for g in lab_all])
        print(f"\n#### repeat {rep}: fold sizes {[int((fold_of == f_).sum()) for f_ in range(a.folds)]}")
        per = {k: np.full(n, np.nan) for k in keys}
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
                fn = train(*block(k45, "CTRL", sd + 1000 * rep))
                cs.append(shares(fn(Xh), fn(Xmls)))
            per["CTRL"][held] = np.mean(cs, axis=0)
        reps.append({k: per[k].copy() for k in keys})
    per = {k: np.nanmean(np.vstack([r_[k] for r_ in reps]), axis=0) for k in keys}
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
    for nm, v, w in pairs:
        res[nm] = cw_mean(per[v] - per[w], lab_all, idx)
        res[nm + "_ci"] = boot(per[v], lab_all, idx, a.n_boot, rng, w=per[w])
        print(f"  {nm:11s} {res[nm]:+.3f} [{res[nm + '_ci'][0]:+.3f}, {res[nm + '_ci'][1]:+.3f}]")
    print("per repeat (L2-BASE, L2-CTRL, B0 plain on evaluated positives):")
    ccount = [0, 0]
    for r_i, r_ in enumerate(reps):
        d1, d2 = cw_mean(r_["L2"] - r_["BASE"], lab_all, idx), cw_mean(r_["L2"] - r_["CTRL"], lab_all, idx)
        ccount[0] += d1 > 0
        ccount[1] += d2 > 0
        print(f"  repeat {r_i}: L2-BASE {d1:+.3f}  L2-CTRL {d2:+.3f}  B0 plain {np.nanmean(r_['B0'][idx]):.3f}")
    gd = ccount[0] >= 0.8 * len(reps) and ccount[1] >= 0.8 * len(reps)
    print(f"consistency gate (d): L2-BASE>0 in {ccount[0]}/{len(reps)}, L2-CTRL>0 in {ccount[1]}/{len(reps)}: {'PASS' if gd else 'FAIL'}")
    big = np.argmax(np.bincount(lab_all))
    id2 = idx[lab_all[idx] != big]
    print(f"descriptive, excluding the largest chemotype group (n={int((lab_all[idx] == big).sum())}): {len(id2)} positives")
    for nm, v, w in (("L2-BASE", "L2", "BASE"), ("L2-CTRL", "L2", "CTRL")):
        print(f"  {nm} {cw_mean(per[v] - per[w], lab_all, id2):+.3f} [{boot(per[v], lab_all, id2, a.n_boot, rng, w=per[w])[0]:+.3f}, {boot(per[v], lab_all, id2, a.n_boot, rng, w=per[w])[1]:+.3f}]")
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
    diffs = []
    ug = np.unique(groups)
    for sd_ in range(5):
        rg = np.random.default_rng(SEED + 13 * sd_)
        gfold = dict(zip(rng_perm := rg.permutation(ug), np.arange(len(ug)) % 5))
        fo = np.array([gfold[g] for g in groups])
        oofb, oof2 = np.zeros(len(y)), np.zeros(len(y))
        for f5 in range(5):
            te, tr = np.where(fo == f5)[0], np.where(fo != f5)[0]
            oofb[te] = fit(X[tr], y[tr], par).predict_proba(X[te])[:, 1]
            Xa = vstack(addcol(X[tr], np.zeros(len(tr))), addcol(Xb, np.ones(Xb.shape[0])))
            oof2[te] = fit(Xa, np.concatenate([y[tr], yb]), par).predict_proba(addcol(X[te], np.zeros(len(te))))[:, 1]
        aucb, auc2 = roc_auc_score(y, oofb), roc_auc_score(y, oof2)
        diffs.append(auc2 - aucb)
        print(f"  assignment {sd_}: BASE {aucb:.3f} L2 {auc2:.3f} diff {auc2 - aucb:+.3f}")
    aucb, auc2 = aucb, auc2
    gc = float(np.mean(diffs)) >= -0.01
    print(f"gate (c) mean diff {np.mean(diffs):+.4f}, worst {np.min(diffs):+.4f}")
    ga = ok and res["L2-BASE"] >= 0.03 and res["L2-BASE_ci"][0] > 0
    gb = ok and res["L2-CTRL"] >= 0.02 and res["L2-CTRL_ci"][0] > 0
    print(f"gate (c): {'PASS' if gc else 'FAIL'}")
    leak = res["L1-BASE"] >= 0.03 and res["L2-BASE"] < 0.03
    print(f"\nGATES: (a) L2-BASE {'PASS' if ga else 'FAIL'}; (b) L2-CTRL {'PASS' if gb else 'FAIL'}; (c) HTS no-harm {'PASS' if gc else 'FAIL'}; (d) consistency {'PASS' if gd else 'FAIL'}; style-leak diagnostic {leak}")
    print("VERDICT: " + ("ACCEPT as a training addition (still frozen-role review before any use)" if ga and gb and gc and gd else "REJECTED (not adopted)"))
    out = {"res": {k: v for k, v in res.items()}, "oof": [aucb, auc2], "gates": [bool(ga), bool(gb), bool(gc), bool(gd)]}
    (R / f"e112d_robust{sfx}.json").write_text(json.dumps(out, default=float, indent=1))
    pd.DataFrame({"smiles": lit, "group": lab_all, "fold": fold_of, "family": fam, **{k: v for k, v in per.items()}}).to_csv(R / f"e112d_robust_rows{sfx}.csv", index=False)


if __name__ == "__main__":
    main()
