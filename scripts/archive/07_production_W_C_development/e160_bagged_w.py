#!/usr/bin/env python
"""
E160 (declared in docs/experiment_log.md BEFORE it is run): does an 8-member bag of W beat or at least equal the single W model? (user item 5 of the post-adoption brainstorm.) The default HTS recipe was bagged in E72 (8 stratified bootstrap members, mean logit) as VARIANCE REDUCTION, not as an accuracy gain; W (E116: C2-type model, dev HTS + 238 literature positives at weight 0.3, matched MEDCHEM negatives) was adopted as a single model. This script tests the bagged W (WB) with the same logic.
Design: E116/E159 machinery (same positives, decoys, fold assignments; 3 repeats by default, no CTRL seeds, no dev-HTS gate (c)). WB member i (i = 0..7): fit of the same clone(base) with sample_weight on a bootstrap of the training matrix, stratified by (source, label) over the four strata dev-neg, dev-pos, literature-pos, literature-neg, with seed SEED + 700 + i as in bagged_c2; member scores are averaged on the logit scale. Arms: BASE, W, WB. Pairwise differences with cluster bootstrap (5,000).
Library check (as E159 gate L): on the structure-key-clean E78 P vs R rows, W and WB trained on dev + all literature rows; AUC P vs R with Butina-0.50 cluster bootstrap (1,000); BAG8 (dev-only bag, bagged_c2) printed for reference.
Gates (fixed now): BAGGED W ADOPTED as the default recipe (variance-reduction logic of E72) if transfer WB - W >= -0.01 AND library WB - W >= -0.01 (point estimates); KEEP SINGLE W otherwise. Additional label: BAG HELPS if transfer WB - W >= +0.02 with cluster-bootstrap lower bound > 0. INCONCLUSIVE if the matching check fails (B0 plain outside [0.42, 0.58]) or > 30 % of positives are off-support.
Predictions: BAGGED W ADOPTED ~85 %; BAG HELPS ~15 %; KEEP SINGLE W ~12 %; INCONCLUSIVE ~3 %. Reason: bagging a gradient-boosted tree model mostly lowers variance; E72/E73 found no accuracy gain for BAG8 over C2.
Limits: same 238 positives and MLSMR decoys as E116; 3 repeats instead of 5 (cost: 8 weighted fits per fold); no dev-HTS gate (c) for WB (the E78 library check stands in, as in E159); nothing is adopted by this script.
Usage: python scripts\\e160_bagged_w.py [--workers 8] [--repeats 3] [--n-boot 5000]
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
    ARMS = [("L2", "L2C"), ("W", "WC"), ("S25", "S25C"), ("S50", "S50C"), ("CH", "CHC")]
    keys = ("BASE", "B0") + tuple(k for p_ in ARMS for k in p_)
    reps = []
    fold0 = fold_of.copy()
    sizes = np.bincount(lab_all)


    N_BAG = 8
    lg_ = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))

    def train_wbag(Xb, yb, w=WLIT):
        Xa = vstack(addcol(X, np.zeros(len(y))), addcol(Xb, np.ones(Xb.shape[0])))
        ya = np.concatenate([y, yb])
        sw = np.r_[np.ones(len(y)), np.full(Xb.shape[0], w)]
        src_ = np.r_[np.zeros(len(y), int), np.ones(Xb.shape[0], int)]
        strata = [np.where((src_ == s_) & (ya == l_))[0] for s_ in (0, 1) for l_ in (0, 1)]
        models = []
        for i in range(N_BAG):
            r = np.random.default_rng(SEED + 700 + i)
            bi = np.concatenate([r.choice(ix, len(ix)) for ix in strata if len(ix)])
            models.append(clone(base).fit(Xa[bi], ya[bi], sample_weight=sw[bi]))
        return lambda Xm: np.mean([lg_(m.predict_proba(addcol(Xm, np.zeros(Xm.shape[0])))[:, 1]) for m in models], axis=0)

    keys = ("BASE", "B0", "W", "WB")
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
            gfm = {}
            for g in order:
                f_ = int(np.argmin(load + 1e-6 * rg.random(a.folds)))
                gfm[g] = f_
                load[f_] += sizes[g]
            fold_of = np.array([gfm[g] for g in lab_all])
        print(f"\n#### repeat {rep}: fold sizes {[int((fold_of == f_).sum()) for f_ in range(a.folds)]}", flush=True)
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
            Xh = Xlit[held]
            bsh = base.predict_proba(Xh)[:, 1]
            per["BASE"][held] = shares(bsh, base_pool)
            per["B0"][held] = shares(b0s(hsm), mls_b)
            sim = np.array([max(DataStructs.BulkTanimotoSimilarity(lfp[i], [lfp[j] for j in held])) for i in other])
            k45 = other[sim < TH]
            blk = block(k45, "L2")
            fW = train_w(*blk)
            fWB = train_wbag(*blk)
            per["W"][held] = shares(fW(Xh), fW(Xmls))
            per["WB"][held] = shares(fWB(Xh), fWB(Xmls))
            print(f"fold {f_}: held out {len(held)}; external kept {len(k45)} of {len(other)}", flush=True)
        reps.append({k: per[k].copy() for k in keys})
    per = {k: np.nanmean(np.vstack([r_[k] for r_ in reps]), axis=0) for k in keys}
    idx = np.where(valid)[0]
    n_off = int(n - len(idx))
    b0p = float(per["B0"][idx].mean())
    ok = (0.42 <= b0p <= 0.58) and n_off / n <= 0.30
    print(f"\noff-support positives {n_off} of {n}; evaluated {len(idx)} in {len(np.unique(lab_all[idx]))} groups; matching check B0 plain {b0p:.3f}: {'ok' if ok else 'FAILED / INCONCLUSIVE'}")
    cw = {k: cw_mean(per[k], lab_all, idx) for k in keys}
    print("cw-AUC  " + "  ".join(f"{k} {cw[k]:.3f}" for k in keys))
    rng2 = np.random.default_rng(SEED)
    ci, dd = {}, {}
    for nm, (x_, y_) in {"WB-W": ("WB", "W"), "WB-BASE": ("WB", "BASE"), "W-BASE": ("W", "BASE")}.items():
        dd[nm] = cw_mean(per[x_] - per[y_], lab_all, idx)
        ci[nm] = boot(per[x_], lab_all, idx, a.n_boot, rng2, w=per[y_])
        print(f"  {nm:8s} {dd[nm]:+.3f} [{ci[nm][0]:+.3f}, {ci[nm][1]:+.3f}]")
    c1 = sum(cw_mean(r_["WB"] - r_["W"], lab_all, idx) > 0 for r_ in reps)
    print(f"WB > W in {c1}/{len(reps)} repeats")

    # ---------------- library check: structure-key-clean E78 P vs R
    from e133_overlap_audit import key14
    devkeys = {k for k in (key14(s) for s in dev["smiles_std"].dropna().unique()) if k}
    s78 = pd.read_csv(R / "e78_scores.csv")
    s78 = s78[s78["group"].isin(["P", "R"])].reset_index(drop=True)
    s78 = s78[[key14(x) not in devkeys for x in s78["smi"]]].reset_index(drop=True)
    smi78 = list(s78["smi"])
    y78 = (s78["group"] == "P").to_numpy().astype(int)
    X78 = feats(smi78)
    blkA = block(np.arange(n), "L2")
    lab78 = np.asarray(butina(smi78, 0.5)[0])
    ucl78 = np.unique(lab78)
    mem78 = {c: np.where(lab78 == c)[0] for c in ucl78}
    def boot_auc(sc, pairs, nb=1000):
        out = {p: [] for p in pairs}
        for _ in range(nb):
            ii = np.concatenate([mem78[c] for c in rng2.choice(ucl78, len(ucl78), replace=True)])
            if 0 < y78[ii].sum() < len(ii):
                aa = {k: roc_auc_score(y78[ii], v[ii]) for k, v in sc.items()}
                for p in pairs:
                    out[p].append(aa[p[0]] - aa[p[1]])
        return {p: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) for p, v in out.items()}
    from bagged_c2 import bag_logit, fit_bag
    fWa, fWBa = train_w(*blkA), train_wbag(*blkA)
    bag8 = fit_bag(X, y, par)
    sc78 = {"BASE": base.predict_proba(X78)[:, 1], "BAG8": bag_logit(bag8, X78), "W": fWa(X78), "WB": fWBa(X78)}
    auc = {k: float(roc_auc_score(y78, v)) for k, v in sc78.items()}
    cb = boot_auc(sc78, [("WB", "W"), ("W", "BASE")])
    print(f"\nE78 clean rows {len(smi78)} (P {int(y78.sum())}, R {int((1 - y78).sum())}); AUC P vs R: " + "  ".join(f"{k} {auc[k]:.3f}" for k in sc78))
    for p, v in cb.items():
        print(f"  {p[0]}-{p[1]:5s} {auc[p[0]] - auc[p[1]]:+.3f} [{v[0]:+.3f}, {v[1]:+.3f}]")
    if not ok:
        reading = "INCONCLUSIVE"
    elif dd["WB-W"] >= -0.01 and auc["WB"] - auc["W"] >= -0.01:
        reading = "BAGGED W ADOPTED"
    else:
        reading = "KEEP SINGLE W"
    helps = ok and dd["WB-W"] >= 0.02 and ci["WB-W"][0] > 0
    print(f"\nREADING (as declared): {reading}" + ("; BAG HELPS (transfer WB - W >= +0.02, lb > 0)" if helps else ""))
    (R / "e160_result.json").write_text(json.dumps(dict(reading=reading, helps=bool(helps), cw=cw, diffs=dd, ci=ci, auc78=auc), default=float, indent=1))
    pd.DataFrame({"smiles": lit, "group": lab_all, **per}).to_csv(R / "e160_rows.csv", index=False)


if __name__ == "__main__":
    main()
