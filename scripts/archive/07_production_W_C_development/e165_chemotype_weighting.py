#!/usr/bin/env python
"""
E165 (declared in docs/experiment_log.md BEFORE it is run): per-chemotype weighting of the literature rows of W (user item 2). In W every literature positive (and its 20 matched negatives) has weight 0.3, so large chemotypes (largest Butina group 43 of 238) dominate the literature signal; the retigabine-type blind spot is a transfer failure to chemotypes underrepresented in training. Question: does re-distributing the same total literature weight across chemotypes help transfer?
Design: E116/E161 machinery (same positives, decoys, fold assignments, 3 repeats). Arms: W (uniform, alpha = 0, the adopted model, recomputed), WS (row weight proportional to group size ^ -0.5), WE (proportional to group size ^ -1, i.e. equal total weight per chemotype). Group size = size of the Butina (0.60) group among the literature rows used for training in that fold. Each positive's matched negatives take its weight. The weights are rescaled so the average weight over all literature rows is 0.3 (same total literature weight as W). Library check (E78 clean P vs R, as E161): arm eligible if its AUC - BASE >= -0.01. Dev-HTS cost: gate (c) over 5 fresh assignments (seeds SEED + 1000 + 13 k), threshold -0.010 vs BASE.
Gates (fixed now): PER-CHEMOTYPE WEIGHTING HELPS (arm) if its transfer cw-AUC minus W >= +0.02 with cluster-bootstrap (5,000) lower bound > 0 AND library-eligible AND mean HTS cost >= -0.010. Otherwise NO GAIN; HURTS (arm) if the difference <= -0.02 with upper bound < 0. INCONCLUSIVE if the matching check fails or > 30 % of positives are off-support. Descriptive only: cw-AUC on the three largest held-out groups for each arm (the dominant-chemotype question).
Predictions: NO GAIN ~65 %; HELPS (either arm) ~20 %; HURTS ~15 %. Reason: transfer comes mostly from covering chemotypes; re-weighting the same rows moves little, and down-weighting the large groups that dominate the held-out positives' neighbourhoods could cost.
Limits: tuning exponent not scanned (two fixed values); 22 groups; transfer to held-out groups of this literature set only; nothing is adopted by this script.
Usage: python scripts\\e165_chemotype_weighting.py [--workers 8] [--repeats 3] [--n-boot 5000]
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
    def block_g(idx, alpha, wmean=0.3):
        ext = [lit[i] for i in idx]
        zp, bp = sc_all.transform(props(ext)), b0s(ext)
        negs, _ = match_idx(zp, z_med, med_b, bp, 20, 200, np.ones(len(med), bool))
        nidx = np.concatenate([negs[i] for i in range(len(zp))])
        owner = np.repeat(np.arange(len(zp)), [len(negs[i]) for i in range(len(zp))])
        gs = lab_all[idx]
        sz = np.bincount(gs)[gs].astype(float)
        wp = sz ** (-alpha)
        wb = np.r_[wp, wp[owner]]
        wb = wb * wmean * len(wb) / wb.sum()
        Xbb = vstack(Xlit[idx], Xmed[nidx])
        ybb = np.r_[np.ones(len(zp), int), np.zeros(len(nidx), int)]
        return Xbb, ybb, wb

    def train_wv(Xbb, ybb, wb):
        Xa = vstack(addcol(X, np.zeros(len(y))), addcol(Xbb, np.ones(Xbb.shape[0])))
        sw = np.r_[np.ones(len(y)), wb]
        m = clone(base).fit(Xa, np.concatenate([y, ybb]), sample_weight=sw)
        return lambda Xm: m.predict_proba(addcol(Xm, np.zeros(Xm.shape[0])))[:, 1]

    ALPHA = {"W": 0.0, "WS": 0.5, "WE": 1.0}
    keys = ("BASE", "B0") + tuple(ALPHA)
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
            per["BASE"][held] = shares(base.predict_proba(Xh)[:, 1], base_pool)
            per["B0"][held] = shares(b0s(hsm), mls_b)
            sim = np.array([max(DataStructs.BulkTanimotoSimilarity(lfp[i], [lfp[j] for j in held])) for i in other])
            k45 = other[sim < TH]
            for k, al_ in ALPHA.items():
                fw_ = train_wv(*block_g(k45, al_))
                per[k][held] = shares(fw_(Xh), fw_(Xmls))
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
    diffs = {}
    for k in ("WS", "WE"):
        d_ = cw_mean(per[k] - per["W"], lab_all, idx)
        ci_ = boot(per[k], lab_all, idx, a.n_boot, rng2, w=per["W"])
        diffs[k] = (d_, ci_)
        print(f"  {k} - W {d_:+.3f} [{ci_[0]:+.3f}, {ci_[1]:+.3f}]")
    # descriptive: three largest groups among evaluated positives
    gsz_eval = pd.Series(lab_all[idx]).value_counts()
    top3 = list(gsz_eval.index[:3])
    for g in top3:
        ig = idx[lab_all[idx] == g]
        print(f"  group {g} ({len(ig)} evaluated positives): " + "  ".join(f"{k} {np.nanmean(per[k][ig]):.3f}" for k in ("BASE", "W", "WS", "WE")))

    # library check
    from e133_overlap_audit import key14
    devkeys = {k for k in (key14(s) for s in dev["smiles_std"].dropna().unique()) if k}
    s78 = pd.read_csv(R / "e78_scores.csv")
    s78 = s78[s78["group"].isin(["P", "R"])].reset_index(drop=True)
    s78 = s78[[key14(x) not in devkeys for x in s78["smi"]]].reset_index(drop=True)
    X78 = feats(list(s78["smi"]))
    y78 = (s78["group"] == "P").to_numpy().astype(int)
    auc78 = {"BASE": roc_auc_score(y78, base.predict_proba(X78)[:, 1])}
    for k, al_ in ALPHA.items():
        auc78[k] = roc_auc_score(y78, train_wv(*block_g(np.arange(n), al_))(X78))
    print("E78 library AUC: " + "  ".join(f"{k} {v:.3f}" for k, v in auc78.items()))

    # gate (c): HTS cost, 5 fresh assignments
    gcol = [x for x in dev.columns if "cluster" in x.lower()]
    groups = pd.factorize(dev[gcol[0]])[0] if gcol else pd.factorize(dev["smiles_std"])[0]
    ug = np.unique(groups)
    blocks = {k: block_g(np.arange(n), al_) for k, al_ in ALPHA.items()}
    cost = {k: [] for k in ALPHA}
    for sd_ in range(5):
        rg = np.random.default_rng(SEED + 1000 + 13 * sd_)
        gfold = dict(zip(rg.permutation(ug), np.arange(len(ug)) % 5))
        fo = np.array([gfold[g] for g in groups])
        oof = {k: np.zeros(len(y)) for k in ("BASE",) + tuple(ALPHA)}
        for f5 in range(5):
            te, tr = np.where(fo == f5)[0], np.where(fo != f5)[0]
            oof["BASE"][te] = fit(X[tr], y[tr], par).predict_proba(X[te])[:, 1]
            for k in ALPHA:
                Xbb, ybb, wb = blocks[k]
                Xa = vstack(addcol(X[tr], np.zeros(len(tr))), addcol(Xbb, np.ones(Xbb.shape[0])))
                sw = np.r_[np.ones(len(tr)), wb]
                oof[k][te] = clone(base).fit(Xa, np.concatenate([y[tr], ybb]), sample_weight=sw).predict_proba(addcol(X[te], np.zeros(len(te))))[:, 1]
        ab = roc_auc_score(y, oof["BASE"])
        for k in ALPHA:
            cost[k].append(roc_auc_score(y, oof[k]) - ab)
        print(f"  gate (c) assignment {sd_}: BASE {ab:.4f} " + " ".join(f"{k} {cost[k][-1]:+.4f}" for k in ALPHA), flush=True)
    gc = {k: float(np.mean(v)) for k, v in cost.items()}
    print("gate (c) mean cost vs BASE: " + "  ".join(f"{k} {v:+.4f}" for k, v in gc.items()))

    print()
    helps, hurts = [], []
    for k in ("WS", "WE"):
        d_, ci_ = diffs[k]
        elig = auc78[k] - auc78["BASE"] >= -0.01
        costok = gc[k] >= -0.010
        if d_ >= 0.02 and ci_[0] > 0 and elig and costok:
            helps.append(k)
        if d_ <= -0.02 and ci_[1] < 0:
            hurts.append(k)
        print(f"  {k}: transfer {d_:+.3f} vs W; library eligible {elig}; HTS cost ok {costok}")
    if not ok:
        rd = "INCONCLUSIVE"
    elif helps:
        rd = "PER-CHEMOTYPE WEIGHTING HELPS (" + ", ".join(helps) + ")"
    elif hurts:
        rd = "HURTS (" + ", ".join(hurts) + ")"
    else:
        rd = "NO GAIN"
    print(f"\nREADING (as declared): {rd}")
    pd.DataFrame({"smiles": lit, "group": lab_all, **per}).to_csv(R / "e165_rows.csv", index=False)
    (R / "e165_result.json").write_text(json.dumps(dict(reading=rd, diffs={k: [v[0], list(v[1])] for k, v in diffs.items()}, auc78=auc78, gate_c=gc), default=float))


if __name__ == "__main__":
    main()
