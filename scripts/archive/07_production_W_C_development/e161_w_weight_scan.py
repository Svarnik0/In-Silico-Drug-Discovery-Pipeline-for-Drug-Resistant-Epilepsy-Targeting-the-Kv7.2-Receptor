#!/usr/bin/env python
"""
E161 (declared in docs/experiment_log.md BEFORE it is run): is the literature-row weight 0.3 of W (fixed before E116, never tuned) the right one? (user item 6.) L2 (weight 1.0) gained +0.028 more transfer than W but cost 0.011 more on the dev HTS, so the best weight probably lies between; the question is whether it is worth moving.
Design: E116/E159 machinery (same positives, decoys, fold assignments; 3 repeats, no CTRL seeds). Arms: W with literature weight w in {0.1, 0.2, 0.3, 0.5, 1.0} (0.3 = the adopted W, recomputed here; 1.0 = L2-equivalent), plus BASE. Library check per weight (as E159 gate L): E78 clean P vs R AUC with the model trained on dev + all literature rows; a weight is ELIGIBLE if its library AUC - BASE >= -0.01.
Selection protocol (nested, to avoid tuning on the confirmation positives): Butina groups are split into two halves A and B (fixed seed 2026, groups assigned in decreasing size order to the half with fewer positives so that both have similar sizes). The weight is CHOSEN on half A only: the eligible weight with the highest transfer cw-AUC on A. Confirmation on half B: chosen - 0.3 transfer difference with cluster bootstrap (5,000) on B's groups.
Gates (fixed now): RETUNE ADOPTED if the chosen weight differs from 0.3 AND its B-half difference to 0.3 is >= +0.02 with lower bound > 0; KEEP 0.3 otherwise. INCONCLUSIVE if the matching check fails or > 30 % of positives are off-support. Descriptive: the whole curve (transfer cw-AUC for all, A and B; library AUC per weight).
Predictions: KEEP 0.3 ~75 % (half-size groups of about 11 give wide intervals; differences between weights are small: W 0.801 vs L2 0.829 overall); RETUNE ADOPTED ~20 %; INCONCLUSIVE ~5 %.
Limits: the dev-HTS gate (c) of E116 is replaced by the E78 library check (cost per weight is not measured on dev out-of-fold); tuning one parameter on 22 groups; the halves are fixed by one seed; nothing is adopted by this script.
Usage: python scripts\\e161_w_weight_scan.py [--workers 8] [--repeats 3] [--n-boot 5000]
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


    WGRID = (0.1, 0.2, 0.3, 0.5, 1.0)
    keys = ("BASE", "B0") + tuple(f"W{w:g}" for w in WGRID)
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
            for w_ in WGRID:
                fw_ = train_w(*blk, w=w_)
                per[f"W{w_:g}"][held] = shares(fw_(Xh), fw_(Xmls))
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
    # ---------------- halves A / B of the groups
    gsz = np.bincount(lab_all)
    rgh = np.random.default_rng(2026)
    half, load = {}, {0: 0, 1: 0}
    for g in sorted(range(len(gsz)), key=lambda g: (-gsz[g], rgh.random())):
        h = 0 if load[0] <= load[1] else 1
        half[g] = h
        load[h] += gsz[g]
    hh = np.array([half[g] for g in lab_all])
    iA, iB = idx[hh[idx] == 0], idx[hh[idx] == 1]
    print(f"half A: {len(iA)} positives in {len(np.unique(lab_all[iA]))} groups; half B: {len(iB)} positives in {len(np.unique(lab_all[iB]))} groups")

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
    sc78 = {"BASE": base.predict_proba(X78)[:, 1]}
    for w_ in WGRID:
        sc78[f"W{w_:g}"] = train_w(*blkA, w=w_)(X78)
    auc = {k: float(roc_auc_score(y78, v)) for k, v in sc78.items()}
    print("E78 clean P vs R AUC: " + "  ".join(f"{k} {auc[k]:.3f}" for k in sc78))
    print(f"\n{'weight':>7s} {'transfer all':>12s} {'half A':>7s} {'half B':>7s} {'E78 AUC':>8s} {'vs BASE':>8s} eligible")
    elig = {}
    for w_ in WGRID:
        k = f"W{w_:g}"
        elig[k] = auc[k] - auc["BASE"] >= -0.01
        print(f"{w_:7.1f} {cw[k]:12.3f} {cw_mean(per[k], lab_all, iA):7.3f} {cw_mean(per[k], lab_all, iB):7.3f} {auc[k]:8.3f} {auc[k] - auc['BASE']:+8.3f} {elig[k]}")
    cand = [f"W{w_:g}" for w_ in WGRID if elig[f"W{w_:g}"]]
    chosen = max(cand, key=lambda k: cw_mean(per[k], lab_all, iA)) if cand else "W0.3"
    print(f"\nchosen on half A (eligible weight with the highest transfer cw-AUC): {chosen}")
    dB = cw_mean(per[chosen] - per["W0.3"], lab_all, iB)
    ciB = boot(per[chosen], lab_all, iB, a.n_boot, rng2, w=per["W0.3"]) if chosen != "W0.3" else (0.0, 0.0)
    print(f"half B: {chosen} - W0.3 = {dB:+.3f} [{ciB[0]:+.3f}, {ciB[1]:+.3f}]")
    if not ok:
        reading = "INCONCLUSIVE"
    elif chosen != "W0.3" and dB >= 0.02 and ciB[0] > 0:
        reading = "RETUNE ADOPTED"
    else:
        reading = "KEEP 0.3"
    print(f"\nREADING (as declared): {reading} (chosen {chosen})")
    (R / "e161_result.json").write_text(json.dumps(dict(reading=reading, chosen=chosen, cw=cw, auc78=auc, dB=dB, ciB=ciB), default=float, indent=1))
    pd.DataFrame({"smiles": lit, "group": lab_all, "half": hh, **per}).to_csv(R / "e161_rows.csv", index=False)


if __name__ == "__main__":
    main()
