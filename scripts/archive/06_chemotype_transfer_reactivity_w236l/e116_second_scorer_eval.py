#!/usr/bin/env python
"""
E116: (declared in docs/experiment_log.md BEFORE any run) four ways to use the ChEMBL positives without paying the HTS cost seen in E112d: W (literature rows down-weighted to 0.3), S25 / S50 (HTS model unchanged; rank blend with a ChEMBL-only model CH at weight 0.25 / 0.50), CH (ChEMBL-only model, comparison), L2 merged = reference, BASE = leave transfer. Machinery, decoys, repeats, seeds as E112d.
Original E112d docstring follows: robustness test of the E112c ChEMBL result (gate (a) passed, gate (b) missed on its lower bound by 0.001). Declared in docs/experiment_log.md BEFORE this script was run.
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
    ap.add_argument("--repeats", type=int, default=5)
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

    def eval_models(fL2, fW, fCH, Xh, own, shares, bsh, out, held, sfx_):
        """fill out[arm+sfx_][held] for the five arms from three predictors"""
        out["L2" + sfx_][held] = shares(fL2(Xh), fL2(Xmls))
        out["W" + sfx_][held] = shares(fW(Xh), fW(Xmls))
        ch_h, ch_p = fCH(Xh), fCH(Xmls)
        out["CH" + sfx_][held] = shares(ch_h, ch_p)
        for nm, wch in BLENDS.items():
            sh, sp_ = arm_scores(None, bsh, ch_h, ch_p, wch)
            out[nm + sfx_][held] = shares(sh, sp_)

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
            shares = lambda sc, ps, own=own, held=held: np.array([share(sc[j], ps[own[j]]) if own[j] is not None else np.nan for j in range(len(held))])
            Xh = Xlit[held]
            bsh = base.predict_proba(Xh)[:, 1]
            per["BASE"][held] = shares(bsh, base_pool)
            per["B0"][held] = shares(b0s(hsm), mls_b)

            sim = np.array([max(DataStructs.BulkTanimotoSimilarity(lfp[i], [lfp[j] for j in held])) for i in other])
            k45 = other[sim < TH]
            print(f"fold {f_}: held out {len(held)} (groups {len(np.unique(lab_all[held]))}); external kept at <{TH}: {len(k45)} of {len(other)}")
            blk = block(k45, "L2")
            eval_models(train(*blk), train_w(*blk), train_ch(*blk), Xh, own, shares, bsh, per, held, "")
            acc = {k: [] for k in keys if k.endswith("C")}
            for sd in range(a.seeds):
                tmp = {k: np.full(n, np.nan) for k in keys if k.endswith("C")}
                blc = block(k45, "CTRL", sd + 1000 * rep)
                eval_models(train(*blc), train_w(*blc), train_ch(*blc), Xh, own, shares, bsh, tmp, held, "C")
                for k in acc:
                    acc[k].append(tmp[k][held])
            for k in acc:
                per[k][held] = np.mean(acc[k], axis=0)
        reps.append({k: per[k].copy() for k in keys})
    per = {k: np.nanmean(np.vstack([r_[k] for r_ in reps]), axis=0) for k in keys}
    idx = np.where(valid)[0]
    n_off = int(n - len(idx))
    print(f"\noff-support positives (excluded from evaluation): {n_off} of {n} ({100 * n_off / n:.0f}%); evaluated {len(idx)} in {len(np.unique(lab_all[idx]))} groups")
    inconclusive = n_off / n > 0.30
    res = {"n": n, "n_eval": int(len(idx)), "off_support": n_off, "groups": int(nclus)}
    res["b0_plain"] = float(per["B0"][idx].mean())
    ok = (0.42 <= res["b0_plain"] <= 0.58) and not inconclusive
    print(f"matching check: B0 plain {res['b0_plain']:.3f} (in [0.42, 0.58]): {'ok' if ok else ('INCONCLUSIVE (off-support >30%)' if inconclusive else 'FAILED')}")
    for k in keys:
        res[k] = cw_mean(per[k], lab_all, idx)
    print("cw-AUC  " + "  ".join(f"{k} {res[k]:.3f}" for k in keys))
    gdc = {}
    for arm, ctl in ARMS:
        for nm, v, w in ((arm + "-BASE", arm, "BASE"), (arm + "-" + ctl, arm, ctl)):
            res[nm] = cw_mean(per[v] - per[w], lab_all, idx)
            res[nm + "_ci"] = boot(per[v], lab_all, idx, a.n_boot, rng, w=per[w])
            print(f"  {nm:10s} {res[nm]:+.3f} [{res[nm + '_ci'][0]:+.3f}, {res[nm + '_ci'][1]:+.3f}]")
        c1 = sum(cw_mean(r_[arm] - r_["BASE"], lab_all, idx) > 0 for r_ in reps)
        c2 = sum(cw_mean(r_[arm] - r_[ctl], lab_all, idx) > 0 for r_ in reps)
        gdc[arm] = (c1, c2, c1 >= 0.8 * len(reps) and c2 >= 0.8 * len(reps))
        print(f"  consistency {arm}: >BASE {c1}/{len(reps)}, >{ctl} {c2}/{len(reps)}: {'PASS' if gdc[arm][2] else 'FAIL'}")
    print("descriptive pairwise (cluster bootstrap):")
    for v, w in (("W", "L2"), ("S25", "L2"), ("S50", "L2"), ("CH", "L2"), ("S50", "CH"), ("S25", "W")):
        d_ = cw_mean(per[v] - per[w], lab_all, idx)
        ci_ = boot(per[v], lab_all, idx, a.n_boot, rng, w=per[w])
        res[f"{v}-{w}"] = d_
        print(f"  {v}-{w:3s} {d_:+.3f} [{ci_[0]:+.3f}, {ci_[1]:+.3f}]")

    # ---- gate (c): HTS OOF cost of every arm, 5 random group-fold assignments ----
    print("\n== gate (c): dev HTS out-of-fold (CH and the blends use a ChEMBL-only model trained on ALL literature rows, no HTS data) ==")
    Xb, yb = block(np.arange(n), "L2")
    chm = clone(base).fit(Xb, yb)
    ch_dev = chm.predict_proba(X)[:, 1]
    print(f"  CH alone on dev HTS (all dev compounds): AUC {roc_auc_score(y, ch_dev):.3f}")
    gcol = [x for x in dev.columns if "cluster" in x.lower()]
    groups = pd.factorize(dev[gcol[0]])[0] if gcol else pd.factorize(dev["smiles_std"])[0]
    ug = np.unique(groups)
    cost = {k: [] for k in ("L2", "W", "S25", "S50", "CH")}
    rk_ = lambda v: rankdata(v) / len(v)
    for sd_ in range(5):
        rg = np.random.default_rng(SEED + 13 * sd_)
        gfold = dict(zip(rg.permutation(ug), np.arange(len(ug)) % 5))
        fo = np.array([gfold[g] for g in groups])
        oofb, oof2, oofw = np.zeros(len(y)), np.zeros(len(y)), np.zeros(len(y))
        for f5 in range(5):
            te, tr = np.where(fo == f5)[0], np.where(fo != f5)[0]
            oofb[te] = fit(X[tr], y[tr], par).predict_proba(X[te])[:, 1]
            Xa = vstack(addcol(X[tr], np.zeros(len(tr))), addcol(Xb, np.ones(Xb.shape[0])))
            ya = np.concatenate([y[tr], yb])
            oof2[te] = fit(Xa, ya, par).predict_proba(addcol(X[te], np.zeros(len(te))))[:, 1]
            sw = np.r_[np.ones(len(tr)), np.full(Xb.shape[0], WLIT)]
            oofw[te] = clone(base).fit(Xa, ya, sample_weight=sw).predict_proba(addcol(X[te], np.zeros(len(te))))[:, 1]
        ab = roc_auc_score(y, oofb)
        vals = {"L2": roc_auc_score(y, oof2), "W": roc_auc_score(y, oofw), "CH": roc_auc_score(y, ch_dev)}
        for nm, wch in BLENDS.items():
            vals[nm] = roc_auc_score(y, (1 - wch) * rk_(oofb) + wch * rk_(ch_dev))
        for k, v in vals.items():
            cost[k].append(v - ab)
        print(f"  assignment {sd_}: BASE {ab:.3f} " + " ".join(f"{k} {v - ab:+.3f}" for k, v in vals.items()))
    gcm = {k: float(np.mean(v)) for k, v in cost.items()}
    print("gate (c) mean HTS OOF AUC difference vs BASE: " + "  ".join(f"{k} {gcm[k]:+.4f} (worst {np.min(cost[k]):+.4f})" for k in cost))

    print("\nGATES per arm (all four needed; CH is a comparison arm and cannot be adopted as an HTS replacement whatever it scores):")
    passed = []
    borderline = []
    gates = {}
    for arm, ctl in ARMS:
        ga = ok and res[arm + "-BASE"] >= 0.03 and res[arm + "-BASE_ci"][0] > 0
        gb = ok and res[f"{arm}-{ctl}"] >= 0.02 and res[f"{arm}-{ctl}_ci"][0] > 0
        gc = gcm[arm] >= -0.01
        gd = gdc[arm][2]
        gates[arm] = [bool(ga), bool(gb), bool(gc), bool(gd)]
        allp = ga and gb and gc and gd and arm != "CH"
        if allp:
            passed.append(arm)
        # BORDERLINE (declared before any E116 run; display label only, the pass/fail logic above is unchanged): (a), (b), (d) pass and gate (c) misses by <= 0.004 (mean in [-0.014, -0.010))
        if arm != "CH" and ga and gb and gd and not gc and gcm[arm] >= -0.014:
            borderline.append(arm)
        print(f"  {arm:4s} (a) {'PASS' if ga else 'FAIL'}  (b) {'PASS' if gb else 'FAIL'}  (c) {'PASS' if gc else 'FAIL'} ({gcm[arm]:+.4f})  (d) {'PASS' if gd else 'FAIL'}  -> {'PASSES ALL' if allp else ('BORDERLINE on (c): not adopted, kept for confirmation' if arm in borderline else 'not adopted')}")
    if len(passed) > 1:
        best = max(passed, key=lambda k: gcm[k])
        print(f"tie rule: several arms pass; the one with the smallest HTS cost is preferred: {best}")
        passed = [best]
    print("VERDICT: " + (f"ARM {passed[0]} passes all gates (still frozen-role review before any use)" if passed else "NO ARM PASSES: leave transfer (BASE unchanged)"))
    if borderline:
        print(f"BORDERLINE (declared band, not a pass): {', '.join(borderline)} miss gate (c) by <= 0.004 with (a), (b), (d) met; NOT adopted; kept for a separate declared confirmation of gate (c) on fresh fold assignments")
    out = {"res": res, "hts_cost": gcm, "gates": gates, "passed": passed, "borderline": borderline}
    (R / f"e116_second_scorer{sfx}.json").write_text(json.dumps(out, default=float, indent=1))
    pd.DataFrame({"smiles": lit, "group": lab_all, "fold": fold_of, "family": fam, **per}).to_csv(R / f"e116_rows{sfx}.csv", index=False)


if __name__ == "__main__":
    main()
