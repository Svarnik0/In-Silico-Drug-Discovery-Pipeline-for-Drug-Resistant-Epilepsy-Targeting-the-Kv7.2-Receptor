#!/usr/bin/env python
"""
E66 (route 3): leave-one-company-out training with other companies' patent positives. Declared in docs/experiment_log.md BEFORE this script was run.
Folds: H1 hold out Icagen (train external = Angelini); H2 hold out all Angelini sets (external = Icagen); H3 hold out Biohaven (external = Icagen + Angelini; descriptive).
Variants (frozen C2 parameters/features, source column 0 HTS / 1 external, scoring with source = 0): BASE; L1 = HTS + external positives; L2 = L1 + 20 matched MEDCHEM negatives per external positive (candidate);
CTRL = pseudo-positives from the MEDCHEM pool (property-matched, random among the 20 nearest, --seeds draws) with their own 20 matched negatives (same block structure, no opener knowledge).
External training positives with Tanimoto >= 0.60 to any held-out positive are removed. Evaluation: held-out positives vs own MLSMR decoys, matching M2 (300 nearest on 8 z-scored properties, the 50 closest in B0 value).
Matching check: B0 plain AUC in [0.42, 0.58]. Gates for L2: (a) L2 - BASE >= +0.03 (lower bound > 0) on Icagen AND Angelini; (b) L2 - CTRL >= +0.02 (lower bound > 0) on both; (c) HTS OOF AUC L2 - BASE >= -0.01.
ACCEPT only if all pass; one company passing = COMPANY-DEPENDENT (not adopted); otherwise REJECTED. Biohaven descriptive. Diagnostic: L1 - BASE >= +0.03 with L2 - BASE < +0.03 = style leak.
E66a (amendment, declared before the run): thiocarbonyl-removal follow-up of E65. TR = dev positives carrying a thiocarbonyl removed from training; RN = the same number of random NON-thiocarbonyl positives removed (5 seeds).
Gates for TR: (a) TR - BASE >= +0.03 (lower bound > 0) and (b) TR - RN >= +0.02 (lower bound > 0) on Icagen; (c) dev HTS OOF AUC on (negatives + non-thiocarbonyl positives), TR - BASE >= -0.01; (d) Angelini, ONLY if (a)-(c) pass, once.
Usage: python scripts/loco_company_eval.py [--workers 4] [--n-boot 5000] [--seeds 3] [--quick]     (about 37 fits; allow roughly an hour and a half)
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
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
from train_hts_models import compute_features
from transfer_chembl_test import SEED, dev_features, fit, matrix

RDLogger.DisableLog("rdApp.*")


def match_idx(zp, zm, bm, bp, k, ncand, avail, rng=None, random_top=None):
    """for each positive (hardest first): among the ncand nearest AVAILABLE pool compounds in z-space, take the k closest in B0 value (or, if random_top, one random of the random_top nearest); disjoint."""
    avail = avail.copy()
    nn = np.array([np.linalg.norm(zm[avail] - zp[i], axis=1).min() for i in range(len(zp))])
    out = {}
    for i in np.argsort(-nn):
        d = np.linalg.norm(zm - zp[i], axis=1)
        d[~avail] = np.inf
        cand = np.argsort(d)[:max(ncand, k)]
        if random_top:
            idx = rng.choice(cand[:random_top], k, replace=False)
        else:
            idx = cand[np.argsort(np.abs(bm[cand] - bp[i]))[:k]]
        avail[idx] = False
        out[int(i)] = idx
    return out, avail


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--seeds", type=int, default=3)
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

    # ---------------- companies ----------------
    c = pd.read_csv(R / "bindingdb_candidates.csv", dtype=str, keep_default_na=False)
    src, smi = col(c, "source"), col(c, "smiles", "bindingdb_smiles", "smiles_std")
    c = c[c[src].isin(PASSED)]
    if "new_positive" in c.columns:
        c = c[c["new_positive"].str.lower().isin(["true", "1", "yes"])]
    icagen = list(c[c[smi].map(lambda s: Chem.MolFromSmiles(s) is not None)][smi].drop_duplicates())
    ang, ang_set = [], []
    for n_, f in FILES.items():
        lst = load_smiles(R / f)
        ang += lst
        ang_set += [n_] * len(lst)
    ang_set = np.array(ang_set)
    bh_path = R / "e54_s4_parsed_novel.csv"
    if bh_path.exists():
        bio = load_smiles(bh_path)
    else:
        d = pd.read_csv(R / "e54_s4_parsed.csv", dtype=str, keep_default_na=False)
        d = d[pd.to_numeric(d["ec50_uM"], errors="coerce") <= 1.0]
        bio = [s for s in d["smiles"] if Chem.MolFromSmiles(s) is not None]
    print(f"Companies: Icagen {len(icagen)}, Angelini {len(ang)} (" + ", ".join(f"{n} {int((ang_set == n).sum())}" for n in FILES) + f"), Biohaven {len(bio)}")

    # ---------------- pools ----------------
    mls = []
    for s in pd.read_csv(P / "hts_unused_inactives.csv")["smiles"]:
        m_ = standardize(s)
        if m_ is not None:
            mls.append(Chem.MolToSmiles(m_))
    locked = [x for x in sp.loc[(sp["split"] == "locked") & (sp["label"] == 0), "smiles_std"] if isinstance(x, str) and Chem.MolFromSmiles(x) is not None]
    mls = list(dict.fromkeys(mls + locked))
    raw = pd.read_csv(P / "e63_medchem_pool.csv")
    hts_fp = [MG.GetFingerprint(Chem.MolFromSmiles(s)) for s in sp.loc[sp["label"] == 1, "smiles_std"] if isinstance(s, str) and Chem.MolFromSmiles(s) is not None]
    bmk = pd.read_csv(P / "kv7_benchmark_compounds.csv")
    guard = hts_fp + [MG.GetFingerprint(Chem.MolFromSmiles(s)) for s in bmk["smiles"] if isinstance(s, str) and Chem.MolFromSmiles(s) is not None] + [MG.GetFingerprint(Chem.MolFromSmiles(s)) for s in icagen + ang + bio]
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
    sc_all = StandardScaler().fit(np.vstack([props(icagen + ang + bio), mls_props, med_props]))
    z_med, z_mls = sc_all.transform(med_props), sc_all.transform(mls_props)

    def feats(smiles):
        cc, dd = compute_features(list(smiles), a.workers)
        return matrix(cc, dd, keep)

    def block(ext_smiles, kind, seed=0):
        """external training block: returns (X_block, y_block). kind: 'L1' positives only, 'L2' positives + matched MEDCHEM negatives, 'CTRL' pseudo-positives + matched negatives"""
        zp, bp = sc_all.transform(props(ext_smiles)), b0s(ext_smiles)
        avail = np.ones(len(med), bool)
        if kind == "CTRL":
            r = np.random.default_rng(SEED + 7 * seed)
            pseudo, avail = match_idx(zp, z_med, med_b, bp, 1, 20, avail, rng=r, random_top=20)
            pidx = np.array([pseudo[i][0] for i in range(len(ext_smiles))])
            Xp, bz, bbp = Xmed[pidx], z_med[pidx], med_b[pidx]
        else:
            Xp, bz, bbp = feats(ext_smiles), zp, bp
        if kind == "L1":
            return Xp, np.ones(Xp.shape[0], int)
        negs, _ = match_idx(bz, z_med, med_b, bbp, 20, 200, avail)
        nidx = np.concatenate([negs[i] for i in range(len(bz))])
        Xb = vstack(Xp, Xmed[nidx])
        return Xb, np.r_[np.ones(Xp.shape[0], int), np.zeros(len(nidx), int)]

    def train(Xb, yb):
        Xa = vstack(addcol(X, np.zeros(len(y))), addcol(Xb, np.ones(Xb.shape[0])))
        m = fit(Xa, np.concatenate([y, yb]), par)
        return lambda Xm: m.predict_proba(addcol(Xm, np.zeros(Xm.shape[0])))[:, 1]

    base = fit(X, y, par)
    base_pool = base.predict_proba(Xmls)[:, 1]

    # ---------------- E66a: thiocarbonyl removal (TR) and its random non-thiocarbonyl control (RN) ----------------
    THIO = Chem.MolFromSmarts("[#6]=[SX1]")
    thio = np.array([Chem.MolFromSmiles(s_) is not None and Chem.MolFromSmiles(s_).HasSubstructMatch(THIO) for s_ in dev["smiles_std"]])
    thio_pos = np.where(thio & (y == 1))[0]
    non_pos = np.where(~thio & (y == 1))[0]
    print(f"E66a: dev positives {int(y.sum())}, thiocarbonyl positives {len(thio_pos)}")

    def fit_without(rem):
        m_ = np.ones(len(y), bool)
        m_[rem] = False
        return fit(X[m_], y[m_], par)

    tr_model = fit_without(thio_pos)
    rn_models = [fit_without(np.random.default_rng(SEED + 500 + sd).choice(non_pos, len(thio_pos), replace=False)) for sd in range(5)]
    tr_pool = tr_model.predict_proba(Xmls)[:, 1]
    rn_pools = [m_.predict_proba(Xmls)[:, 1] for m_ in rn_models]

    def evaluate(name, held, labels, sets=None):
        """held: held-out positives; returns per-positive shares for BASE/L1/L2/CTRL (callers fill models), decoys and B0 plain"""
        pb = b0s(held)
        own, _ = match_idx(sc_all.transform(props(held)), z_mls, mls_b, pb, 50, 300, np.ones(len(mls), bool))
        return own, pb

    def run_fold(name, held, labels, ext, gated, with_tr=False):
        hf = [MG.GetFingerprint(Chem.MolFromSmiles(s)) for s in held]
        keep_ext = [s for s in ext if max(DataStructs.BulkTanimotoSimilarity(MG.GetFingerprint(Chem.MolFromSmiles(s)), hf)) < 0.60]
        print(f"\n== {name}: held out {len(held)} positives ({len(np.unique(labels))} series); external positives {len(ext)}, kept after the 0.60 similarity rule {len(keep_ext)} ==")
        own, pb = evaluate(name, held, labels)
        Xh = feats(held)
        idx = np.arange(len(held))
        b_pool = mls_b
        shares = lambda sc, ps: np.array([share(sc[i], ps[own[i]]) for i in idx])
        per = {"BASE": shares(base.predict_proba(Xh)[:, 1], base_pool), "B0": shares(pb, b_pool)}
        for kind in ("L1", "L2"):
            f = train(*block(keep_ext, kind))
            per[kind] = shares(f(Xh), f(Xmls))
        cs = []
        for sd in range(a.seeds):
            f = train(*block(keep_ext, "CTRL", sd))
            cs.append(shares(f(Xh), f(Xmls)))
        per["CTRL"] = np.mean(cs, axis=0)
        if with_tr:
            per["TR"] = shares(tr_model.predict_proba(Xh)[:, 1], tr_pool)
            per["RN"] = np.mean([shares(m_.predict_proba(Xh)[:, 1], p_) for m_, p_ in zip(rn_models, rn_pools)], axis=0)
        res = {"n": len(held), "series": len(np.unique(labels)), "b0_plain": float(per["B0"].mean())}
        ok = 0.42 <= res["b0_plain"] <= 0.58
        print(f"matching check: B0 plain {res['b0_plain']:.3f} (in [0.42, 0.58]): {'ok' if ok else 'FAILED'}")
        for k in ("BASE", "L1", "L2", "CTRL", "B0"):
            res[k] = cw_mean(per[k], labels, idx)
        for nm, v, w in (("L2-BASE", "L2", "BASE"), ("L2-CTRL", "L2", "CTRL"), ("L1-BASE", "L1", "BASE"), ("L1-L2", "L1", "L2")):
            res[nm] = cw_mean(per[v] - per[w], labels, idx)
            res[nm + "_ci"] = boot(per[v], labels, idx, a.n_boot, rng, w=per[w])
        if with_tr:
            res["TR"], res["RN"] = cw_mean(per["TR"], labels, idx), cw_mean(per["RN"], labels, idx)
            for nm, v, w in (("TR-BASE", "TR", "BASE"), ("TR-RN", "TR", "RN")):
                res[nm] = cw_mean(per[v] - per[w], labels, idx)
                res[nm + "_ci"] = boot(per[v], labels, idx, a.n_boot, rng, w=per[w])
        print(f"cw-AUC  BASE {res['BASE']:.3f}  L1 {res['L1']:.3f}  L2 {res['L2']:.3f}  CTRL {res['CTRL']:.3f}  B0 {res['B0']:.3f}")
        if with_tr:
            print(f"        TR {res['TR']:.3f}  RN {res['RN']:.3f}   TR-BASE {res['TR-BASE']:+.3f} [{res['TR-BASE_ci'][0]:+.3f}, {res['TR-BASE_ci'][1]:+.3f}]   TR-RN {res['TR-RN']:+.3f} [{res['TR-RN_ci'][0]:+.3f}, {res['TR-RN_ci'][1]:+.3f}]")
        for nm in ("L2-BASE", "L2-CTRL", "L1-BASE", "L1-L2"):
            print(f"  {nm:8s} {res[nm]:+.3f} [{res[nm + '_ci'][0]:+.3f}, {res[nm + '_ci'][1]:+.3f}]")
        res["ok"] = bool(ok)
        return res, per

    out = {}
    labels_ic, _ = butina(icagen)
    out["H1_icagen"], _ = run_fold("H1 Icagen held out", icagen, labels_ic, ang, True, with_tr=True)

    # ---------------- E66a gate (c): HTS out-of-fold for TR (shared folds, BASE reused later) ----------------
    gcol = [x for x in dev.columns if "cluster" in x.lower()]
    groups = pd.factorize(dev[gcol[0]])[0] if gcol else pd.factorize(dev["smiles_std"])[0]
    folds = list(GroupKFold(5).split(X, y, groups))
    oofb, ooftr = np.zeros(len(y)), np.zeros(len(y))
    for tr, te in folds:
        oofb[te] = fit(X[tr], y[tr], par).predict_proba(X[te])[:, 1]
        trk = tr[~(thio[tr] & (y[tr] == 1))]
        ooftr[te] = fit(X[trk], y[trk], par).predict_proba(X[te])[:, 1]
    sel = ~(thio & (y == 1))
    a_b, a_t = roc_auc_score(y[sel], oofb[sel]), roc_auc_score(y[sel], ooftr[sel])
    print(f"\nE66a HTS out-of-fold, test = negatives + non-thiocarbonyl positives ({int(sel.sum())} compounds, {int(y[sel].sum())} positives): BASE {a_b:.3f}, TR {a_t:.3f}, TR - BASE {a_t - a_b:+.3f}")
    print(f"        descriptive, ALL positives: BASE {roc_auc_score(y, oofb):.3f}, TR {roc_auc_score(y, ooftr):.3f} (a drop is expected: the thiocarbonyl class is removed by design)")
    tr_c = (a_t - a_b) >= -0.01
    r1 = out["H1_icagen"]
    tr_a = r1["ok"] and r1["TR-BASE"] >= 0.03 and r1["TR-BASE_ci"][0] > 0
    tr_b = r1["ok"] and r1["TR-RN"] >= 0.02 and r1["TR-RN_ci"][0] > 0
    print(f"E66a gates on Icagen: (a) TR-BASE >= +0.03 with lower bound > 0: {'PASS' if tr_a else 'FAIL'}; (b) TR-RN >= +0.02 with lower bound > 0: {'PASS' if tr_b else 'FAIL'}; (c) HTS drop <= 0.01: {'PASS' if tr_c else 'FAIL'}")
    out["tr_oof"] = {"base": a_b, "tr": a_t, "tr_c": bool(tr_c)}
    tr_marker = R / "e66_tr_confirmation_done.json"
    run_tr_ang = bool(tr_a and tr_b and tr_c and not a.quick)
    if run_tr_ang and tr_marker.exists():
        print(f"{tr_marker} exists: the single Angelini confirmation for TR was already run; not repeated.")
        run_tr_ang = False
    if not run_tr_ang:
        print("TR: Angelini sets are NOT scored for TR/RN (gates a-c not all passed, --quick, or already done).")

    # Angelini pooled; if the pooled matching check fails, only individually passing sets are pooled
    lab_a, off = [], 0
    for n_ in FILES:
        lst = [s for s, t in zip(ang, ang_set) if t == n_]
        if lst:
            lb, _ = butina(lst)
            lab_a += list(lb + off)
            off += int(lb.max()) + 1
    lab_a = np.array(lab_a)
    res_a, per_a = run_fold("H2 Angelini held out (all sets pooled)", ang, lab_a, icagen, True, with_tr=run_tr_ang)
    if not res_a["ok"]:
        print("\nPooled Angelini matching check failed: checking the sets individually; only passing sets form the gated unit.")
        passing = []
        for n_ in FILES:
            ix = np.where(ang_set == n_)[0]
            if len(ix) and 0.42 <= per_a["B0"][ix].mean() <= 0.58:
                passing.append(n_)
            print(f"   {n_}: B0 plain {per_a['B0'][ix].mean():.3f}")
        if passing:
            ix = np.where(np.isin(ang_set, passing))[0]
            idx = ix
            for nm, v, w in (("L2-BASE", "L2", "BASE"), ("L2-CTRL", "L2", "CTRL")) + ((("TR-BASE", "TR", "BASE"), ("TR-RN", "TR", "RN")) if run_tr_ang else ()):
                res_a[nm + "_sub"] = cw_mean(per_a[v] - per_a[w], lab_a, idx)
                res_a[nm + "_sub_ci"] = boot(per_a[v], lab_a, idx, a.n_boot, rng, w=per_a[w])
                print(f"   passing sets {passing}: {nm} {res_a[nm + '_sub']:+.3f} [{res_a[nm + '_sub_ci'][0]:+.3f}, {res_a[nm + '_sub_ci'][1]:+.3f}]")
            res_a["passing"] = passing
    out["H2_angelini"] = res_a
    if len(bio) >= 3:
        lab_b, _ = butina(bio)
        out["H3_biohaven"], _ = run_fold("H3 Biohaven held out (descriptive)", bio, lab_b, icagen + ang, False)

    # ---------------- gate (c): dev HTS out-of-fold ----------------
    print("\n== gate (c): dev HTS out-of-fold ==")
    Xb, yb = block(icagen + ang, "L2")
    oof2 = np.zeros(len(y))
    for tr, te in folds:
        Xa = vstack(addcol(X[tr], np.zeros(len(tr))), addcol(Xb, np.ones(Xb.shape[0])))
        m = fit(Xa, np.concatenate([y[tr], yb]), par)
        oof2[te] = m.predict_proba(addcol(X[te], np.zeros(len(te))))[:, 1]
    aucb, auc2 = roc_auc_score(y, oofb), roc_auc_score(y, oof2)
    gc = (auc2 - aucb) >= -0.01
    print(f"OOF pooled AUC: BASE {aucb:.3f}, L2 {auc2:.3f}, L2 - BASE {auc2 - aucb:+.3f}: {'PASS' if gc else 'FAIL'}")
    out["oof"] = {"base": aucb, "l2": auc2}

    # ---------------- readings ----------------
    def gates(r, sub=False):
        if not r["ok"] and not sub:
            return None
        s = "_sub" if sub else ""
        return (r["L2-BASE" + s] >= 0.03 and r["L2-BASE" + s + "_ci"][0] > 0, r["L2-CTRL" + s] >= 0.02 and r["L2-CTRL" + s + "_ci"][0] > 0)

    g1 = gates(out["H1_icagen"])
    g2 = gates(out["H2_angelini"]) if out["H2_angelini"]["ok"] else (gates(out["H2_angelini"], True) if "L2-BASE_sub" in out["H2_angelini"] else None)
    print("\n== PRE-DECLARED READINGS ==")
    for nm, g in (("Icagen (H1)", g1), ("Angelini (H2)", g2)):
        print(f"{nm}: " + ("NO VERDICT (matching inadequate)" if g is None else f"(a) {'PASS' if g[0] else 'FAIL'}, (b) {'PASS' if g[1] else 'FAIL'}"))
    full = [g is not None and all(g) for g in (g1, g2)]
    if all(full) and gc:
        v = "ACCEPT as a computational result (all gates passed on both companies); not a general cross-company claim"
    elif any(full):
        v = "COMPANY-DEPENDENT: L2 passes on one company only; not adopted, plain C2 stays"
    else:
        v = "REJECTED: plain C2 stays" + (" (at least one company had no verdict from matching)" if g1 is None or g2 is None else "")
    print(f"Verdict: {v}")
    for nm in ("H1_icagen", "H2_angelini"):
        r = out[nm]
        if r["L1-BASE"] >= 0.03 and r["L2-BASE"] < 0.03:
            print(f"Style-leak diagnostic ({nm}): L1 - BASE {r['L1-BASE']:+.3f} but L2 - BASE {r['L2-BASE']:+.3f}: the gain of naive inclusion looks like a style leak.")
    out["verdict"] = v
    print("\n== E66a PRE-DECLARED READING (TR, thiocarbonyl removal) ==")
    if not r1["ok"]:
        vt = "NO VERDICT (Icagen matching inadequate); Angelini not scored for TR"
    elif a.quick:
        vt = "quick run: smoke test only, no verdict"
    elif not run_tr_ang:
        vt = "REJECTED: plain C2 stays (gates a-c not all passed or confirmation not run; Angelini NOT scored for TR)"
    else:
        ra = out["H2_angelini"]
        if ra["ok"]:
            gd = ra["TR-BASE"] > 0 and ra["TR-RN"] > 0
        elif "TR-BASE_sub" in ra:
            gd = ra["TR-BASE_sub"] > 0 and ra["TR-RN_sub"] > 0
        else:
            gd = None
        tr_marker.write_text(json.dumps({"done": True}))
        vt = ("NO VERDICT on (d): no Angelini set passed matching; TR NOT accepted" if gd is None else
              "ACCEPTED as a computational result for NON-thiocarbonyl chemistry (gates a-d); nothing is adopted automatically" if gd else "REJECTED: the Angelini confirmation contradicts (d); plain C2 stays")
    print(f"TR verdict: {vt}")
    out["verdict_tr"] = vt
    (R / "loco_company_eval.json").write_text(json.dumps(out, indent=2, default=float))
    print("Saved reports/loco_company_eval.json")


if __name__ == "__main__":
    main()
