#!/usr/bin/env python
"""
E62 (= D4 of E44): does adding ChEMBL Kv7 data to C2 help where it can be tested fairly?  Declared in docs/experiment_log.md BEFORE this script was run.
Variants (exactly as E33): BASE = plain C2 (dev HTS only); T = dev HTS + ChEMBL rows (opener_potent = 1, opener_inactive = 0) + source column (0 HTS, 1 ChEMBL), everything scored with source = 0;
CTRL = as T but the ChEMBL positives are the blockers. C2 parameters frozen from reports/hts_final_candidate.json. Nothing is tuned.
ROLE FREEZE: development = Icagen (80 positives). Final confirmation = Angelini S2, S3, S5a, S5b, run ONCE and only if gates (a)-(c) pass.
Patent positives are never trained on. ChEMBL training rows with Tanimoto >= 0.60 to any positive of the evaluated set are removed before training (as E33).
Decoys: 50 nearest on 8 z-scored properties per positive (hardest first, disjoint), as E53d/E54d. Metric: share of decoys outscored, cluster-weighted (Butina 0.50 series), paired series bootstrap.
Gates (declared in E44): (a) T - C2 >= +0.03 on Icagen with paired bootstrap lower bound > 0; (b) T - CTRL >= +0.02 on Icagen; (c) dev HTS out-of-fold AUC (T) - (BASE) >= -0.01;
(d) pooled Angelini sets (those whose matching check passes): T - C2 > 0. Matching check: B0 plain AUC on the set's decoys <= 0.58, else no verdict for that set.
Otherwise T is rejected and plain C2 stays. G-C is not run here (not reproducible, E44b; source-biased, D2b).
Usage: python scripts/chembl_variant_eval.py [--workers 4] [--n-boot 5000] [--per-pos 50] [--quick]
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
import scipy.sparse as ssp
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from chem_utils import standardize
from common import DIRS, ensure_directories
from company_eval import butina, share
from gc_v2_decoys import props
from icagen_eval import MG, PASSED, boot, col, cw_mean
from train_hts_models import compute_features
from transfer_chembl_test import SEED, dev_features, fit, matrix

RDLogger.DisableLog("rdApp.*")
FILES = {"s2": "e54_source2_parsed_novel.csv", "s3": "e54_s3_parsed_novel.csv", "s5a": "e54_s5a_parsed_novel.csv", "s5b": "e54_s5b_parsed_novel.csv"}


def addcol(X, v):
    v = np.asarray(v, float).reshape(-1, 1)
    return ssp.hstack([X, ssp.csr_matrix(v)]).tocsr() if ssp.issparse(X) else np.hstack([np.asarray(X), v])


def vstack(A, B):
    return ssp.vstack([A, B]).tocsr() if ssp.issparse(A) or ssp.issparse(B) else np.vstack([np.asarray(A), np.asarray(B)])


def load_smiles(path):
    d = pd.read_csv(path, dtype=str, keep_default_na=False)
    d = d[[Chem.MolFromSmiles(s) is not None for s in d["smiles"]]].drop_duplicates("smiles").reset_index(drop=True)
    return list(d["smiles"])


def build_decoys(pos, pool, pm_all, per_pos):
    pp = props(pos)
    sc = StandardScaler().fit(np.vstack([pp, pm_all]))
    zp, zm = sc.transform(pp), sc.transform(pm_all)
    used = np.zeros(len(pool), bool)
    k = min(per_pos, max(1, len(pool) // (2 * len(pos))))
    nn = np.array([np.linalg.norm(zm - zp[i], axis=1).min() for i in range(len(pos))])
    own = {}
    for i in np.argsort(-nn):
        d = np.linalg.norm(zm - zp[i], axis=1)
        d[used] = np.inf
        idx = np.argsort(d)[:k]
        used[idx] = True
        own[int(i)] = idx
    return own, k


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--per-pos", type=int, default=50)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    ensure_directories()
    P, R = DIRS["processed"], DIRS["reports"]
    done_marker = R / "d4_confirmation_done.json"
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
    print(f"Dev HTS {len(dev)} compounds ({int(y.sum())} positives)")

    # ---------------- ChEMBL rows ----------------
    bm = pd.read_csv(P / "kv7_benchmark_compounds.csv")
    bm = bm[[Chem.MolFromSmiles(s) is not None for s in bm["smiles"]]].reset_index(drop=True)
    bm = bm[bm["class"].isin(["opener_potent", "opener_inactive", "blocker"])].reset_index(drop=True)
    ch_smi = list(bm["smiles"])
    ch_cls = bm["class"].to_numpy()
    ch_fp = [MG.GetFingerprint(Chem.MolFromSmiles(s)) for s in ch_smi]
    cc, cd = compute_features(ch_smi, a.workers)
    Xc = matrix(cc, cd, keep)
    print(f"ChEMBL rows {len(bm)}: " + ", ".join(f"{c} {int((ch_cls == c).sum())}" for c in ["opener_potent", "opener_inactive", "blocker"]))

    # ---------------- decoy pool and B0 ----------------
    pool = []
    for s in pd.read_csv(P / "hts_unused_inactives.csv")["smiles"]:
        m_ = standardize(s)
        if m_ is not None:
            pool.append(Chem.MolToSmiles(m_))
    locked = [x for x in sp.loc[(sp["split"] == "locked") & (sp["label"] == 0), "smiles_std"] if isinstance(x, str) and Chem.MolFromSmiles(x) is not None]
    pool = list(dict.fromkeys(pool + locked))
    pm_all = props(pool)
    pc_, pd_ = compute_features(pool, a.workers)
    Xpool = matrix(pc_, pd_, keep)
    scal = StandardScaler().fit(props(dev["smiles_std"]))
    b0 = LogisticRegression(max_iter=2000, class_weight="balanced").fit(scal.transform(props(dev["smiles_std"])), y)
    b0s = lambda smi: b0.decision_function(scal.transform(props(list(smi))))
    b_pool = b0s(pool)
    print(f"Decoy pool {len(pool)}")

    base = fit(X, y, par)
    c2s = lambda Xm: base.predict_proba(Xm)[:, 1]

    def train_variant(positive_class, test_fps):
        sim = np.array([max(DataStructs.BulkTanimotoSimilarity(f, test_fps)) for f in ch_fp])
        ok = sim < 0.60
        sel = np.where(ok & np.isin(ch_cls, [positive_class, "opener_inactive"]))[0]
        yc = (ch_cls[sel] == positive_class).astype(int)
        Xa = vstack(addcol(X, np.zeros(len(y))), addcol(Xc[sel], np.ones(len(sel))))
        ya = np.concatenate([y, yc])
        print(f"   {positive_class}: ChEMBL training rows kept {len(sel)} ({int(yc.sum())} positives, {int((1 - yc).sum())} negatives); removed for similarity >= 0.60: {int((~ok & np.isin(ch_cls, [positive_class, 'opener_inactive'])).sum())}")
        m = fit(Xa, ya, par)
        return lambda Xm: m.predict_proba(addcol(Xm, np.zeros(Xm.shape[0])))[:, 1]

    def score_set(pos, labels, own, T, CT, name):
        pcn, pdn = compute_features(pos, a.workers)
        Xp = matrix(pcn, pdn, keep)
        sc_ = {"C2": c2s(Xp), "T": T(Xp), "CTRL": CT(Xp), "B0": b0s(pos)}
        pool_sc = {"C2": c2s(Xpool), "T": T(Xpool), "CTRL": CT(Xpool), "B0": b_pool}
        per = {k: np.array([share(sc_[k][i], pool_sc[k][own[i]]) for i in range(len(pos))]) for k in sc_}
        return per

    def summarize(name, per, labels, idx):
        res = {}
        for k in ["C2", "T", "CTRL", "B0"]:
            res[k] = cw_mean(per[k], labels, idx)
        for nm, v in [("T-C2", per["T"] - per["C2"]), ("T-CTRL", per["T"] - per["CTRL"])]:
            res[nm] = cw_mean(v, labels, idx)
            res[nm + "_ci"] = boot(per["T"], labels, idx, a.n_boot, rng, w=per["C2" if nm == "T-C2" else "CTRL"])
        res["b0_plain"] = float(per["B0"][idx].mean())
        res["n"], res["series"] = int(len(idx)), int(len(np.unique(labels[idx])))
        print(f"{name:26s} n {res['n']:3d}, series {res['series']:2d}  C2 {res['C2']:.3f}  T {res['T']:.3f}  CTRL {res['CTRL']:.3f}  B0 {res['B0']:.3f} (plain {res['b0_plain']:.3f})")
        print(f"{'':26s} T-C2 {res['T-C2']:+.3f} [{res['T-C2_ci'][0]:+.3f}, {res['T-C2_ci'][1]:+.3f}]   T-CTRL {res['T-CTRL']:+.3f} [{res['T-CTRL_ci'][0]:+.3f}, {res['T-CTRL_ci'][1]:+.3f}]")
        return res

    out = {}
    # ---------------- DEVELOPMENT: Icagen ----------------
    print("\n== DEVELOPMENT: Icagen ==")
    c = pd.read_csv(R / "bindingdb_candidates.csv", dtype=str, keep_default_na=False)
    src, smi = col(c, "source"), col(c, "smiles", "bindingdb_smiles", "smiles_std")
    c = c[c[src].isin(PASSED)]
    if "new_positive" in c.columns:
        c = c[c["new_positive"].str.lower().isin(["true", "1", "yes"])]
    ic = list(c[c[smi].map(lambda s: Chem.MolFromSmiles(s) is not None)][smi].drop_duplicates())
    print(f"Icagen positives {len(ic)} (declared 80)")
    lab_ic, fps_ic = butina(ic)
    own_ic, k = build_decoys(ic, pool, pm_all, a.per_pos)
    print(f"{k} matched decoys per positive")
    T = train_variant("opener_potent", fps_ic)
    CT = train_variant("blocker", fps_ic)
    per = score_set(ic, lab_ic, own_ic, T, CT, "icagen")
    res = summarize("Icagen", per, lab_ic, np.arange(len(ic)))
    out["icagen"] = res
    match_ok = res["b0_plain"] <= 0.58
    print(f"Matching check: B0 plain {res['b0_plain']:.3f} (<= 0.58): {'ok' if match_ok else 'FAILED, no verdict'}")

    # ---------------- gate (c): dev HTS out-of-fold ----------------
    print("\n== dev HTS out-of-fold (gate c) ==")
    gcol = [x for x in dev.columns if "cluster" in x.lower()]
    if gcol:
        groups = pd.factorize(dev[gcol[0]])[0]
        print(f"folds: GroupKFold(5) on column '{gcol[0]}'")
    else:
        def mur(s):
            try:
                return MurckoScaffold.MurckoScaffoldSmiles(mol=MurckoScaffold.MakeScaffoldGeneric(Chem.MolFromSmiles(s)))
            except Exception:
                return s
        groups = pd.factorize(pd.Series([mur(s) for s in dev["smiles_std"]]))[0]
        print("folds: GroupKFold(5) on generic Murcko scaffolds (no cluster column in hts_split.csv)")
    sel_all = np.where(np.isin(ch_cls, ["opener_potent", "opener_inactive"]))[0]
    yc_all = (ch_cls[sel_all] == "opener_potent").astype(int)
    oofb, ooft = np.zeros(len(y)), np.zeros(len(y))
    for tr, te in GroupKFold(5).split(X, y, groups):
        Xtr = X[tr]
        oofb[te] = fit(Xtr, y[tr], par).predict_proba(X[te])[:, 1]
        Xa = vstack(addcol(Xtr, np.zeros(len(tr))), addcol(Xc[sel_all], np.ones(len(sel_all))))
        mT = fit(Xa, np.concatenate([y[tr], yc_all]), par)
        ooft[te] = mT.predict_proba(addcol(X[te], np.zeros(len(te))))[:, 1]
    aucb, auct = roc_auc_score(y, oofb), roc_auc_score(y, ooft)
    print(f"OOF pooled AUC: BASE {aucb:.3f}, T {auct:.3f}, T - BASE {auct - aucb:+.3f}   (E33 reported BASE 0.805, T 0.817 on its own folds)")
    out["oof"] = {"base": aucb, "t": auct, "diff": auct - aucb}

    ga = match_ok and res["T-C2"] >= 0.03 and res["T-C2_ci"][0] > 0
    gb = match_ok and res["T-CTRL"] >= 0.02
    gc = (auct - aucb) >= -0.01
    print(f"\nGates: (a) T-C2 >= +0.03 with lower bound > 0: {'PASS' if ga else 'FAIL'}; (b) T-CTRL >= +0.02: {'PASS' if gb else 'FAIL'}; (c) OOF drop <= 0.01: {'PASS' if gc else 'FAIL'}")
    out["gates_abc"] = {"a": bool(ga), "b": bool(gb), "c": bool(gc)}

    if not (ga and gb and gc):
        verdict = "REJECTED: plain C2 stays (gates a-c not all passed; Angelini sets NOT used)" if match_ok else "NO VERDICT (matching inadequate); Angelini sets NOT used"
        print(f"\n== PRE-DECLARED READING == {verdict}")
        out["verdict"] = verdict
        (R / "chembl_variant_eval.json").write_text(json.dumps(out, indent=2, default=float))
        return

    # ---------------- CONFIRMATION: Angelini, once ----------------
    if a.quick:
        print("\n--quick: confirmation skipped (it must run once, with the real parameters).")
        return
    if done_marker.exists():
        raise SystemExit(f"{done_marker} exists: the single Angelini confirmation was already run. Not repeated.")
    print("\n== CONFIRMATION (once): Angelini S2, S3, S5a, S5b ==")
    pos, setof, labels = [], [], []
    off = 0
    for n_, f in FILES.items():
        lst = load_smiles(R / f)
        if not lst:
            continue
        lab, _ = butina(lst)
        pos += lst
        setof += [n_] * len(lst)
        labels += list(lab + off)
        off += int(lab.max()) + 1
    setof, labels = np.array(setof), np.array(labels)
    fps = [MG.GetFingerprint(Chem.MolFromSmiles(s)) for s in pos]
    own, k = build_decoys(pos, pool, pm_all, a.per_pos)
    print(f"{len(pos)} positives, {k} matched decoys per positive")
    T2 = train_variant("opener_potent", fps)
    CT2 = train_variant("blocker", fps)
    per2 = score_set(pos, labels, own, T2, CT2, "angelini")
    ok_idx = []
    sets_out = {}
    for n_ in FILES:
        idx = np.where(setof == n_)[0]
        if len(idx) == 0:
            continue
        r = summarize(n_, per2, labels, idx)
        sets_out[n_] = r
        if r["b0_plain"] <= 0.58:
            ok_idx += list(idx)
        else:
            print(f"   {n_}: matching check FAILED (B0 plain {r['b0_plain']:.3f}); excluded from the pooled gate (d)")
    out["angelini_sets"] = sets_out
    if ok_idx:
        pooled = summarize("POOLED (matching ok)", per2, labels, np.array(ok_idx))
        out["angelini_pooled"] = pooled
        gd = pooled["T-C2"] > 0
        verdict = "ACCEPTED as a computational result (all gates a-d passed); not a cross-company statement" if gd else "REJECTED: confirmation contradicts (d); plain C2 stays"
    else:
        gd, verdict = False, "NO VERDICT on (d): no Angelini set passed the matching check; T is NOT accepted, plain C2 stays"
    print(f"\nGate (d) pooled Angelini T - C2 > 0: {'PASS' if gd else 'FAIL / not testable'}")
    print(f"\n== PRE-DECLARED READING == {verdict}")
    print("Statement: Angelini sets are close analogues of one another (E44 limit); a pass says little about other companies' chemistry. Biohaven not used.")
    out["verdict"] = verdict
    (R / "chembl_variant_eval.json").write_text(json.dumps(out, indent=2, default=float))
    done_marker.write_text(json.dumps({"done": True}))
    print("Saved reports/chembl_variant_eval.json and the once-only marker reports/d4_confirmation_done.json")


if __name__ == "__main__":
    main()
