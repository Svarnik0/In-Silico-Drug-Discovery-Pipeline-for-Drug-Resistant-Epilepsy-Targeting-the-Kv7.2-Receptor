#!/usr/bin/env python
"""
E67 (route 4): ensemble of C2 with models on other RDKit-computable representations. Declared in docs/experiment_log.md BEFORE this script was run.
Views (HistGradientBoosting, frozen C2 parameters, dev HTS only): C2 (Morgan counts + descriptors), AP (atom-pair counts), FC (feature-Morgan counts), MD (MACCS + RDKit descriptors).
E4 = mean logit of the four; B4 = mean logit of 4 stratified-bootstrap C2 models (control for averaging per se). Icagen: 50 own matched decoys per positive (E62 allocation), cluster-weighted share outscored, paired series bootstrap.
Gates: (a) E4 - C2 >= +0.03 (lower bound > 0); (b) E4 - B4 >= +0.02 (lower bound > 0); (c) dev HTS out-of-fold AUC E4 - C2 >= -0.01; (d) Angelini once, only if (a)-(c) pass: pooled over sets with B0 plain <= 0.58, E4 - C2 > 0 and E4 - B4 > 0.
Matching check on Icagen: B0 plain <= 0.58. Usage: python scripts/view_ensemble_eval.py [--workers 4] [--n-boot 5000] [--per-pos 50] [--quick]     (about 30 fits; allow roughly an hour)
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import MACCSkeys, rdFingerprintGenerator
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from chem_utils import standardize
from chembl_variant_eval import FILES, build_decoys, load_smiles
from common import DIRS, ensure_directories
from company_eval import butina, share
from gc_v2_decoys import props
from icagen_eval import PASSED, boot, col, cw_mean
from train_hts_models import compute_features
from transfer_chembl_test import SEED, dev_features, fit, matrix

RDLogger.DisableLog("rdApp.*")
APG = rdFingerprintGenerator.GetAtomPairGenerator(fpSize=2048)
FCG = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048, atomInvariantsGenerator=rdFingerprintGenerator.GetMorganFeatureAtomInvGen())


def fp_arrays(smiles):
    n = len(smiles)
    ap, fc, mk = np.zeros((n, 2048), np.uint8), np.zeros((n, 2048), np.uint8), np.zeros((n, 167), np.uint8)
    for i, s in enumerate(smiles):
        m = Chem.MolFromSmiles(s)
        if m is None:
            continue
        ap[i] = np.minimum(APG.GetCountFingerprintAsNumPy(m), 255)
        fc[i] = np.minimum(FCG.GetCountFingerprintAsNumPy(m), 255)
        DataStructs.ConvertToNumpyArray(MACCSkeys.GenMACCSKeys(m), mk[i])
    return ap, fc, mk


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def main():
    ap_ = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap_.add_argument("--workers", type=int, default=4)
    ap_.add_argument("--n-boot", type=int, default=5000)
    ap_.add_argument("--per-pos", type=int, default=50)
    ap_.add_argument("--quick", action="store_true")
    a = ap_.parse_args()
    ensure_directories()
    P, R = DIRS["processed"], DIRS["reports"]
    marker = R / "e67_confirmation_done.json"
    par = dict(json.loads((R / "hts_final_candidate.json").read_text())["params"])
    if a.quick:
        par["iters"] = min(par["iters"], 30)
    rng = np.random.default_rng(SEED)
    sp = pd.read_csv(P / "hts_split.csv")
    dev = sp[sp["split"] == "dev"].reset_index(drop=True)
    y = dev["label"].to_numpy().astype(int)

    # ---------------- features of the dev set, four views ----------------
    counts, desc = dev_features(dev, a.workers)
    keep = np.where((counts > 0).sum(axis=0) >= 10)[0]
    Xc2 = matrix(counts, desc, keep)
    ap_d, fc_d, mk_d = fp_arrays(list(dev["smiles_std"]))
    keep_ap, keep_fc = np.where((ap_d > 0).sum(axis=0) >= 10)[0], np.where((fc_d > 0).sum(axis=0) >= 10)[0]
    clean = lambda M: np.where(np.isfinite(M), M, np.nan).astype(np.float32)
    dev_views = {"C2": Xc2, "AP": ap_d[:, keep_ap].astype(np.float32), "FC": fc_d[:, keep_fc].astype(np.float32), "MD": clean(np.hstack([mk_d, np.asarray(desc, float)]))}
    print("Dev features: " + ", ".join(f"{k} {v.shape[1]}" for k, v in dev_views.items()))

    def views_for(smiles):
        cc, dd = compute_features(list(smiles), a.workers)
        ap_, fc_, mk_ = fp_arrays(list(smiles))
        return {"C2": matrix(cc, dd, keep), "AP": ap_[:, keep_ap].astype(np.float32), "FC": fc_[:, keep_fc].astype(np.float32), "MD": clean(np.hstack([mk_, np.asarray(dd, float)]))}

    models = {k: fit(v, y, par) for k, v in dev_views.items()}
    boots = []
    pos_i, neg_i = np.where(y == 1)[0], np.where(y == 0)[0]
    for sd in range(4):
        r = np.random.default_rng(SEED + 300 + sd)
        bi = np.r_[r.choice(pos_i, len(pos_i)), r.choice(neg_i, len(neg_i))]
        boots.append(fit(Xc2[bi], y[bi], par))
    print("Fitted C2, AP, FC, MD and 4 bootstrap C2 models")

    def lg(m, X_):
        return logit(m.predict_proba(X_)[:, 1])

    def scores(V):
        s = {k: lg(models[k], V[k]) for k in models}
        s["E4"] = np.mean([s[k] for k in models], axis=0)
        s["B4"] = np.mean([lg(m, V["C2"]) for m in boots], axis=0)
        return s

    # ---------------- Icagen ----------------
    c = pd.read_csv(R / "bindingdb_candidates.csv", dtype=str, keep_default_na=False)
    src, smi = col(c, "source"), col(c, "smiles", "bindingdb_smiles", "smiles_std")
    c = c[c[src].isin(PASSED)]
    if "new_positive" in c.columns:
        c = c[c["new_positive"].str.lower().isin(["true", "1", "yes"])]
    ic = list(c[c[smi].map(lambda s: Chem.MolFromSmiles(s) is not None)][smi].drop_duplicates())
    lab_ic, _ = butina(ic)
    pool = []
    for s in pd.read_csv(P / "hts_unused_inactives.csv")["smiles"]:
        m_ = standardize(s)
        if m_ is not None:
            pool.append(Chem.MolToSmiles(m_))
    locked = [x for x in sp.loc[(sp["split"] == "locked") & (sp["label"] == 0), "smiles_std"] if isinstance(x, str) and Chem.MolFromSmiles(x) is not None]
    pool = list(dict.fromkeys(pool + locked))
    pm = props(pool)
    Vpool = views_for(pool)
    S_pool = scores(Vpool)
    print(f"Decoy pool {len(pool)}")
    keys = list(models) + ["E4", "B4"]
    print("Pool-score Spearman between the four views (diversity):")
    names = list(models)
    for i, k1 in enumerate(names):
        print("  " + k1 + " " + " ".join(f"{spearmanr(S_pool[k1], S_pool[k2])[0]:5.2f}" for k2 in names))
    scal = StandardScaler().fit(props(dev["smiles_std"]))
    b0 = LogisticRegression(max_iter=2000, class_weight="balanced").fit(scal.transform(props(dev["smiles_std"])), y)
    b0s = lambda smi_: b0.decision_function(scal.transform(props(list(smi_))))
    b_pool = b0s(pool)

    def per_pos(pos, own, S_pos):
        idx = np.arange(len(pos))
        per = {k: np.array([share(S_pos[k][i], S_pool[k][own[i]]) for i in idx]) for k in keys}
        bp = b0s(pos)
        per["B0"] = np.array([share(bp[i], b_pool[own[i]]) for i in idx])
        return per

    def summarize(name, per, labels, idx):
        r = {k: cw_mean(per[k], labels, idx) for k in keys + ["B0"]}
        for nm, v, w in (("E4-C2", "E4", "C2"), ("E4-B4", "E4", "B4"), ("B4-C2", "B4", "C2")):
            r[nm] = cw_mean(per[v] - per[w], labels, idx)
            r[nm + "_ci"] = boot(per[v], labels, idx, a.n_boot, rng, w=per[w])
        r["b0_plain"] = float(per["B0"][idx].mean())
        print(f"{name:22s} n {len(idx):3d} series {len(np.unique(labels[idx])):2d}  C2 {r['C2']:.3f}  AP {r['AP']:.3f}  FC {r['FC']:.3f}  MD {r['MD']:.3f}  B4 {r['B4']:.3f}  E4 {r['E4']:.3f}  B0 {r['B0']:.3f} (plain {r['b0_plain']:.3f})")
        print(f"{'':22s} E4-C2 {r['E4-C2']:+.3f} [{r['E4-C2_ci'][0]:+.3f}, {r['E4-C2_ci'][1]:+.3f}]   E4-B4 {r['E4-B4']:+.3f} [{r['E4-B4_ci'][0]:+.3f}, {r['E4-B4_ci'][1]:+.3f}]   B4-C2 {r['B4-C2']:+.3f} [{r['B4-C2_ci'][0]:+.3f}, {r['B4-C2_ci'][1]:+.3f}]")
        return r

    print("\n== DEVELOPMENT: Icagen ==")
    own, k = build_decoys(ic, pool, pm, a.per_pos)
    per = per_pos(ic, own, scores(views_for(ic)))
    res = summarize("Icagen", per, lab_ic, np.arange(len(ic)))
    match_ok = res["b0_plain"] <= 0.58
    print(f"Matching check: B0 plain {res['b0_plain']:.3f} (<= 0.58): {'ok' if match_ok else 'FAILED, no verdict'}")
    ga = match_ok and res["E4-C2"] >= 0.03 and res["E4-C2_ci"][0] > 0
    gb = match_ok and res["E4-B4"] >= 0.02 and res["E4-B4_ci"][0] > 0

    # ---------------- gate (c): dev HTS out-of-fold ----------------
    print("\n== gate (c): dev HTS out-of-fold ==")
    gcol = [x for x in dev.columns if "cluster" in x.lower()]
    groups = pd.factorize(dev[gcol[0]])[0] if gcol else pd.factorize(dev["smiles_std"])[0]
    oof = {k: np.zeros(len(y)) for k in dev_views}
    for tr, te in GroupKFold(5).split(Xc2, y, groups):
        for k, v in dev_views.items():
            oof[k][te] = lg(fit(v[tr], y[tr], par), v[te])
    oof_e4 = np.mean([oof[k] for k in dev_views], axis=0)
    auc = {k: roc_auc_score(y, oof[k]) for k in dev_views}
    auc_e4 = roc_auc_score(y, oof_e4)
    print("OOF pooled AUC: " + ", ".join(f"{k} {v:.3f}" for k, v in auc.items()) + f", E4 {auc_e4:.3f}; E4 - C2 {auc_e4 - auc['C2']:+.3f}")
    gc = (auc_e4 - auc["C2"]) >= -0.01
    print(f"\nGates: (a) E4-C2 >= +0.03 with lower bound > 0: {'PASS' if ga else 'FAIL'}; (b) E4-B4 >= +0.02 with lower bound > 0: {'PASS' if gb else 'FAIL'}; (c) HTS drop <= 0.01: {'PASS' if gc else 'FAIL'}")
    out = {"icagen": res, "oof": {**auc, "E4": auc_e4}, "gates_abc": {"a": bool(ga), "b": bool(gb), "c": bool(gc)}}

    def finish(v):
        print(f"\n== PRE-DECLARED READING == {v}")
        out["verdict"] = v
        (R / "view_ensemble_eval.json").write_text(json.dumps(out, indent=2, default=float))

    if not (ga and gb and gc):
        return finish("REJECTED: plain C2 stays (gates a-c not all passed; Angelini sets NOT used)" if match_ok else "NO VERDICT (matching inadequate); Angelini sets NOT used")
    if a.quick:
        print("--quick: confirmation skipped.")
        return
    if marker.exists():
        raise SystemExit(f"{marker} exists: the single Angelini confirmation was already run. Not repeated.")

    print("\n== CONFIRMATION (once): Angelini S2, S3, S5a, S5b ==")
    pos, setof, labels, off = [], [], [], 0
    for n_, f in FILES.items():
        lst = load_smiles(R / f)
        if lst:
            lb, _ = butina(lst)
            pos += lst
            setof += [n_] * len(lst)
            labels += list(lb + off)
            off += int(lb.max()) + 1
    setof, labels = np.array(setof), np.array(labels)
    own2, k = build_decoys(pos, pool, pm, a.per_pos)
    per2 = per_pos(pos, own2, scores(views_for(pos)))
    ok_idx, sets_out = [], {}
    for n_ in FILES:
        idx = np.where(setof == n_)[0]
        if len(idx):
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
        gd = pooled["E4-C2"] > 0 and pooled["E4-B4"] > 0
        v = "ACCEPTED as a computational result (all gates a-d passed); Angelini chemistry only" if gd else "REJECTED: the confirmation contradicts (d); plain C2 stays"
    else:
        v = "NO VERDICT on (d): no Angelini set passed matching; E4 NOT accepted, plain C2 stays"
    marker.write_text(json.dumps({"done": True}))
    finish(v)
    print("Statement: Angelini sets are close analogues of one another (E44 limit); not a cross-company statement.")


if __name__ == "__main__":
    main()
