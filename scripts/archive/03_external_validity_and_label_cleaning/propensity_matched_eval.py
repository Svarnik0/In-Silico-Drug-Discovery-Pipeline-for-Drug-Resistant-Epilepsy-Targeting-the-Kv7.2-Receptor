#!/usr/bin/env python
"""
E71: the parked yardstick step. Propensity-matched decoys from the UNION of the MLSMR and MEDCHEM pools, matched on the cross-fitted style score P1 (Morgan-bit logistic regression, MEDCHEM vs MLSMR) and on the B0 value, after a 1,000-nearest candidate step on the 8 z-scored properties.
Declared in docs/experiment_log.md BEFORE this script was run, including the STOPPING RULE: this is the last redesign of the yardstick; one run; nothing is changed after the output is seen.
Nothing is trained for the models: plain C2, B0 and NN are scored as fitted on dev HTS. Independent AUDIT probe P2 = HistGradientBoosting on the C2 feature matrix, MEDCHEM vs MLSMR, cross-fitted.
Adequacy per cell: A1 B0 plain AUC in [0.42, 0.58]; A2 P2 valid (OOF AUC >= 0.90) and P2 AUC positives vs decoys in [0.40, 0.60]; A3 P1 AUC positives vs decoys in [0.45, 0.55].
Readings, Y1, Y2, Y3 as declared in the log. Usage: python scripts/propensity_matched_eval.py [--workers 4] [--n-boot 5000] [--per-pos 50] [--quick]
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from chem_utils import standardize
from chembl_variant_eval import FILES, load_smiles
from common import DIRS, ensure_directories
from company_eval import butina, share
from gc_v2_decoys import props
from icagen_eval import MG, PASSED, boot, col, cw_mean
from style_matched_eval import build_decoys_m2, style_probe
from train_hts_models import compute_features
from transfer_chembl_test import SEED, dev_features, fit, matrix

RDLogger.DisableLog("rdApp.*")
NCAND = 1000


def build_decoys_m3(pos, pool_props, s_pool, b_pool, s_pos, b_pos, per_pos, ncand=NCAND):
    """M3: ncand nearest unused union-pool compounds on 8 z-scored properties, of which the per_pos closest in (z style score, z B0 value); hardest positive first; disjoint."""
    pp = props(pos)
    sc = StandardScaler().fit(np.vstack([pp, pool_props]))
    zp, zm = sc.transform(pp), sc.transform(pool_props)
    mu_s, sd_s, mu_b, sd_b = s_pool.mean(), s_pool.std() + 1e-9, b_pool.mean(), b_pool.std() + 1e-9
    zs_pool, zb_pool = (s_pool - mu_s) / sd_s, (b_pool - mu_b) / sd_b
    zs_pos, zb_pos = (s_pos - mu_s) / sd_s, (b_pos - mu_b) / sd_b
    used = np.zeros(len(zm), bool)
    k = min(per_pos, max(1, len(zm) // (2 * len(pos))))
    nn = np.array([np.linalg.norm(zm - zp[i], axis=1).min() for i in range(len(pos))])
    own = {}
    for i in np.argsort(-nn):
        d = np.linalg.norm(zm - zp[i], axis=1)
        d[used] = np.inf
        cand = np.argsort(d)[:max(ncand, k)]
        d2 = (zs_pool[cand] - zs_pos[i]) ** 2 + (zb_pool[cand] - zb_pos[i]) ** 2
        idx = cand[np.argsort(d2)[:k]]
        used[idx] = True
        own[int(i)] = idx
    return own, k


def audit_probe(X_med, X_mls, rng, iters):
    """P2: HistGradientBoosting on the C2 feature matrix, MEDCHEM vs MLSMR, 2-fold cross-fit; returns OOF scores per pool, a scorer for new rows (mean of folds) and the OOF AUC."""
    fm, fl = rng.integers(0, 2, len(X_med)), rng.integers(0, 2, len(X_mls))
    oof_m, oof_l, models = np.zeros(len(X_med)), np.zeros(len(X_mls)), []
    for k in (0, 1):
        trm, trl = fm != k, fl != k
        m = HistGradientBoostingClassifier(max_iter=iters, random_state=SEED).fit(np.vstack([X_med[trm], X_mls[trl]]), np.r_[np.ones(trm.sum()), np.zeros(trl.sum())])
        models.append(m)
        oof_m[~trm] = m.decision_function(X_med[~trm])
        oof_l[~trl] = m.decision_function(X_mls[~trl])
    auc = float(roc_auc_score(np.r_[np.ones(len(X_med)), np.zeros(len(X_mls))], np.r_[oof_m, oof_l]))
    return oof_m, oof_l, (lambda X: np.mean([m.decision_function(X) for m in models], axis=0)), auc


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--per-pos", type=int, default=50)
    ap.add_argument("--quick", action="store_true", help="smoke test: 30 iterations for C2 and 50 for P2 (NOT a result)")
    a = ap.parse_args()
    ensure_directories()
    P, R = DIRS["processed"], DIRS["reports"]
    par = dict(json.loads((R / "hts_final_candidate.json").read_text())["params"])
    p2_iters = 200
    if a.quick:
        par["iters"] = min(par["iters"], 30)
        p2_iters = 50
    rng = np.random.default_rng(SEED)
    sp = pd.read_csv(P / "hts_split.csv")
    dev = sp[sp["split"] == "dev"].reset_index(drop=True)
    y = dev["label"].to_numpy().astype(int)
    counts, desc = dev_features(dev, a.workers)
    keep = np.where((counts > 0).sum(axis=0) >= 10)[0]
    model = fit(matrix(counts, desc, keep), y, par)
    scal = StandardScaler().fit(props(dev["smiles_std"]))
    b0 = LogisticRegression(max_iter=2000, class_weight="balanced").fit(scal.transform(props(dev["smiles_std"])), y)
    hts_pos_fp = [MG.GetFingerprint(Chem.MolFromSmiles(s)) for s in sp.loc[sp["label"] == 1, "smiles_std"] if isinstance(s, str) and Chem.MolFromSmiles(s) is not None]
    dev_pos_fp = [MG.GetFingerprint(Chem.MolFromSmiles(s)) for s in dev.loc[dev["label"] == 1, "smiles_std"] if isinstance(s, str) and Chem.MolFromSmiles(s) is not None]

    # ---------------- test sets (as E63b) ----------------
    sets = {}
    c = pd.read_csv(R / "bindingdb_candidates.csv", dtype=str, keep_default_na=False)
    src, smi = col(c, "source"), col(c, "smiles", "bindingdb_smiles", "smiles_std")
    c = c[c[src].isin(PASSED)]
    if "new_positive" in c.columns:
        c = c[c["new_positive"].str.lower().isin(["true", "1", "yes"])]
    sets["icagen"] = list(c[c[smi].map(lambda s: Chem.MolFromSmiles(s) is not None)][smi].drop_duplicates())
    for n_, f in FILES.items():
        sets[n_] = load_smiles(R / f)
    bm = pd.read_csv(P / "kv7_benchmark_compounds.csv")
    bm = bm[[Chem.MolFromSmiles(s) is not None for s in bm["smiles"]]].reset_index(drop=True)
    ikc = "inchikey" if "inchikey" in bm.columns else bm.columns[0]
    pot = bm[bm["class"] == "opener_potent"].drop_duplicates(ikc).reset_index(drop=True)
    sets["chembl_potent"] = list(pot["smiles"])
    ps = np.array([max(DataStructs.BulkTanimotoSimilarity(MG.GetFingerprint(Chem.MolFromSmiles(s)), hts_pos_fp)) for s in pot["smiles"]])
    sets["chembl_far"] = [s for s, v in zip(pot["smiles"], ps) if v < 0.40]
    print("Test sets: " + ", ".join(f"{k} {len(v)}" for k, v in sets.items()))

    # ---------------- pools (as E63b) ----------------
    mls = []
    for s in pd.read_csv(P / "hts_unused_inactives.csv")["smiles"]:
        m_ = standardize(s)
        if m_ is not None:
            mls.append(Chem.MolToSmiles(m_))
    locked = [x for x in sp.loc[(sp["split"] == "locked") & (sp["label"] == 0), "smiles_std"] if isinstance(x, str) and Chem.MolFromSmiles(x) is not None]
    mls = list(dict.fromkeys(mls + locked))
    mpath = P / "e63_medchem_pool.csv"
    if not mpath.exists():
        raise SystemExit("data/processed/e63_medchem_pool.csv not found: run scripts/build_medchem_pool.py first.")
    raw = pd.read_csv(mpath)
    guard = hts_pos_fp + [MG.GetFingerprint(Chem.MolFromSmiles(s)) for s in bm["smiles"]] + [MG.GetFingerprint(Chem.MolFromSmiles(s)) for v in sets.values() for s in v]
    med = []
    for s in raw["smiles"].dropna():
        m_ = standardize(s)
        if m_ is None or not (12 <= m_.GetNumHeavyAtoms() <= 50):
            continue
        if max(DataStructs.BulkTanimotoSimilarity(MG.GetFingerprint(m_), guard)) >= 0.50:
            continue
        med.append(Chem.MolToSmiles(m_))
    med = list(dict.fromkeys(med))
    mls = [s for s in mls if s not in set(med)]
    print(f"Pools: MLSMR {len(mls)}; MEDCHEM {len(med)} after the filter; union {len(mls) + len(med)}")

    pools, X = {}, {}
    for nm, lst in (("MLSMR", mls), ("MEDCHEM", med)):
        cc, dd = compute_features(lst, a.workers)
        X[nm] = matrix(cc, dd, keep)
        fps = [MG.GetFingerprint(Chem.MolFromSmiles(s)) for s in lst]
        pools[nm] = {"smi": lst, "props": props(lst), "c2": model.predict_proba(X[nm])[:, 1], "b0": b0.decision_function(scal.transform(props(lst))),
                     "nn": np.array([max(DataStructs.BulkTanimotoSimilarity(f, dev_pos_fp)) for f in fps]), "fps": fps}

    print("\nFitting the matching probe P1 (Morgan-bit logistic) and the audit probe P2 (HistGradientBoosting on the C2 features) ...")
    p1_oof, p1_new, p1_auc = style_probe(pools, rng)
    p2_m, p2_l, p2_new, p2_auc = audit_probe(X["MEDCHEM"], X["MLSMR"], rng, p2_iters)
    v1, v2 = p1_auc >= 0.90, p2_auc >= 0.90
    print(f"P1 out-of-fold AUC {p1_auc:.3f} ({'valid' if v1 else 'NOT valid'}); P2 out-of-fold AUC {p2_auc:.3f} ({'valid' if v2 else 'NOT valid'})")

    # union pool arrays: MLSMR first, then MEDCHEM
    nM = len(mls)
    U = {"props": np.vstack([pools["MLSMR"]["props"], pools["MEDCHEM"]["props"]])}
    for k in ("c2", "b0", "nn"):
        U[k] = np.r_[pools["MLSMR"][k], pools["MEDCHEM"][k]]
    U["p1"] = np.r_[p1_oof["MLSMR"], p1_oof["MEDCHEM"]]
    U["p2"] = np.r_[p2_l, p2_m]
    is_med = np.r_[np.zeros(nM, bool), np.ones(len(med), bool)]

    verdict = lambda m, lo, lb, d: "GENERALISES" if (m >= 0.65 and lo > 0.5 and lb > 0.5 and d >= 0.10) else "FAILS" if m < 0.55 else "INCONCLUSIVE"
    out, table = {"p1_auc": p1_auc, "p2_auc": p2_auc}, []
    print(f"\n{'set':14s}{'n':>4s}{'ser':>4s}{'B0 plain':>9s}{'P1 AUC':>8s}{'P2 AUC':>8s}{'adeq':>6s}{'MED%':>6s}{'C2 cw-AUC':>10s}{'95% CI':>16s}{'B0 cw':>7s}{'NN cw':>7s}  {'ref P2 (M2/MLSMR)':>18s}  reading")
    for name, pos in sets.items():
        if len(pos) < 5:
            continue
        lab, pfps = butina(pos)
        pcn, pdn = compute_features(pos, a.workers)
        Xp = matrix(pcn, pdn, keep)
        c2p = model.predict_proba(Xp)[:, 1]
        b0p = b0.decision_function(scal.transform(props(pos)))
        nnp = np.array([max(DataStructs.BulkTanimotoSimilarity(f, dev_pos_fp)) for f in pfps])
        s1p, s2p = p1_new(pfps), p2_new(Xp)
        idx = np.arange(len(pos))
        own, k = build_decoys_m3(pos, U["props"], U["p1"], U["b0"], s1p, b0p, a.per_pos)
        per = {kk: np.array([share(sc[i], U[key][own[i]]) for i in idx]) for kk, sc, key in (("c2", c2p, "c2"), ("b0", b0p, "b0"), ("nn", nnp, "nn"))}
        dec = np.concatenate([own[i] for i in idx])
        auc_of = lambda sp_, key, d_: float(roc_auc_score(np.r_[np.ones(len(idx)), np.zeros(len(d_))], np.r_[sp_, U[key][d_]]))
        b0plain, a_p1, a_p2 = float(per["b0"].mean()), auc_of(s1p, "p1", dec), auc_of(s2p, "p2", dec)
        own_ref, _ = build_decoys_m2(pos, pools["MLSMR"]["props"], pools["MLSMR"]["b0"], b0p, a.per_pos)
        ref_p2 = auc_of(s2p, "p2", np.concatenate([own_ref[i] for i in idx]))
        a1, a2, a3 = 0.42 <= b0plain <= 0.58, (v2 and 0.40 <= a_p2 <= 0.60), (v1 and 0.45 <= a_p1 <= 0.55)
        adequate = a1 and a2 and a3
        m, bb, nnm = cw_mean(per["c2"], lab, idx), cw_mean(per["b0"], lab, idx), cw_mean(per["nn"], lab, idx)
        lo, hi = boot(per["c2"], lab, idx, a.n_boot, rng)
        ns = len(np.unique(lab))
        big = np.argmax(np.bincount(lab))
        sub = idx[lab != big]
        lb = boot(per["c2"], lab, sub, a.n_boot, rng)[0] if len(np.unique(lab[sub])) > 1 else float("nan")
        if not adequate:
            rd = "NO VERDICT (" + ", ".join(x for x, ok in (("A1 fails", a1), ("A2 fails", a2), ("A3 fails", a3)) if not ok) + ")"
        elif ns < 6:
            rd = "descriptive (< 6 series)"
        else:
            rd = verdict(m, lo, lb, m - bb)
        medfrac = 100 * float(is_med[dec].mean())
        print(f"{name:14s}{len(pos):4d}{ns:4d}{b0plain:9.3f}{a_p1:8.3f}{a_p2:8.3f}{'yes' if adequate else 'NO':>6s}{medfrac:6.0f}{m:10.3f}  [{lo:5.3f},{hi:5.3f}]{bb:7.3f}{nnm:7.3f}  {ref_p2:18.3f}  {rd}")
        out[name] = {"n": len(pos), "series": ns, "k": k, "b0_plain": b0plain, "p1_auc": a_p1, "p2_auc": a_p2, "ref_p2_m2_mlsmr": ref_p2, "adequate": bool(adequate), "med_frac": medfrac,
                     "c2": m, "ci": [lo, hi], "b0": bb, "nn": nnm, "reading": rd}
        table.append((name, adequate, m, lo, bb, nnm, rd))
    print("\n== PRE-DECLARED READINGS ==")
    ad = [t for t in table if t[1]]
    if not ad:
        y1 = "no verdict (Y2)"
        print("Y2: no set is adequate under the propensity matching: the style confound cannot be removed with these pools; the yardstick exercise is CLOSED (declared stopping rule). External AUCs stay paired differences with the confound attached.")
    else:
        print("Adequate sets: " + ", ".join(t[0] for t in ad))
        yy = [t for t in ad if t[0] == "chembl_potent"]
        if not yy:
            y1 = "no verdict (chembl_potent not adequate)"
        else:
            _, _, m, lo, bb, nnm, _ = yy[0]
            y1 = "the low ChEMBL score was a decoy artefact" if (m >= 0.65 and lo > 0.5 and m - bb >= 0.10) else "the low ChEMBL score is real" if m < 0.55 else "inconclusive"
            print(f"Y3: NN {nnm:.3f} vs C2 {m:.3f} on chembl_potent: " + ("no learned advantage over nearest-neighbour similarity there" if nnm >= m else "C2 above nearest-neighbour similarity"))
        print(f"Y1 (ChEMBL question): {y1}")
    out["Y1"] = y1
    (R / "propensity_matched_eval.json").write_text(json.dumps(out, indent=2, default=float))
    print("Saved reports/propensity_matched_eval.json")


if __name__ == "__main__":
    main()
