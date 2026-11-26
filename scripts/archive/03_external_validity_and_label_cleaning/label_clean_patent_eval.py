#!/usr/bin/env python
"""
E64: label-cleaned C2 (D2 of E39) re-tested on the patent sets, with composition-matched random-removal controls. Declared in docs/experiment_log.md BEFORE this script was run.
Variants (frozen C2 parameters and features, dev HTS only, no ChEMBL data): BASE = plain C2; D2 = dev positives active in PubChem AID 1511 or AID 2648 are REMOVED from training (candidate);
D1 = positives active in AID 1511 removed (reported only, no gate); R = the same number of positives removed at random, thiocarbonyl share matched to D2's removed set, 5 seeds (per-positive scores averaged over seeds).
Cross-activity labels come from reports/pubchem_kcnq_cache.json (written by pubchem_kcnq_assays.py). Declared counts: 152 (1511) and 187 (1511 or 2648) of 476 dev positives.
ROLE FREEZE: development = Icagen (80 positives). Final confirmation = Angelini S2, S3, S5a, S5b, run ONCE and only if gates (a)-(c) pass. Patent positives are never trained on.
Decoys: 50 nearest on 8 z-scored properties per positive, hardest first, disjoint (as E62; BASE should reproduce E62's C2 of about 0.700 on Icagen). Metric: cluster-weighted share of decoys outscored, paired series bootstrap.
Gates (declared): (a) D2 - BASE >= +0.03 on Icagen with the paired bootstrap lower bound > 0; (b) D2 - R >= +0.02 on Icagen with the paired bootstrap lower bound > 0;
(c) dev HTS out-of-fold AUC on the 'selective' test set (all dev negatives + positives NOT active in 1511/2648), D2 - BASE >= -0.01 (5-fold groups from the 'cluster' column, as E39);
(d) single Angelini confirmation, pooled over sets whose matching check passes (B0 plain <= 0.58): D2 - BASE > 0 and D2 - R > 0. Matching check on Icagen: B0 plain <= 0.58 else no verdict.
Otherwise D2 is rejected and plain C2 stays. G-C is not used.
Usage: python scripts/label_clean_patent_eval.py [--workers 4] [--n-boot 5000] [--per-pos 50] [--quick]
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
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
THIO = Chem.MolFromSmarts("[#6]=[SX1]")
N_SEEDS = 5


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--per-pos", type=int, default=50)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    ensure_directories()
    P, R = DIRS["processed"], DIRS["reports"]
    marker = R / "e64_confirmation_done.json"
    par = dict(json.loads((R / "hts_final_candidate.json").read_text())["params"])
    if a.quick:
        par["iters"] = min(par["iters"], 30)
    rng = np.random.default_rng(SEED)

    sp = pd.read_csv(P / "hts_split.csv")
    dev = sp[sp["split"] == "dev"].reset_index(drop=True)
    y = dev["label"].to_numpy().astype(int)
    cidc = col(dev, "cid", "pubchem_cid")
    counts, desc = dev_features(dev, a.workers)
    keep = np.where((counts > 0).sum(axis=0) >= 10)[0]
    X = matrix(counts, desc, keep)

    # ---------------- cross-activity labels ----------------
    cache = json.loads((R / "pubchem_kcnq_cache.json").read_text())["cids"]
    for k in ("1511", "2648"):
        if k not in cache:
            raise SystemExit(f"AID {k} is not in reports/pubchem_kcnq_cache.json; run scripts/pubchem_kcnq_assays.py first.")
    act1511, act2648 = set(cache["1511"]["active"]), set(cache["2648"]["active"])
    cid = dev[cidc].astype("Int64").to_numpy()
    in1511 = np.array([(c is not pd.NA) and (int(c) in act1511) for c in cid]) & (y == 1)
    in_any = np.array([(c is not pd.NA) and (int(c) in act1511 or int(c) in act2648) for c in cid]) & (y == 1)
    print(f"Dev positives {int(y.sum())}: active in 1511 {int(in1511.sum())} (declared 152), in 1511 or 2648 {int(in_any.sum())} (declared 187)")
    thio = np.array([Chem.MolFromSmiles(s) is not None and Chem.MolFromSmiles(s).HasSubstructMatch(THIO) for s in dev["smiles_std"]])
    pos_idx = np.where(y == 1)[0]
    rem_thio = int((in_any & thio).sum())
    print(f"Thiocarbonyl among removed (D2): {rem_thio} of {int(in_any.sum())}; among all dev positives {int((thio & (y == 1)).sum())} of {int(y.sum())}")

    def keep_mask(removed):
        m = np.ones(len(y), bool)
        m[removed] = False
        return m

    def fit_mask(m):
        return fit(X[m], y[m], par)

    models = {"BASE": fit(X, y, par), "D1": fit_mask(keep_mask(np.where(in1511)[0])), "D2": fit_mask(keep_mask(np.where(in_any)[0]))}
    rand_models = []
    p_thio = [i for i in pos_idx if thio[i]]
    p_non = [i for i in pos_idx if not thio[i]]
    for s in range(N_SEEDS):
        r = np.random.default_rng(SEED + 100 + s)
        rem = list(r.choice(p_thio, rem_thio, replace=False)) + list(r.choice(p_non, int(in_any.sum()) - rem_thio, replace=False))
        rand_models.append(fit_mask(keep_mask(np.array(rem))))
    print(f"Fitted BASE, D1, D2 and {N_SEEDS} composition-matched random-removal models")

    # ---------------- gate (c): dev HTS out-of-fold on the selective test set ----------------
    gcol = [x for x in dev.columns if "cluster" in x.lower()]
    groups = pd.factorize(dev[gcol[0]])[0] if gcol else pd.factorize(dev["smiles_std"])[0]
    oofb, oofd = np.zeros(len(y)), np.zeros(len(y))
    for tr, te in GroupKFold(5).split(X, y, groups):
        oofb[te] = fit(X[tr], y[tr], par).predict_proba(X[te])[:, 1]
        trk = tr[~in_any[tr]]
        oofd[te] = fit(X[trk], y[trk], par).predict_proba(X[te])[:, 1]
    test = ~in_any
    aucb, aucd = roc_auc_score(y[test], oofb[test]), roc_auc_score(y[test], oofd[test])
    print(f"\nHTS out-of-fold, selective test set ({int(test.sum())} compounds, {int(y[test].sum())} positives): BASE {aucb:.3f}, D2 {aucd:.3f}, D2 - BASE {aucd - aucb:+.3f}   (E39: 0.747 / 0.740 / -0.007 on its folds)")
    gc = (aucd - aucb) >= -0.01

    # ---------------- decoy pool, B0 ----------------
    pool = []
    for s in pd.read_csv(P / "hts_unused_inactives.csv")["smiles"]:
        m_ = standardize(s)
        if m_ is not None:
            pool.append(Chem.MolToSmiles(m_))
    locked = [x for x in sp.loc[(sp["split"] == "locked") & (sp["label"] == 0), "smiles_std"] if isinstance(x, str) and Chem.MolFromSmiles(x) is not None]
    pool = list(dict.fromkeys(pool + locked))
    pm_all = props(pool)
    pcn, pdn = compute_features(pool, a.workers)
    Xpool = matrix(pcn, pdn, keep)
    scal = StandardScaler().fit(props(dev["smiles_std"]))
    b0 = LogisticRegression(max_iter=2000, class_weight="balanced").fit(scal.transform(props(dev["smiles_std"])), y)
    b0s = lambda smi: b0.decision_function(scal.transform(props(list(smi))))
    b_pool = b0s(pool)
    pool_sc = {k: m.predict_proba(Xpool)[:, 1] for k, m in models.items()}
    pool_sc["R"] = [m.predict_proba(Xpool)[:, 1] for m in rand_models]

    def score(pos, own):
        pcn_, pdn_ = compute_features(pos, a.workers)
        Xp = matrix(pcn_, pdn_, keep)
        per = {}
        for k, m in models.items():
            sc = m.predict_proba(Xp)[:, 1]
            per[k] = np.array([share(sc[i], pool_sc[k][own[i]]) for i in range(len(pos))])
        rs = []
        for j, m in enumerate(rand_models):
            sc = m.predict_proba(Xp)[:, 1]
            rs.append(np.array([share(sc[i], pool_sc["R"][j][own[i]]) for i in range(len(pos))]))
        per["R"] = np.mean(rs, axis=0)
        bp = b0s(pos)
        per["B0"] = np.array([share(bp[i], b_pool[own[i]]) for i in range(len(pos))])
        return per

    def summarize(name, per, labels, idx):
        r = {k: cw_mean(per[k], labels, idx) for k in ["BASE", "D1", "D2", "R", "B0"]}
        for nm, other in (("D2-BASE", "BASE"), ("D2-R", "R"), ("D1-BASE", "BASE")):
            v = "D2" if nm.startswith("D2") else "D1"
            r[nm] = cw_mean(per[v] - per[other], labels, idx)
            r[nm + "_ci"] = boot(per[v], labels, idx, a.n_boot, rng, w=per[other])
        r["b0_plain"] = float(per["B0"][idx].mean())
        print(f"{name:22s} n {len(idx):3d} series {len(np.unique(labels[idx])):2d}  BASE {r['BASE']:.3f}  D2 {r['D2']:.3f}  D1 {r['D1']:.3f}  R {r['R']:.3f}  B0 {r['B0']:.3f} (plain {r['b0_plain']:.3f})")
        print(f"{'':22s} D2-BASE {r['D2-BASE']:+.3f} [{r['D2-BASE_ci'][0]:+.3f}, {r['D2-BASE_ci'][1]:+.3f}]   D2-R {r['D2-R']:+.3f} [{r['D2-R_ci'][0]:+.3f}, {r['D2-R_ci'][1]:+.3f}]   D1-BASE {r['D1-BASE']:+.3f} [{r['D1-BASE_ci'][0]:+.3f}, {r['D1-BASE_ci'][1]:+.3f}]")
        return r

    out = {"oof": {"base": aucb, "d2": aucd}}
    print("\n== DEVELOPMENT: Icagen ==")
    c = pd.read_csv(R / "bindingdb_candidates.csv", dtype=str, keep_default_na=False)
    src, smi = col(c, "source"), col(c, "smiles", "bindingdb_smiles", "smiles_std")
    c = c[c[src].isin(PASSED)]
    if "new_positive" in c.columns:
        c = c[c["new_positive"].str.lower().isin(["true", "1", "yes"])]
    ic = list(c[c[smi].map(lambda s: Chem.MolFromSmiles(s) is not None)][smi].drop_duplicates())
    lab_ic, _ = butina(ic)
    own, k = build_decoys(ic, pool, pm_all, a.per_pos)
    per = score(ic, own)
    res = summarize("Icagen", per, lab_ic, np.arange(len(ic)))
    out["icagen"] = res
    match_ok = res["b0_plain"] <= 0.58
    ga = match_ok and res["D2-BASE"] >= 0.03 and res["D2-BASE_ci"][0] > 0
    gb = match_ok and res["D2-R"] >= 0.02 and res["D2-R_ci"][0] > 0
    print(f"Matching check: B0 plain {res['b0_plain']:.3f} (<= 0.58): {'ok' if match_ok else 'FAILED, no verdict'}")
    print(f"\nGates: (a) D2-BASE >= +0.03 with lower bound > 0: {'PASS' if ga else 'FAIL'}; (b) D2-R >= +0.02 with lower bound > 0: {'PASS' if gb else 'FAIL'}; (c) HTS selective-positive AUC drop <= 0.01: {'PASS' if gc else 'FAIL'}")
    out["gates_abc"] = {"a": bool(ga), "b": bool(gb), "c": bool(gc)}

    def finish(verdict):
        print(f"\n== PRE-DECLARED READING == {verdict}")
        out["verdict"] = verdict
        (R / "label_clean_patent_eval.json").write_text(json.dumps(out, indent=2, default=float))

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
            lab, _ = butina(lst)
            pos += lst
            setof += [n_] * len(lst)
            labels += list(lab + off)
            off += int(lab.max()) + 1
    setof, labels = np.array(setof), np.array(labels)
    own2, k = build_decoys(pos, pool, pm_all, a.per_pos)
    per2 = score(pos, own2)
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
        gd = pooled["D2-BASE"] > 0 and pooled["D2-R"] > 0
        verdict = "ACCEPTED as a computational result (all gates a-d passed); Angelini chemistry only" if gd else "REJECTED: the confirmation contradicts (d); plain C2 stays"
    else:
        verdict = "NO VERDICT on (d): no Angelini set passed matching; D2 is NOT accepted, plain C2 stays"
    marker.write_text(json.dumps({"done": True}))
    finish(verdict)
    print("Statement: Angelini sets are close analogues of one another (E44 limit); not a cross-company statement. Biohaven not used.")


if __name__ == "__main__":
    main()
