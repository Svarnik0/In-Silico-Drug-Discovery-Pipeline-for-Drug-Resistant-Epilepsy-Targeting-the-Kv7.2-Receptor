#!/usr/bin/env python
"""
E42: retrain the BBB model on B3DB and judge it on a FRESH validation set that the old model never saw (rules declared in the log before any real run).

Data: data/admet/B3DB_classification.tsv  (https://github.com/theochem/B3DB, file B3DB/B3DB_classification.tsv; columns SMILES, "BBB+/BBB-", group).
Old model: models/admet/BBB.joblib trained on TDC BBB_Martins (data/admet/BBB.csv).

Fresh validation set V = scaffold groups drawn at random (seed 2026) from B3DB compounds that are NOT in BBB_Martins (by connectivity key), until about
40 % of those compounds are held out. Every compound sharing a scaffold with V is removed from the new model's training set (scaffold-disjoint). The old model
has never seen any V compound. The 26 anti-seizure drugs (and all other validation-panel drugs) are removed from every training set.

Gates (all four must hold for ACCEPT; none is changed after the run):
  G1  scaffold-grouped 5-fold pooled out-of-fold AUC on the new training set >= 0.85   (same gate as E27)
  G2  AUC of the new model on V >= 0.85
  G3  AUC(new) - AUC(old) on V >= +0.02 with paired scaffold-group bootstrap 95 % CI above 0   (skipped, and reported as such, if the old model/data are missing)
  G4  sensitivity of the new model on V at p >= 0.5 (share of BBB+ compounds called BBB+) >= 0.85, so a counted "p < 0.5" flag removes at most 15 % of true BBB+ compounds
V must hold >= 300 compounds with >= 100 of each class, otherwise it is NOT USABLE and no verdict is given.
Descriptive only (not gates): AUC per B3DB quality group, specificity, recall on the 26 anti-seizure drugs (they were looked at in E27, so they cannot validate a tuned model),
old-model numbers on the same rows.
ACCEPT does NOT make BBB a counted flag by itself: counting is a separate declared step (E43). Without ACCEPT, BBB stays shown-not-counted.

Usage: python scripts/bbb_b3db.py [--b3db data/admet/B3DB_classification.tsv] [--n-boot 1000] [--install] [--quick]
  --install   only with ACCEPT: copies the old models/admet/BBB.joblib to BBB_martins.joblib and puts the new model in its place
  --quick     smoke test on a 1,500-row subsample (not for results)
"""
from __future__ import annotations

import argparse
import json
import shutil
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

from admet_common import connectivity_key, featurize, reference_keys, scaffold, std_mol, tree_matrix
from common import PROJECT_DIR
from train_admet import new_model

SEED = 2026
GATE_CV, GATE_V, GATE_GAIN, GATE_SENS = 0.85, 0.85, 0.02, 0.85
V_FRACTION, V_MIN, V_MIN_CLASS = 0.40, 300, 100


def load_b3db(path):
    df = pd.read_csv(path, sep="\t")
    df = df.rename(columns={"BBB+/BBB-": "label"})
    mols, rows = [], []
    for i, r in df.iterrows():
        m = std_mol(r["SMILES"])
        if m is not None:
            mols.append(m)
            rows.append({"y": int(str(r["label"]).strip() == "BBB+"), "group_q": r.get("group", ""), "name": r.get("compound_name", "")})
    tab = pd.DataFrame(rows)
    tab["key"] = [connectivity_key(m) for m in mols]
    tab["i"] = np.arange(len(tab))
    conflict = tab.groupby("key")["y"].nunique()
    bad = set(conflict[conflict > 1].index)
    keep = tab["key"].notna() & ~tab["key"].isin(bad) & ~tab.duplicated("key")
    print(f"B3DB: {len(df)} rows -> {int(keep.sum())} unique usable ({len(bad)} label conflicts dropped)")
    idx = tab.loc[keep, "i"].to_numpy()
    return [mols[i] for i in idx], tab.loc[keep].reset_index(drop=True)


def martins_keys(path):
    if not path.exists():
        return None
    df = pd.read_csv(path)
    keys = set()
    for s in df["smiles"]:
        m = std_mol(s)
        k = connectivity_key(m) if m is not None else None
        if k:
            keys.add(k)
    return keys


def boot_diff(y, p_new, p_old, groups, n_boot, rng):
    ug = np.unique(groups)
    idx_by = {g: np.where(groups == g)[0] for g in ug}
    diffs = []
    for _ in range(n_boot):
        pick = rng.choice(ug, size=len(ug), replace=True)
        ii = np.concatenate([idx_by[g] for g in pick])
        yy = y[ii]
        if yy.min() == yy.max():
            continue
        diffs.append(roc_auc_score(yy, p_new[ii]) - roc_auc_score(yy, p_old[ii]))
    d = np.array(diffs)
    return float(np.mean(d)), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--b3db", default=str(PROJECT_DIR / "data" / "admet" / "B3DB_classification.tsv"))
    ap.add_argument("--asd", default=str(PROJECT_DIR / "data" / "reference" / "asd_reference.csv"))
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--install", action="store_true")
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    (PROJECT_DIR / "reports").mkdir(exist_ok=True)

    mols, tab = load_b3db(a.b3db)
    ref_keys = reference_keys(a.asd)
    is_ref = tab["key"].isin(ref_keys).to_numpy()
    print(f"{int(is_ref.sum())} validation-panel drugs removed from training")
    mk = martins_keys(PROJECT_DIR / "data" / "admet" / "BBB.csv")
    if mk is None:
        print("data/admet/BBB.csv missing: V cannot be defined as 'not in BBB_Martins'; all non-panel B3DB compounds are candidates and the old model is not compared")
    in_martins = tab["key"].isin(mk).to_numpy() if mk is not None else np.zeros(len(tab), bool)
    if a.quick:
        rng0 = np.random.default_rng(1)
        sel = np.sort(rng0.choice(len(tab), size=min(1500, len(tab)), replace=False))
        mols, tab = [mols[i] for i in sel], tab.iloc[sel].reset_index(drop=True)
        is_ref, in_martins = is_ref[sel], in_martins[sel]

    scaf = np.array([scaffold(m) or f"acyclic_{i}" for i, m in enumerate(mols)])
    cand = np.where(~in_martins & ~is_ref)[0]
    rng = np.random.default_rng(SEED)
    groups = rng.permutation(np.unique(scaf[cand]))
    in_v = np.zeros(len(tab), bool)
    v_groups, n_v = set(), 0
    for g in groups:
        if n_v >= V_FRACTION * len(cand):
            break
        members = cand[scaf[cand] == g]
        v_groups.add(g)
        in_v[members] = True
        n_v += len(members)
    train = ~in_v & ~is_ref & ~np.isin(scaf, list(v_groups))
    y = tab["y"].to_numpy()
    print(f"V: {int(in_v.sum())} compounds ({int(y[in_v].sum())} BBB+, {int((1 - y[in_v]).sum())} BBB-), {len(v_groups)} scaffold groups; new-model training set {int(train.sum())} "
          f"({int(y[train].sum())} BBB+); features...")
    usable = in_v.sum() >= V_MIN and y[in_v].sum() >= V_MIN_CLASS and (1 - y[in_v]).sum() >= V_MIN_CLASS
    if not usable and not a.quick:
        raise SystemExit("V is NOT USABLE under the declared minimums; no verdict.")

    counts, desc, bits = featurize(mols)
    print(f"  features done [{(time.time() - t0) / 60:.1f} min]")
    keep = np.where((counts[train] > 0).sum(axis=0) >= 10)[0]
    X = tree_matrix(counts, desc, keep)
    Xt, yt = X[train], y[train]
    gt = pd.factorize(scaf[train])[0]
    oof, fold_auc = np.zeros(len(yt)), []
    for tr, te in GroupKFold(n_splits=5).split(Xt, yt, gt):
        m = new_model().fit(Xt[tr], yt[tr])
        oof[te] = m.predict_proba(Xt[te])[:, 1]
        fold_auc.append(roc_auc_score(yt[te], oof[te]))
    cv_auc = float(roc_auc_score(yt, oof))
    print(f"G1 scaffold-grouped CV AUC {cv_auc:.3f} (folds {np.round(fold_auc, 3).tolist()}) vs {GATE_CV} -> {'PASS' if cv_auc >= GATE_CV else 'FAIL'}  [{(time.time() - t0) / 60:.1f} min]")
    model = new_model().fit(Xt, yt)
    Xv, yv, gv = X[in_v], y[in_v], scaf[in_v]
    p_new = model.predict_proba(Xv)[:, 1]
    auc_new = float(roc_auc_score(yv, p_new))
    sens = float((p_new[yv == 1] >= 0.5).mean())
    spec = float((p_new[yv == 0] < 0.5).mean())
    print(f"G2 new model on V: AUC {auc_new:.3f} vs {GATE_V} -> {'PASS' if auc_new >= GATE_V else 'FAIL'}")
    print(f"G4 new model on V at p>=0.5: sensitivity {sens:.3f} (gate {GATE_SENS}) -> {'PASS' if sens >= GATE_SENS else 'FAIL'}; specificity {spec:.3f} (descriptive)")

    old_path = PROJECT_DIR / "models" / "admet" / "BBB.joblib"
    g3, auc_old, diff = None, None, None
    old = joblib.load(old_path) if (old_path.exists() and mk is not None) else None
    if old is not None:
        Xo = tree_matrix(counts[in_v], desc[in_v], old["keep"])
        p_old = old["model"].predict_proba(Xo)[:, 1]
        auc_old = float(roc_auc_score(yv, p_old))
        diff = boot_diff(yv, p_new, p_old, gv, a.n_boot, np.random.default_rng(SEED))
        g3 = bool(diff[0] >= GATE_GAIN and diff[1] > 0)
        print(f"G3 old model (BBB_Martins) on the same V: AUC {auc_old:.3f}; new - old {diff[0]:+.3f} [{diff[1]:+.3f}, {diff[2]:+.3f}] (gate >= +{GATE_GAIN} and CI > 0) -> {'PASS' if g3 else 'FAIL'}")
    else:
        print("G3 skipped: old model or BBB_Martins data not found")

    print("Descriptive: new-model V AUC by B3DB quality group: " + ", ".join(
        f"{g} {roc_auc_score(yv[tab.loc[in_v, 'group_q'].to_numpy() == g], p_new[tab.loc[in_v, 'group_q'].to_numpy() == g]):.3f} (n={(tab.loc[in_v, 'group_q'] == g).sum()})"
        for g in sorted(tab.loc[in_v, "group_q"].dropna().unique())
        if len(set(yv[tab.loc[in_v, 'group_q'].to_numpy() == g])) == 2))

    # final model on every non-panel B3DB compound (after the verdict is fixed by the V results above)
    allm = ~is_ref
    keep_f = np.where((counts[allm] > 0).sum(axis=0) >= 10)[0]
    final = new_model().fit(tree_matrix(counts[allm], desc[allm], keep_f), y[allm])
    asd = pd.read_csv(a.asd)
    am = [std_mol(s) for s in asd["smiles"]]
    ac, ad, _ = featurize([m for m in am if m is not None])
    pa = final.predict_proba(tree_matrix(ac, ad, keep_f))[:, 1]
    names = [n for n, m in zip(asd["name"], am) if m is not None]
    print(f"Descriptive (not a gate; seen in E27): new model calls {int((pa >= 0.5).sum())}/{len(pa)} anti-seizure drugs BBB+; missed: {', '.join(n for n, p in zip(names, pa) if p < 0.5) or '-'}")
    if old is not None:
        po = old["model"].predict_proba(tree_matrix(ac, ad, old["keep"]))[:, 1]
        print(f"  old model: {int((po >= 0.5).sum())}/{len(po)}")

    gates = {"G1": cv_auc >= GATE_CV, "G2": auc_new >= GATE_V, "G3": g3, "G4": sens >= GATE_SENS}
    evaluated = {k: v for k, v in gates.items() if v is not None}
    accept = bool(all(evaluated.values()) and g3 is not None)
    print("\n== PRE-DECLARED VERDICT ==")
    print("gates: " + ", ".join(f"{k} {'PASS' if v else ('FAIL' if v is False else 'not evaluated')}" for k, v in gates.items()))
    print("ACCEPT: the new BBB model replaces the old one as the BBB predictor (counting it as a flag is a separate step, E43)." if accept
          else "NOT ACCEPTED: BBB stays shown-not-counted and the old model stays in place.")
    joblib.dump({"model": final, "keep": keep_f, "train_bits": (counts[allm] > 0).astype(np.uint8), "passed": accept, "cv_auc": cv_auc},
                PROJECT_DIR / "models" / "admet" / "BBB_b3db.joblib")
    if accept and a.install and not a.quick:
        shutil.copy(old_path, PROJECT_DIR / "models" / "admet" / "BBB_martins.joblib")
        shutil.copy(PROJECT_DIR / "models" / "admet" / "BBB_b3db.joblib", old_path)
        print("Installed: models/admet/BBB.joblib is now the B3DB model (old kept as BBB_martins.joblib).")
    (PROJECT_DIR / "reports" / "bbb_b3db.json").write_text(json.dumps({
        "n_v": int(in_v.sum()), "n_train": int(train.sum()), "cv_auc": cv_auc, "v_auc_new": auc_new, "v_auc_old": auc_old, "diff": diff,
        "sensitivity": sens, "specificity": spec, "gates": {k: v for k, v in gates.items()}, "accept": accept, "quick": a.quick}, indent=2), encoding="utf-8")
    print(f"Saved reports/bbb_b3db.json and models/admet/BBB_b3db.joblib [{(time.time() - t0) / 60:.1f} min]")


if __name__ == "__main__":
    main()
