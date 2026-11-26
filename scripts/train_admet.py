#!/usr/bin/env python
"""
Phase 3 steps 3.2 (BBB) and 3.6 (CYP): train one gradient-boosting model per task and check it against the PRE-DECLARED gate (E27).

For each task in data/admet/<TASK>.csv:
  1. standardise structures; drop duplicates (label disagreement -> drop); remove every compound that is a validation drug
     (26 anti-seizure drugs + 5 CYP panel inhibitors) so the later validation is not on training data;
  2. scaffold-grouped 5-fold cross-validation (no scaffold appears in two folds); pooled out-of-fold AUC and per-fold AUC;
  3. compare with the gate (BBB 0.85, CYP 0.80). A task below its gate is marked FAILED and predict_admet.py will not use it;
  4. fit on all rows and save models/admet/<TASK>.joblib (+ training bits for the similarity caution).
Model: HistGradientBoosting, learning rate 0.05, 15 leaves, 300 iterations, min_samples_leaf 20, class_weight balanced, seed 2026 (the C2 settings, no tuning).

Usage: python scripts/train_admet.py [--set core|safety|all] [--tasks BBB CYP2C19 PGP ...] [--asd data/reference/asd_reference.csv]
"""
from __future__ import annotations

import argparse
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

from admet_common import ALL_TASKS, CV_AUC_GATE, SAFETY_TASKS, TASKS, featurize, reference_keys, scaffold, std_mol, tree_matrix, connectivity_key
from common import PROJECT_DIR

SEED = 2026


def new_model():
    return HistGradientBoostingClassifier(learning_rate=0.05, max_leaf_nodes=15, max_iter=300, min_samples_leaf=20,
                                          class_weight="balanced", random_state=SEED)


def load_task(key, ref_keys):
    df = pd.read_csv(PROJECT_DIR / "data" / "admet" / f"{key}.csv")
    mols, rows = [], []
    for s, y in zip(df["smiles"], df["y"]):
        m = std_mol(s)
        if m is not None:
            mols.append(m)
            rows.append(y)
    keys = [connectivity_key(m) for m in mols]
    tab = pd.DataFrame({"key": keys, "y": rows})
    tab["i"] = np.arange(len(tab))
    conflict = tab.groupby("key")["y"].nunique()
    bad = set(conflict[conflict > 1].index)
    keep = (~tab["key"].isin(bad)) & (~tab["key"].isin(ref_keys)) & tab["key"].notna() & ~tab.duplicated("key")
    n_ref = int(tab["key"].isin(ref_keys).sum())
    idx = tab.loc[keep, "i"].to_numpy()
    print(f"{key}: {len(df)} rows -> {len(idx)} usable ({n_ref} validation drugs removed, {len(bad)} label conflicts dropped)")
    return [mols[i] for i in idx], tab.loc[keep, "y"].to_numpy().astype(int)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", choices=["core", "safety", "all"], default="core", help="core = BBB + CYP (E27), safety = P-gp, BCRP, hERG, DILI (E28)")
    ap.add_argument("--tasks", nargs="*", default=None)
    ap.add_argument("--asd", default=str(PROJECT_DIR / "data" / "reference" / "asd_reference.csv"))
    args = ap.parse_args()
    if args.tasks is None:
        args.tasks = {"core": list(TASKS), "safety": list(SAFETY_TASKS), "all": list(ALL_TASKS)}[args.set]
    bad = [t for t in args.tasks if t not in ALL_TASKS]
    if bad:
        raise SystemExit(f"Unknown task(s) {bad}; choose from {list(ALL_TASKS)}")
    (PROJECT_DIR / "models" / "admet").mkdir(parents=True, exist_ok=True)
    ref_keys = reference_keys(args.asd)
    summary = {}
    for key in args.tasks:
        mols, y = load_task(key, ref_keys)
        counts, desc, bits = featurize(mols)
        keep = np.where((counts > 0).sum(axis=0) >= 10)[0]
        X = tree_matrix(counts, desc, keep)
        scaf = pd.factorize(np.array([scaffold(m) for m in mols]))[0]
        oof, fold_auc = np.zeros(len(y)), []
        for tr, te in GroupKFold(n_splits=5).split(X, y, scaf):
            m = new_model().fit(X[tr], y[tr])
            oof[te] = m.predict_proba(X[te])[:, 1]
            fold_auc.append(roc_auc_score(y[te], oof[te]))
        auc = float(roc_auc_score(y, oof))
        ok = auc >= CV_AUC_GATE[key]
        print(f"  scaffold-grouped CV AUC {auc:.3f} (folds {np.round(fold_auc, 3).tolist()}) vs gate {CV_AUC_GATE[key]:.2f} -> {'PASS' if ok else 'FAILED'}")
        final = new_model().fit(X, y)
        joblib.dump({"model": final, "keep": keep, "train_bits": bits, "passed": ok, "cv_auc": auc}, PROJECT_DIR / "models" / "admet" / f"{key}.joblib")
        summary[key] = {"n": int(len(y)), "positive_share": float(y.mean()), "cv_auc": auc, "fold_auc": [float(a) for a in fold_auc],
                        "gate": CV_AUC_GATE[key], "passed": bool(ok)}
    (PROJECT_DIR / "reports").mkdir(exist_ok=True)
    sp = PROJECT_DIR / "reports" / "admet_train_summary.json"
    old = json.loads(sp.read_text(encoding="utf-8")) if sp.exists() else {}
    old.update(summary)
    sp.write_text(json.dumps(old, indent=2), encoding="utf-8")
    print("Saved reports/admet_train_summary.json. A FAILED task is reported as failed and not used as a filter.")


if __name__ == "__main__":
    main()
