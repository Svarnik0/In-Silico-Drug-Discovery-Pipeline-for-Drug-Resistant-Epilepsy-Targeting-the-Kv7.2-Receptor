#!/usr/bin/env python
"""
E43: train a safety filter on ONE data source and judge it on a DIFFERENT source (source-disjoint validation). Used for the filters that failed or were never validated:
P-gp SUBSTRATE status (PGPSUB), DILI (DILI2) and BCRP substrate status (BCRPSUB). Any task name works; the gates below are declared before the data are seen.

Inputs are plain CSV/TSV files with a SMILES column and a label column (you tell the script which, and which label values mean "positive"):
  python scripts/external_filter_check.py --task PGPSUB --train data/admet/pgp_levatic.csv --train-smiles SMILES --train-label Class --train-pos substrate,1
                                         --valid data/admet/pgp_other.csv --valid-smiles smiles --valid-label y --valid-pos 1

Rules (declared):
  - every compound is standardised; duplicates and label conflicts inside a file are dropped; panel drugs (reference_keys) are removed everywhere;
  - every validation compound that also appears in the training file (connectivity key) is removed from the VALIDATION set (the model never trains on what it is judged on);
  - usable only if the validation set has >= 100 compounds with >= 30 of each class, else NOT USABLE (no verdict);
  - G1 scaffold-grouped 5-fold pooled OOF AUC on the training file >= gate; G2 AUC on the validation file >= gate (gate: PGPSUB 0.80, DILI2 0.75, BCRPSUB 0.75, other tasks need --gate);
  - the validation AUC and its scaffold-group bootstrap 95 % interval are reported; a PASS needs G1 and G2 both, and the lower end of the interval is shown so a borderline pass is visible;
  - a PASS only lets the model be used as a SHOWN prediction; making it a counted flag is a separate declared step. A FAIL stays shown-not-counted or unused.
  - the saved model (models/admet/<TASK>.joblib) is fit on training + validation data only AFTER the verdict, and carries passed=True/False. Nothing is tuned.
Common failure to expect: public substrate/DILI sets are small and noisy; a model that passes CV but fails the other source is the normal result, and it is reported as FAIL.
"""
from __future__ import annotations

import argparse
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

from admet_common import connectivity_key, featurize, reference_keys, scaffold, std_mol, tree_matrix
from common import PROJECT_DIR
from train_admet import new_model

GATES = {"PGPSUB": 0.80, "DILI2": 0.75, "BCRPSUB": 0.75}
MIN_N, MIN_CLASS = 100, 30
SEED = 2026


def load(path, smiles_col, label_col, pos_values, ref_keys, sep=None):
    df = pd.read_csv(path, sep=sep, engine="python") if sep is None else pd.read_csv(path, sep=sep)
    pos = {v.strip().lower() for v in pos_values.split(",")}
    mols, rows = [], []
    for s, lab in zip(df[smiles_col], df[label_col]):
        m = std_mol(s) if isinstance(s, str) else None
        if m is not None:
            mols.append(m)
            rows.append(int(str(lab).strip().lower() in pos))
    tab = pd.DataFrame({"y": rows})
    tab["key"] = [connectivity_key(m) for m in mols]
    tab["i"] = np.arange(len(tab))
    bad = set(tab.groupby("key")["y"].nunique().loc[lambda s: s > 1].index)
    keep = tab["key"].notna() & ~tab["key"].isin(bad) & ~tab["key"].isin(ref_keys) & ~tab.duplicated("key")
    print(f"  {path}: {len(df)} rows -> {int(keep.sum())} usable ({len(bad)} label conflicts dropped); positives {int(tab.loc[keep, 'y'].sum())}")
    idx = tab.loc[keep, "i"].to_numpy()
    return [mols[i] for i in idx], tab.loc[keep, "y"].to_numpy(), tab.loc[keep, "key"].to_numpy()


def boot_ci(y, p, groups, n_boot, rng):
    ug = np.unique(groups)
    idx = {g: np.where(groups == g)[0] for g in ug}
    out = []
    for _ in range(n_boot):
        ii = np.concatenate([idx[g] for g in rng.choice(ug, size=len(ug), replace=True)])
        if y[ii].min() != y[ii].max():
            out.append(roc_auc_score(y[ii], p[ii]))
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", required=True)
    ap.add_argument("--train", required=True)
    ap.add_argument("--train-smiles", default="smiles")
    ap.add_argument("--train-label", default="y")
    ap.add_argument("--train-pos", default="1")
    ap.add_argument("--train-sep", default=None)
    ap.add_argument("--valid", required=True)
    ap.add_argument("--valid-smiles", default="smiles")
    ap.add_argument("--valid-label", default="y")
    ap.add_argument("--valid-pos", default="1")
    ap.add_argument("--valid-sep", default=None)
    ap.add_argument("--gate", type=float, default=None)
    ap.add_argument("--same-source", action="store_true", help="the two files come from the SAME source (e.g. the original train/validation split of one paper): weaker evidence, labelled as such, never enough to count a flag")
    ap.add_argument("--asd", default=str(PROJECT_DIR / "data" / "reference" / "asd_reference.csv"))
    ap.add_argument("--n-boot", type=int, default=1000)
    a = ap.parse_args()
    gate = a.gate if a.gate is not None else GATES.get(a.task)
    if gate is None:
        raise SystemExit(f"No declared gate for task {a.task}: pass --gate (declare it in the log first)")
    ref_keys = reference_keys(a.asd)
    print(f"Task {a.task}, gate {gate}")
    mt, yt, kt = load(a.train, a.train_smiles, a.train_label, a.train_pos, ref_keys, a.train_sep)
    mv, yv, kv = load(a.valid, a.valid_smiles, a.valid_label, a.valid_pos, ref_keys, a.valid_sep)
    overlap = np.isin(kv, kt)
    mv, yv = [m for m, o in zip(mv, overlap) if not o], yv[~overlap]
    print(f"  validation after removing {int(overlap.sum())} compounds also in the training file: {len(yv)} ({int(yv.sum())} positive, {int((1 - yv).sum())} negative)")
    if len(yv) < MIN_N or yv.sum() < MIN_CLASS or (1 - yv).sum() < MIN_CLASS:
        raise SystemExit("Validation set NOT USABLE under the declared minimums (>=100 compounds, >=30 per class): no verdict.")

    ct, dt, bt = featurize(mt)
    cv_, dv_, bv_ = featurize(mv)
    keep = np.where((ct > 0).sum(axis=0) >= 10)[0]
    Xt, Xv = tree_matrix(ct, dt, keep), tree_matrix(cv_, dv_, keep)
    st = pd.factorize(np.array([scaffold(m) or f"acyclic_{i}" for i, m in enumerate(mt)]))[0]
    sv = np.array([scaffold(m) or f"acyclic_{i}" for i, m in enumerate(mv)])
    oof, folds = np.zeros(len(yt)), []
    for tr, te in GroupKFold(n_splits=5).split(Xt, yt, st):
        oof[te] = new_model().fit(Xt[tr], yt[tr]).predict_proba(Xt[te])[:, 1]
        folds.append(roc_auc_score(yt[te], oof[te]))
    cv = float(roc_auc_score(yt, oof))
    model = new_model().fit(Xt, yt)
    pv = model.predict_proba(Xv)[:, 1]
    auc = float(roc_auc_score(yv, pv))
    lo, hi = boot_ci(yv, pv, sv, a.n_boot, np.random.default_rng(SEED))
    g1, g2 = cv >= gate, auc >= gate
    print(f"G1 scaffold-grouped CV AUC on the training source {cv:.3f} (folds {np.round(folds, 3).tolist()}) vs {gate} -> {'PASS' if g1 else 'FAIL'}")
    print(f"G2 AUC on the OTHER source {auc:.3f} [{lo:.3f}, {hi:.3f}] vs {gate} -> {'PASS' if g2 else 'FAIL'}"
          + ("  (borderline: interval includes the gate)" if g2 and lo < gate else ""))
    passed = bool(g1 and g2)
    print("\n== PRE-DECLARED VERDICT ==")
    if passed and a.same_source:
        print(f"{a.task}: SAME-SOURCE PASS - weaker evidence (one source, one chemistry domain); shown only, NOT enough to count as a flag.")
    else:
      print(f"{a.task}: " + ("PASS - usable as a SHOWN prediction; counting it as a flag is a separate declared step." if passed
                           else "FAIL - not used as a filter (stays shown-not-counted or unused)."))
    allm = mt + mv
    ya = np.concatenate([yt, yv])
    ca, da, ba = featurize(allm)
    keep_f = np.where((ca > 0).sum(axis=0) >= 10)[0]
    final = new_model().fit(tree_matrix(ca, da, keep_f), ya)
    (PROJECT_DIR / "models" / "admet").mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": final, "keep": keep_f, "train_bits": ba, "passed": passed, "cv_auc": cv}, PROJECT_DIR / "models" / "admet" / f"{a.task}.joblib")
    (PROJECT_DIR / "reports").mkdir(exist_ok=True)
    (PROJECT_DIR / "reports" / f"external_filter_{a.task}.json").write_text(json.dumps({
        "task": a.task, "gate": gate, "n_train": int(len(yt)), "n_valid": int(len(yv)), "cv_auc": cv, "valid_auc": auc, "valid_ci": [lo, hi], "passed": passed}, indent=2), encoding="utf-8")
    print(f"Saved models/admet/{a.task}.joblib (passed={passed}) and reports/external_filter_{a.task}.json")


if __name__ == "__main__":
    main()
