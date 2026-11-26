#!/usr/bin/env python
"""
E34: a model for 'cross-active' HTS positives, i.e. flux-confirmed KCNQ2 hits that were ALSO active in a potentiator-mode thallium-flux assay on another
channel (AID 1511, hERG 'protect from block'). Primary label = AID 1511; AID 2648 (KCNQ1 potentiators) and the union are reported only. Declared in the log (E34) first.

What it does
  1. Downloads (cached in data/processed/hts_cross_labels.csv) the AID 1511 and AID 2648 active lists for all HTS compounds.
  2. On the 476 dev positives: 5-fold scaffold-cluster out-of-fold AUC of a small gradient-boosting model that predicts cross-activity from structure,
     against a one-feature baseline (thiocarbonyl present). GATE: pooled rank AUC >= 0.70 with CI lower bound > 0.5 and >= 30 per class.
  3. If the gate is passed: fits the final model on all 793 positives (dev + locked, training use only), saves models/cross_activity.joblib and the threshold.
  4. Annotates reports/shortlist.csv and reports/shortlist_new.csv (whichever exist) into reports/<name>_xact.csv: the real 1511/2648 result for compounds that are
     in the HTS, and cross_p / cross_flag (shown, not counted) from the model. If the gate fails only the real results are added.
Needs transfer_chembl_test.py in the same folder (it reuses its feature helpers).
Usage: python scripts/cross_activity_model.py [--workers 4] [--n-boot 2000]
"""
from __future__ import annotations

import argparse
import json

import joblib
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedGroupKFold

from common import DIRS, PROJECT_DIR, ensure_directories, make_session
from download_pubchem_hts import cid_list
from metrics import roc_auc
from stats_utils import auc_ci, paired_ci
from train_hts_models import compute_features
from transfer_chembl_test import dev_features, fold_rank, matrix

RDLogger.DisableLog("rdApp.*")
SEED, AUC_GATE, MIN_PER_CLASS = 2026, 0.70, 30
AIDS = {1511: "act_1511", 2648: "act_2648"}
THIO = Chem.MolFromSmarts("[#6]=[SX1]")
PARAMS = dict(learning_rate=0.05, max_leaf_nodes=8, max_iter=150, min_samples_leaf=10, class_weight="balanced", random_state=SEED)


def get_labels(sp):
    path = DIRS["processed"] / "hts_cross_labels.csv"
    if path.exists():
        return pd.read_csv(path)
    session = make_session("kcnq2-pipeline/1.0")
    out = pd.DataFrame({"cid": sp["cid"].astype(int)})
    for aid, col in AIDS.items():
        out[col] = np.isin(out["cid"].to_numpy(), list(set(cid_list(session, aid, "active"))))
        print(f"  AID {aid}: {int(out[col].sum())} of {len(out)} HTS compounds active")
    out.to_csv(path, index=False)
    return out


def thio_flag(smiles):
    return np.array([bool(m is not None and m.HasSubstructMatch(THIO)) for m in (Chem.MolFromSmiles(s) for s in smiles)], dtype=float)


def oof_scores(X, y, folds):
    s = np.zeros(len(y))
    for f in np.unique(folds):
        te = folds == f
        s[te] = HistGradientBoostingClassifier(**PARAMS).fit(X[~te], y[~te]).predict_proba(X[te])[:, 1]
    return s


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--n-boot", type=int, default=2000)
    a = ap.parse_args()
    ensure_directories()
    P, R = DIRS["processed"], DIRS["reports"]
    rng = np.random.default_rng(SEED)
    sp = pd.read_csv(P / "hts_split.csv")
    lab = get_labels(sp)
    sp = sp.assign(cid=sp["cid"].astype(int)).merge(lab, on="cid", how="left")
    dev = sp[sp["split"] == "dev"].reset_index(drop=True)
    counts, desc = dev_features(dev, a.workers)
    keep = np.where((counts > 0).sum(axis=0) >= 10)[0]
    X_all = matrix(counts, desc, keep)
    pos = np.where(dev["label"].to_numpy() == 1)[0]
    Xp, dp = X_all[pos], dev.iloc[pos].reset_index(drop=True)
    y1, y2 = dp["act_1511"].to_numpy().astype(int), dp["act_2648"].to_numpy().astype(int)
    print(f"Dev positives {len(dp)}: AID 1511 active {int(y1.sum())}, AID 2648 active {int(y2.sum())}, both {int((y1 & y2).sum())}, either {int((y1 | y2).sum())}")
    thio = thio_flag(dp["smiles_std"])
    clusters = dp["cluster"].to_numpy()
    folds = np.zeros(len(dp), int)
    for f, (_, te) in enumerate(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED).split(Xp, y1, clusters), 1):
        folds[te] = f

    s1 = oof_scores(Xp, y1, folds)
    r1, rt = fold_rank(s1, folds), fold_rank(thio, folds)
    auc, (lo, hi), _ = auc_ci(y1, r1, clusters, a.n_boot, rng)
    auc_t, (lo_t, hi_t), _ = auc_ci(y1, rt, clusters, a.n_boot, rng)
    d, (dlo, dhi) = paired_ci(y1, r1, rt, clusters, a.n_boot, rng)
    print(f"\nPRIMARY label AID 1511: model OOF AUC {auc:.3f} [{lo:.3f}, {hi:.3f}]; thiocarbonyl-only baseline {auc_t:.3f} [{lo_t:.3f}, {hi_t:.3f}]; model - baseline {d:+.3f} [{dlo:+.3f}, {dhi:+.3f}]")
    ns = thio == 0  # descriptive addition: where the thiocarbonyl baseline is constant (no thiocarbonyl), does the model still separate cross-active compounds?
    if ns.sum() >= 30 and 0 < y1[ns].sum() < ns.sum():
        a_ns, (l_ns, h_ns), _ = auc_ci(y1[ns], r1[ns], clusters[ns], a.n_boot, rng)
        print(f"  descriptive: among the {int(ns.sum())} positives WITHOUT a thiocarbonyl ({int(y1[ns].sum())} cross-active) model OOF AUC {a_ns:.3f} [{l_ns:.3f}, {h_ns:.3f}]")
    for name, y in (("AID 2648", y2), ("either", (y1 | y2).astype(int))):
        s = oof_scores(Xp, y, folds)
        print(f"  reported only, label {name}: model OOF AUC {roc_auc(y, fold_rank(s, folds)):.3f}; thiocarbonyl baseline {roc_auc(y, rt):.3f}")
    n1, n0 = int(y1.sum()), int((1 - y1).sum())
    gate = bool(auc >= AUC_GATE and lo > 0.5 and min(n1, n0) >= MIN_PER_CLASS)
    beats = bool(dlo > 0)
    print(f"\n== GATE (declared in E34): AUC >= {AUC_GATE}, CI lower bound > 0.5, >= {MIN_PER_CLASS} per class: {'PASSED' if gate else 'FAILED'} ==")
    print(f"Model beats the one-feature thiocarbonyl baseline (CI of the difference above 0): {'YES' if beats else 'NO'}" +
          ("" if beats else "  -> the simple thiocarbonyl flag does about as well; the model adds nothing to it."))

    # Youden threshold on raw OOF scores
    order = np.sort(np.unique(s1))
    best = max(order, key=lambda t: ((s1 >= t) & (y1 == 1)).sum() / max(n1, 1) - ((s1 >= t) & (y1 == 0)).sum() / max(n0, 1))
    sens, spec = ((s1 >= best) & (y1 == 1)).sum() / n1, ((s1 < best) & (y1 == 0)).sum() / n0
    print(f"Youden threshold on OOF scores: {best:.3f} (sensitivity {sens:.2f}, specificity {spec:.2f})")

    model = None
    if gate:
        allpos = sp[sp["label"] == 1].reset_index(drop=True)
        c_all, d_all = compute_features(list(allpos["smiles_std"]), a.workers)
        model = HistGradientBoostingClassifier(**PARAMS).fit(matrix(c_all, d_all, keep), allpos["act_1511"].to_numpy().astype(int))
        (PROJECT_DIR / "models").mkdir(exist_ok=True)
        joblib.dump({"model": model, "keep": keep, "threshold": float(best), "oof_auc": float(auc), "n_train": int(len(allpos))}, PROJECT_DIR / "models" / "cross_activity.joblib")
        print(f"Final model fitted on {len(allpos)} positives (dev + locked, training use only); saved models/cross_activity.joblib")
    else:
        print("No model saved. The real 1511/2648 results are still added to the shortlist files below.")

    # ---- annotate shortlists ----
    by_cid = sp.drop_duplicates("cid").set_index("cid")
    by_smi = sp.drop_duplicates("smiles_std").set_index("smiles_std")
    for name in ("shortlist", "shortlist_new"):
        f = R / f"{name}.csv"
        if not f.exists():
            continue
        t = pd.read_csv(f)
        scol = "smiles_std" if "smiles_std" in t else "smiles"
        def lookup(r):
            """HTS row for a shortlist compound: by numeric cid if it has one (vendor ids such as Z123 are not HTS cids), else by exact smiles; None if not in the HTS."""
            try:
                c = int(float(r["cid"])) if "cid" in t and pd.notna(r["cid"]) else None
            except (TypeError, ValueError):
                c = None
            if c is not None and c in by_cid.index:
                return by_cid.loc[c]
            return by_smi.loc[r[scol]] if r[scol] in by_smi.index else None

        rows = [lookup(r) for _, r in t.iterrows()]
        for col in AIDS.values():
            t[col] = [np.nan if row is None else float(row[col]) for row in rows]
        if model is not None:
            ok = np.array([Chem.MolFromSmiles(s) is not None for s in t[scol]])
            c, d_ = compute_features(list(t.loc[ok, scol]), a.workers)
            t["cross_p"] = np.nan
            t.loc[ok, "cross_p"] = model.predict_proba(matrix(c, d_, keep))[:, 1]
            t["cross_flag"] = t["cross_p"] >= best
        t.to_csv(R / f"{name}_xact.csv", index=False)
        known = t["act_1511"].notna()
        msg = f"{name}: {len(t)} compounds; in the HTS {int(known.sum())}, of which active in 1511: {int((t['act_1511'] == 1).sum())}, in 2648: {int((t['act_2648'] == 1).sum())}"
        if model is not None:
            msg += f"; cross_flag on {int(t['cross_flag'].sum())}"
        print(msg + f"  -> reports/{name}_xact.csv")
    (R / "cross_activity_model.json").write_text(json.dumps({"auc": float(auc), "ci": [float(lo), float(hi)], "baseline_auc": float(auc_t), "gate": gate,
                                                             "beats_baseline": beats, "threshold": float(best), "n_pos": n1, "n_neg": n0}, indent=2))
    print("Saved reports/cross_activity_model.json")


if __name__ == "__main__":
    main()