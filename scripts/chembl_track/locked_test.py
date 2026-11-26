#!/usr/bin/env python
"""
SINGLE-USE test of the two FROZEN candidates on the locked folds (0, 1, 2). Definitions are fixed in docs/experiment_log.md.

  M1 = G         logistic regression (C = 1) on  similarity, pore_favorable, ser303_feature, multipose_fraction, vsd_favorable
  M2 = L_ALL_DESC logistic regression (C = 1) on 15 two-dimensional descriptors (no docking, no similarity)
  A  = similarity-only baseline (not a candidate; recomputed every time)

Frozen protocol
  * Training data: dev folds 3 + 4 ONLY (actives and decoys). No tuning, no feature selection, fixed C = 1.
  * Test data: folds 0, 1, 2 (actives, decoys, real negatives). No refitting.
  * CLEAN similarity: for dev compounds, max Tanimoto (Morgan r2, 2048 bits) to the actives of the OTHER dev fold; for test
    compounds, to the actives of dev folds 3 + 4. (The similarity stored in the baseline file was computed against all other
    folds, so it contains labels from the locked folds; it is NOT used here.)
  * Pooling: within-fold rank normalisation. Intervals: cluster bootstrap (benchmark cluster_id).
  * Each candidate can be tested ONCE. M1 needs docking features for folds 0-2 (pore + voltage sensor), the SER303 feature from
    analyze_poses.py --unlock-test-folds, and the multi-pose feature; if any is missing it is reported as NOT TESTED and may be
    tested later. Saved predictions of an earlier run are reused for paired comparisons.

Pre-declared decision rules (evaluated and printed at the end)
  M2 validated as a ligand-based prioritiser  : AUC CI lower bound > 0.5 vs decoys AND vs real negatives
  M2 beats the similarity baseline            : paired AUC difference M2 - A has CI lower bound > 0 on decoys AND real negatives
  descriptor signal is library style          : M2 AUC vs real negatives <= 0.55 (then M2 is NOT validated whatever its decoy AUC)
  docking adds value                          : paired AUC difference M1 - M2 has CI lower bound > 0 on decoys (and M1 beats A)

Usage:
  python scripts/chembl_track/locked_test.py --confirm-single-use                       (all candidates whose features exist)
  python scripts/chembl_track/locked_test.py --confirm-single-use --candidates M2       (descriptor model only)
Feature files (comma-separate or repeat to combine dev and locked results):
  --pore-scores a.csv --pore-scores b.csv   --vsd-scores ...   --pose-file ...   --multipose-file ...
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))  # scripts/ (common, metrics, stats_utils, chem_utils)

import argparse
import datetime as dt
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator

from bias_checks import MULTIPOSE_CANDIDATES, REAL_NEG, auc_ci, descriptor_table, fold_ranks, load_table, make_model, paired_ci
from chem_utils import FROZEN_DESCRIPTORS  # moved to chem_utils.py (re-exported here)
from common import DIRS, ensure_directories
from metrics import enrichment_factor, roc_auc

RDLogger.DisableLog("rdApp.*")
warnings.filterwarnings("ignore", category=FutureWarning)

DEV, TEST = [3, 4], [0, 1, 2]
G_FEATURES = ["similarity", "pore_favorable", "ser303_feature", "multipose_fraction", "vsd_favorable"]
FEATURES = {"M1": G_FEATURES, "M2": FROZEN_DESCRIPTORS, "A": ["similarity"]}
SEED = 2026


def read_many(paths, reader):
    maps = {}
    for p in paths:
        for key, value in reader(Path(p)).items():
            maps[key] = value
    return maps


def dock_map(path):
    t = pd.read_csv(path)
    t = t[t["status"].astype(str).str.lower().eq("ok")].drop_duplicates("compound_id", keep="last")
    return dict(zip(t["compound_id"], -pd.to_numeric(t["vina_score"], errors="coerce")))


def pose_map(col):
    return lambda path: (lambda t: dict(zip(t["compound_id"], pd.to_numeric(t[col], errors="coerce"))))(pd.read_csv(path))


def multipose_map(path):
    t = pd.read_csv(path)
    col = next((c for c in MULTIPOSE_CANDIDATES if c in t.columns), None)
    if col is None:
        raise SystemExit(f"No multi-pose column in {path}: {list(t.columns)}")
    return dict(zip(t["compound_id"], pd.to_numeric(t[col], errors="coerce")))


def clean_similarity(df):
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fps = [gen.GetFingerprint(Chem.MolFromSmiles(s)) for s in df["smiles"]]
    actives = {f: [fps[i] for i in df.index[(df.group == "active") & (df.fold == f)]] for f in DEV}
    out = []
    for i, f in enumerate(df["fold"]):
        refs = actives[7 - f] if f in DEV else actives[3] + actives[4]
        out.append(max(DataStructs.BulkTanimotoSimilarity(fps[i], refs)))
    return np.array(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--confirm-single-use", action="store_true", help="required: acknowledges that each candidate can be tested once")
    parser.add_argument("--candidates", nargs="+", choices=["M1", "M2"], default=["M1", "M2"])
    parser.add_argument("--force-rerun", action="store_true", help="re-test a candidate that was already tested (logged as a post-hoc rerun)")
    parser.add_argument("--decoys-tag", default="_uncapped")
    parser.add_argument("--pore-scores", action="append"), parser.add_argument("--vsd-scores", action="append")
    parser.add_argument("--pose-file", action="append"), parser.add_argument("--multipose-file", action="append")
    parser.add_argument("--ser303-col", default="hit_S303")
    parser.add_argument("--n-boot", type=int, default=2000)
    args = parser.parse_args()
    if not args.confirm_single_use:
        print(__doc__)
        raise SystemExit("\nNothing was run. Add --confirm-single-use to test the frozen candidates on folds 0-2.")

    ensure_directories()
    R, results_dir = DIRS["reports"], DIRS["docking_results"]
    marker_path = R / "locked_test_done.json"
    done = json.loads(marker_path.read_text()) if marker_path.exists() else {}
    todo = [c for c in args.candidates if c not in done or args.force_rerun]
    skipped = [c for c in args.candidates if c not in todo]
    for c in skipped:
        print(f"{c} was already tested on {done[c]['when']}; refusing to test it again (use --force-rerun only for a logged post-hoc rerun).")
    if not todo:
        raise SystemExit("Nothing to test.")

    rng = np.random.default_rng(SEED)
    ns = argparse.Namespace(folds=DEV + TEST, decoys_tag=args.decoys_tag)
    df = load_table(ns)
    df = pd.concat([df, descriptor_table(df["smiles"], False)], axis=1)
    df["similarity"] = clean_similarity(df)

    pore = args.pore_scores or [str(next((p for p in (results_dir / "pore_7CR2_scores_backup.csv", results_dir / "pore_7CR2_scores.csv") if p.exists()), results_dir / "pore_7CR2_scores.csv"))]
    vsd = args.vsd_scores or [str(results_dir / "vsd_7CR1_scores.csv")]
    pose = args.pose_file or [str(R / "pose_analysis_pore_7CR2_compounds.csv")]
    multi = args.multipose_file or [str(R / "pore_7CR2_hbond_compounds_all.csv")]
    for name, paths, reader in (("pore_favorable", pore, dock_map), ("vsd_favorable", vsd, dock_map), ("ser303_feature", pose, pose_map(args.ser303_col)),
                                ("multipose_fraction", multi, multipose_map)):
        existing = [p for p in paths if Path(p).exists()]
        df[name] = df["compound_id"].map(read_many(existing, reader)) if existing else np.nan

    train = df[df.fold.isin(DEV) & df.group.isin(["active", "decoy"])]
    test = df[df.fold.isin(TEST)]
    print(f"Locked folds {TEST}: actives {int((test.group == 'active').sum())}, decoys {int((test.group == 'decoy').sum())}, "
          f"real negatives {int((test.group == 'real_negative').sum())}. Training (dev folds {DEV}): actives {int((train.group == 'active').sum())}, decoys {int((train.group == 'decoy').sum())}.")

    preds, not_tested = {"A": test["similarity"].copy()}, {}
    for cand in todo:
        feats = FEATURES[cand]
        cover = test[test.group.isin(["active", "decoy"])][feats].notna().all(axis=1).mean()
        train_ok = train[feats].notna().all(axis=1)
        if cover < 1.0 or train_ok.mean() < 1.0:
            missing = [f for f in feats if test[test.group.isin(["active", "decoy"])][f].isna().any() or train[f].isna().any()]
            not_tested[cand] = f"features incomplete (test coverage {cover:.0%}); missing or partial: {missing}"
            continue
        fitted = make_model().fit(train[feats], train["label"])
        ok = test[feats].notna().all(axis=1)
        s = pd.Series(np.nan, index=test.index)
        s.loc[test.index[ok]] = fitted.predict_proba(test.loc[ok, feats])[:, 1]
        preds[cand] = s
        s.rename(cand).to_frame().assign(compound_id=test.loc[s.index, "compound_id"]).to_csv(R / f"locked_test_predictions_{cand}.csv", index=False)
    for cand in ("M1", "M2"):  # earlier tested candidates, for paired comparisons
        f = R / f"locked_test_predictions_{cand}.csv"
        if cand not in preds and f.exists():
            old = pd.read_csv(f).set_index("compound_id")[cand]
            preds[cand] = test["compound_id"].map(old)
            preds[cand].index = test.index
    for cand, why in not_tested.items():
        print(f"{cand}: NOT TESTED ({why}). It can be tested later; nothing was recorded for it.")

    names = [n for n in ("A", "M1", "M2") if n in preds]
    results = {"folds": TEST, "tested_now": [c for c in todo if c in preds], "not_tested": not_tested, "scenarios": {}}
    for scenario, groups in (("decoys", ("active", "decoy")), ("real_negatives", ("active", "real_negative"))):
        in_scenario = test.index[test.group.isin(groups)]
        use, not_scored = [], {}
        for n in names:  # a model is used in a scenario only if it can score enough of both classes there
            ok = in_scenario.intersection(preds[n].dropna().index)
            n_act, n_neg = int(test.loc[ok, "label"].sum()), int((test.loc[ok, "label"] == 0).sum())
            if n_act >= 10 and n_neg >= 5:
                use.append(n)
            else:
                not_scored[n] = f"only {n_act} actives and {n_neg} negatives scorable"
        if "A" not in use:
            results["scenarios"][scenario] = {"models": {}, "paired": {}, "not_scored_here": not_scored, "use": []}
            continue
        usable = in_scenario
        for n in use:
            usable = usable.intersection(preds[n].dropna().index)
        ranks = {n: fold_ranks(test.loc[usable], preds[n].loc[usable], groups) for n in use}
        idx = ranks[use[0]].index
        y, clusters = test.loc[idx, "label"].to_numpy(), test.loc[idx, "cluster"].to_numpy()
        sc = {"n_actives": int(y.sum()), "n_negatives": int((y == 0).sum()), "models": {}, "paired": {}, "use": use, "not_scored_here": not_scored}
        for n in use:
            r = ranks[n].loc[idx].to_numpy()
            auc, ci, se = auc_ci(y, r, clusters, args.n_boot, rng)
            per_fold = {}
            for f in TEST:
                sel = idx[test.loc[idx, "fold"] == f]
                yy = test.loc[sel, "label"].to_numpy()
                per_fold[int(f)] = roc_auc(yy, ranks[n].loc[sel].to_numpy()) if 0 < yy.sum() < len(yy) else float("nan")
            sc["models"][n] = {"auc": auc, "ci95": ci, "se": se, "per_fold": per_fold, "ef1": enrichment_factor(y, r, 0.01), "ef5": enrichment_factor(y, r, 0.05)}
        for a_, b_ in (("M2", "A"), ("M1", "A"), ("M1", "M2")):
            if a_ in use and b_ in use:
                d, ci = paired_ci(y, ranks[a_].loc[idx].to_numpy(), ranks[b_].loc[idx].to_numpy(), clusters, args.n_boot, rng)
                sc["paired"][f"{a_} minus {b_}"] = {"diff": d, "ci95": ci}
        if scenario == "real_negatives":
            by_class = {}
            kinds = test.loc[idx, "kind"]
            for cls in REAL_NEG:
                sel = idx[(kinds == f"real_negative:{cls}") | (kinds == "active")]
                yy = test.loc[sel, "label"].to_numpy()
                if (yy == 0).sum() >= 3:
                    by_class[cls] = {"n_neg": int((yy == 0).sum()), **{n: roc_auc(yy, ranks[n].loc[sel].to_numpy()) for n in use}}
            sc["by_class"] = by_class
        results["scenarios"][scenario] = sc

    print("\n=== LOCKED-FOLD RESULTS (folds 0-2) ===")
    for scenario, sc in results["scenarios"].items():
        if not sc["models"]:
            print(f"\n{scenario}: nothing scorable.")
            continue
        print(f"\n{scenario}: actives {sc['n_actives']}, negatives {sc['n_negatives']}")
        for n, m in sc["models"].items():
            print(f"  {n}: AUC {m['auc']:.3f} [{m['ci95'][0]:.3f}, {m['ci95'][1]:.3f}]  per fold {({k: round(v, 3) for k, v in m['per_fold'].items()})}  EF1% {m['ef1']:.1f}  EF5% {m['ef5']:.1f}")
        for n, why in sc["not_scored_here"].items():
            print(f"  {n}: NOT SCORED in this scenario ({why})")
        for k, v in sc["paired"].items():
            print(f"  {k}: {v['diff']:+.3f} [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]")
        for cls, v in sc.get("by_class", {}).items():
            print(f"  vs {cls} (n={v['n_neg']}): " + ", ".join(f"{n} {v[n]:.3f}" for n in sc["use"]))

    dec, rn = results["scenarios"]["decoys"], results["scenarios"]["real_negatives"]
    verdicts = {}
    if "M2" in dec["models"]:
        low_d = dec["models"]["M2"]["ci95"][0]
        if "M2" in rn["models"]:
            m2_rn, low_r = rn["models"]["M2"]["auc"], rn["models"]["M2"]["ci95"][0]
            verdicts["M2 validated as a ligand-based prioritiser (CI lower bound > 0.5 on decoys AND real negatives)"] = bool(low_d > 0.5 and low_r > 0.5)
            verdicts["descriptor signal is library style (M2 real-negative AUC <= 0.55)"] = bool(m2_rn <= 0.55)
            pd_, pr_ = dec["paired"].get("M2 minus A"), rn["paired"].get("M2 minus A")
            verdicts["M2 beats the similarity baseline (decoys AND real negatives)"] = bool(pd_ and pr_ and pd_["ci95"][0] > 0 and pr_["ci95"][0] > 0)
        else:
            print("\nNo real-negative scoring possible for M2: validation and library-style verdicts cannot be given.")
    if "M1" in dec["models"] and "M2" in dec["models"]:
        d12, d1a = dec["paired"].get("M1 minus M2"), dec["paired"].get("M1 minus A")
        verdicts["docking adds value (M1 minus M2 CI above 0 on decoys, M1 beats A)"] = bool(d12 and d1a and d12["ci95"][0] > 0 and d1a["ci95"][0] > 0)
    print("\n=== PRE-DECLARED VERDICTS ===")
    for k, v in verdicts.items():
        print(f"  {k}: {'YES' if v else 'NO'}")
    if not verdicts:
        print("  (no verdict possible: no candidate could be tested)")
    results["verdicts"] = verdicts
    print("\nThis was the single locked-fold test for the candidates above. Do not refit or tune on folds 0-2; further modelling is post hoc and must be labelled as such.")

    stamp = dt.datetime.now().isoformat(timespec="seconds")
    for cand in results["tested_now"]:
        done[cand] = {"when": stamp, "forced_rerun": bool(args.force_rerun)}
    marker_path.write_text(json.dumps(done, indent=2))
    with open(R / "test_fold_access.log", "a", encoding="utf-8") as log:
        log.write(f"{stamp} folds {TEST} locked_test.py candidates {results['tested_now']} {' '.join(sys.argv)}\n")
    (R / "locked_test_results.json").write_text(json.dumps(results, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)), encoding="utf-8")
    print("Saved reports/locked_test_results.json")


if __name__ == "__main__":
    main()