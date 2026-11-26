#!/usr/bin/env python
"""
DIAGNOSTIC ONLY: why does the similarity baseline A score 0.93 on folds 0-2 but 0.66 on folds 3-4?
Uses all five folds to explain a measurement, never to choose features or models (that would contaminate anything you report).

For every fold f it computes the baseline AUC (actives vs decoys, and vs real negatives) under these reference definitions:
  all_other   reference = actives of the other four folds (what evaluate_baseline.py / the stored similarity used)
  clean       reference = actives of folds 3+4 for test folds; the other dev fold for dev folds (what locked_test.py used)
  matched_n   reference = a random sample of N actives from the other folds, N = size of the smallest reference pool (repeated)
Also: median and 90th percentile of the max-similarity of actives and of decoys per fold, and the share of decoys above 0.35.

Reading it:
  * AUC large under all_other/clean but small under matched_n -> the jump is reference-pool size.
  * Folds differ even under matched_n -> the folds themselves differ (decoy construction or chemotype mix per fold).
  * Decoys with a very low max-similarity in some folds -> decoy sets are easier there.
Usage: python scripts/chembl_track/diagnose_baseline.py
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))  # scripts/ (common, metrics, stats_utils, chem_utils)
import argparse, datetime as dt, sys
import numpy as np, pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from bias_checks import load_table
from common import DIRS, ensure_directories
from metrics import roc_auc

RDLogger.DisableLog("rdApp.*")
FOLDS = [0, 1, 2, 3, 4]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--decoys-tag", default="_uncapped")
    ap.add_argument("--repeats", type=int, default=20)
    args = ap.parse_args()
    ensure_directories()
    df = load_table(argparse.Namespace(folds=FOLDS, decoys_tag=args.decoys_tag))
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fps = [gen.GetFingerprint(Chem.MolFromSmiles(s)) for s in df["smiles"]]
    act_idx = {f: list(df.index[(df.group == "active") & (df.fold == f)]) for f in FOLDS}

    def maxsim(rows, ref):
        return np.array([max(DataStructs.BulkTanimotoSimilarity(fps[i], [fps[j] for j in ref])) for i in rows])

    def auc(rows, sim, negs):
        sel = df.loc[rows]
        keep = sel.group.isin(["active", negs]).to_numpy()
        y = (sel.group[keep] == "active").to_numpy()
        return roc_auc(y, sim[keep]) if 0 < y.sum() < len(y) else np.nan

    n_min = min(len(sum((act_idx[g] for g in FOLDS if g != f), [])) for f in FOLDS)
    n_min = min(n_min, 48)
    rng = np.random.default_rng(0)
    out = []
    for f in FOLDS:
        rows = list(df.index[df.fold == f])
        other = sum((act_idx[g] for g in FOLDS if g != f), [])
        clean_ref = act_idx[3] + act_idx[4] if f in (0, 1, 2) else act_idx[7 - f]
        s_all, s_clean = maxsim(rows, other), maxsim(rows, clean_ref)
        s_match = [maxsim(rows, list(rng.choice(other, n_min, replace=False))) for _ in range(args.repeats)]
        grp = df.loc[rows, "group"].to_numpy()
        row = {"fold": f, "n_ref_all_other": len(other), "n_ref_clean": len(clean_ref), "n_ref_matched": n_min}
        for name, sims in (("all_other", [s_all]), ("clean", [s_clean]), ("matched_n", s_match)):
            row[f"auc_decoy_{name}"] = np.mean([auc(rows, s, "decoy") for s in sims])
            row[f"auc_realneg_{name}"] = np.nanmean([auc(rows, s, "real_negative") for s in sims])
        for g in ("active", "decoy"):
            v = s_all[grp == g]
            row[f"{g}_maxsim_median"], row[f"{g}_maxsim_p90"] = float(np.median(v)), float(np.percentile(v, 90))
        row["decoy_share_above_0.35"] = float((s_all[grp == "decoy"] > 0.35).mean())
        out.append(row)
    res = pd.DataFrame(out).round(3)
    pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30)
    print(res.T.to_string(header=[f"fold {f}" for f in res.fold]))
    res.to_csv(DIRS["reports"] / "baseline_diagnosis.csv", index=False)
    with open(DIRS["reports"] / "test_fold_access.log", "a", encoding="utf-8") as log:
        log.write(f"{dt.datetime.now().isoformat(timespec='seconds')} folds {FOLDS} diagnose_baseline.py (diagnostic only)\n")
    print("\nSaved reports/baseline_diagnosis.csv. Diagnostic only: do not pick features or models from this.")

if __name__ == "__main__":
    main()
