"""
Score docking against the similarity baseline on exactly the same compounds (gates 2.2, 2.3, 2.8).

Reads  docking/results/<site>_scores.csv   (from dock_benchmark.py)
       reports/baseline_scores<tag>.csv    (from evaluate_baseline.py; tag must match the decoy set docked)
Docking score = -(best Vina affinity), so higher = more active-like.

Two negative sets are evaluated: generated decoys and real ChEMBL negatives. For each: AUC and EF with bootstrap CIs,
the same for the baseline, and the PAIRED bootstrap difference (docking - baseline).
  Gate 2.2: AUC >= 0.70 and EF1% >= 3 against the decoys.
  Gate 2.3 (amended before any docking): paired AUC difference vs baseline has a 95% CI above 0 on BOTH the
            decoy set and the real-negative set.
If only some folds were docked, the verdict is a PILOT verdict and says so.

Usage: python scripts/chembl_track/evaluate_docking.py --site pore_7CR2 [--decoys-tag _uncapped]
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))  # scripts/ (common, metrics, stats_utils, chem_utils)

import argparse
import json

import numpy as np
import pandas as pd

from common import DIRS, ensure_directories
from metrics import bootstrap_ci, enrichment_factor, paired_bootstrap_diff, permutation_p, roc_auc


def scenario(frame, name, n_boot):
    y = (frame["kind"] == "active").to_numpy()
    out = {"scenario": name, "n_actives": int(y.sum()), "n_negatives": int((~y).sum())}
    if y.sum() < 10 or (~y).sum() < 10:
        out["note"] = "fewer than 10 actives or negatives docked: not evaluated"
        return out
    d, b = frame["dock"].to_numpy(), frame["baseline"].to_numpy()
    for label, s in (("docking", d), ("baseline", b)):
        out[label] = {"auc": roc_auc(y, s), "auc_ci95": bootstrap_ci(y, s, roc_auc, n_boot),
                      "ef1": enrichment_factor(y, s, 0.01), "ef5": enrichment_factor(y, s, 0.05)}
    out["docking"]["auc_permutation_p"] = permutation_p(y, d, roc_auc, max(500, n_boot // 2))
    diff, ci, p_le0 = paired_bootstrap_diff(y, d, b, roc_auc, n_boot)
    out["auc_difference_docking_minus_baseline"] = {"value": diff, "ci95": ci, "fraction_resamples_le_0": p_le0}
    z = lambda v: (v - v.mean()) / (v.std() + 1e-9)  # noqa: E731
    out["info_consensus_auc"] = roc_auc(y, z(d) + z(b))
    out["docking_auc_per_fold"] = {int(f): roc_auc((p["kind"] == "active").to_numpy(), p["dock"].to_numpy()) for f, p in frame.groupby("fold")}
    out["baseline_auc_per_fold"] = {int(f): roc_auc((p["kind"] == "active").to_numpy(), p["baseline"].to_numpy()) for f, p in frame.groupby("fold")}
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--site", required=True)
    parser.add_argument("--decoys-tag", default="_uncapped")
    parser.add_argument("--n-boot", type=int, default=2000)
    args = parser.parse_args()

    ensure_directories()
    docked = pd.read_csv(DIRS["docking_results"] / f"{args.site}_scores.csv")
    n_failed = int((docked["status"] != "ok").sum())
    docked = docked[docked["status"] == "ok"]
    base = pd.read_csv(DIRS["reports"] / f"baseline_scores{args.decoys_tag}.csv")[["compound_id", "kind", "score"]].rename(columns={"score": "baseline"})
    frame = docked.merge(base, on=["compound_id", "kind"], how="inner")
    frame["dock"] = -frame["vina_score"]
    folds = [int(f) for f in sorted(frame["fold"].unique())]
    all_folds = [int(f) for f in sorted(pd.read_csv(DIRS["processed"] / "kv7_benchmark_compounds.csv")["fold"].unique())]
    pilot = len(folds) < len(all_folds)
    print(f"{len(frame)} docked compounds matched to baseline scores ({n_failed} failed dockings excluded); folds: {folds}"
          + ("  ** PILOT (subset of folds) **" if pilot else ""))

    is_active = frame["kind"] == "active"
    results = {
        "decoys": scenario(frame[is_active | (frame["kind"] == "decoy")], "actives vs decoys", args.n_boot),
        "real_negatives": scenario(frame[is_active | frame["kind"].str.startswith("real_negative")], "actives vs real ChEMBL negatives", args.n_boot),
        "pilot": pilot, "folds": [int(f) for f in folds]}

    for key in ("decoys", "real_negatives"):
        r = results[key]
        print(f"\n=== {r['scenario']} (actives {r['n_actives']}, negatives {r['n_negatives']}) ===")
        if "note" in r:
            print(" ", r["note"])
            continue
        for label in ("docking", "baseline"):
            m = r[label]
            print(f"  {label:<9} AUC {m['auc']:.3f} [{m['auc_ci95'][0]:.3f}, {m['auc_ci95'][1]:.3f}]   EF1% {m['ef1']:.1f}   EF5% {m['ef5']:.1f}")
        dd = r["auc_difference_docking_minus_baseline"]
        print(f"  paired AUC difference (docking - baseline): {dd['value']:+.3f}  95% CI [{dd['ci95'][0]:+.3f}, {dd['ci95'][1]:+.3f}]")
        print(f"  docking label-shuffle p = {r['docking']['auc_permutation_p']:.4f};  informational consensus AUC = {r['info_consensus_auc']:.3f}")
        print("  docking AUC per fold:", {k: round(v, 3) for k, v in r["docking_auc_per_fold"].items()})
        print("  baseline AUC per fold:", {k: round(v, 3) for k, v in r["baseline_auc_per_fold"].items()})

    tag = "PILOT " if pilot else ""
    d = results["decoys"]
    if "docking" in d:
        g22 = d["docking"]["auc"] >= 0.70 and d["docking"]["ef1"] >= 3
        print(f"\n{tag}Gate 2.2 (AUC >= 0.70 and EF1% >= 3 vs decoys): {'PASS' if g22 else 'FAIL'}  "
              f"(AUC {d['docking']['auc']:.3f}, EF1% {d['docking']['ef1']:.1f})")
    both = all("docking" in results[k] and results[k]["auc_difference_docking_minus_baseline"]["ci95"][0] > 0 for k in ("decoys", "real_negatives"))
    evaluated = all("docking" in results[k] for k in ("decoys", "real_negatives"))
    if evaluated:
        print(f"{tag}Gate 2.3 (docking beats baseline, paired CI above 0 on decoys AND real negatives): {'PASS' if both else 'FAIL'}")
    else:
        print("Gate 2.3 could not be evaluated yet (too few docked compounds in one of the sets).")
    out = DIRS["reports"] / f"docking_eval_{args.site}.json"
    out.write_text(json.dumps(results, indent=2, default=float), encoding="utf-8")
    print("Saved", out)


if __name__ == "__main__":
    main()