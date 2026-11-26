"""
Gates 2.3 / 2.6 / 2.8 groundwork: the similarity baseline docking has to beat, a leakage report, and uncertainty.

Baseline: for each cluster-based fold k, score every test compound by its MAXIMUM Tanimoto similarity (Morgan r2,
2048 bits) to the potent actives in the OTHER folds. No docking, no learning. Scores from all folds are pooled.

Evaluations
  A. potent actives vs property-matched decoys            (the main benchmark, gate 2.2/2.3)
  B. potent actives vs real negatives from ChEMBL         (opener_weak, opener_inactive, blocker; small but harder)
Reported with bootstrap 95% CIs (stratified) and a label-shuffle p-value (gate 2.8).
Leakage (gate 2.6): per fold, how similar test actives are to training actives (median, 90th percentile,
fraction >= 0.7). If more than 10% of test actives reach 0.7, tighten the clustering cutoff.
Sanity flags: baseline AUC > 0.85 on decoys means the decoys are too easy (chemistry-style bias).

Outputs: reports/baseline_scores.csv (reuse the layout for docking scores), reports/baseline_metrics.json
Usage: python scripts/chembl_track/evaluate_baseline.py [--n-boot 2000] [--decoys-tag _uncapped]
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))  # scripts/ (common, metrics, stats_utils, chem_utils)

import argparse
import json

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator

from common import DIRS, ensure_directories
from metrics import bootstrap_ci, enrichment_factor, permutation_p, roc_auc

RDLogger.DisableLog("rdApp.*")
REAL_NEGATIVE_CLASSES = ["opener_weak", "opener_inactive", "blocker"]


def evaluate(frame, label, n_boot):
    y = (frame["kind"] == "active").to_numpy()
    s = frame["score"].to_numpy()
    out = {"scenario": label, "n_actives": int(y.sum()), "n_negatives": int((~y).sum())}
    if y.sum() < 3 or (~y).sum() < 3:
        out["note"] = "too few compounds to evaluate"
        return out
    out["auc"] = roc_auc(y, s)
    out["auc_ci95"] = bootstrap_ci(y, s, roc_auc, n_boot)
    out["auc_permutation_p"] = permutation_p(y, s, roc_auc, max(500, n_boot // 2))
    for fraction, name in ((0.01, "ef1"), (0.05, "ef5")):
        out[name] = enrichment_factor(y, s, fraction)
        out[f"{name}_ci95"] = bootstrap_ci(y, s, lambda a, b, f=fraction: enrichment_factor(a, b, f), n_boot)
    per_fold = {}
    for fold, part in frame.groupby("fold"):
        yy = (part["kind"] == "active").to_numpy()
        per_fold[int(fold)] = roc_auc(yy, part["score"].to_numpy())
    out["auc_per_fold"] = per_fold
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--decoys-tag", default="", help="use kv7_decoys<tag>.csv and write outputs with the same tag")
    args = parser.parse_args()

    ensure_directories()
    bench = pd.read_csv(DIRS["processed"] / "kv7_benchmark_compounds.csv")
    decoys = pd.read_csv(DIRS["processed"] / f"kv7_decoys{args.decoys_tag}.csv")
    fpgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    cache = {}

    def fingerprint(smiles):
        if smiles not in cache:
            cache[smiles] = fpgen.GetFingerprint(Chem.MolFromSmiles(smiles))
        return cache[smiles]

    actives = bench[bench["class"] == "opener_potent"]
    negatives = bench[bench["class"].isin(REAL_NEGATIVE_CLASSES)]
    rows, leakage = [], []
    for fold in sorted(actives["fold"].unique()):
        train_fps = [fingerprint(s) for s in actives.loc[actives["fold"] != fold, "smiles"]]

        def best(smiles):
            return max(DataStructs.BulkTanimotoSimilarity(fingerprint(smiles), train_fps))

        sims = []
        for _, r in actives[actives["fold"] == fold].iterrows():
            score = best(r["smiles"])
            sims.append(score)
            rows.append({"compound_id": r["inchikey"], "kind": "active", "fold": int(fold), "score": score})
        for _, r in decoys[decoys["fold"] == fold].iterrows():
            rows.append({"compound_id": r["decoy_id"], "kind": "decoy", "fold": int(fold), "score": best(r["smiles"])})
        for _, r in negatives[negatives["fold"] == fold].iterrows():
            rows.append({"compound_id": r["inchikey"], "kind": f"real_negative:{r['class']}", "fold": int(fold), "score": best(r["smiles"])})
        sims = np.array(sims)
        leakage.append({"fold": int(fold), "n_test_actives": len(sims), "median_max_sim": float(np.median(sims)),
                        "p90_max_sim": float(np.percentile(sims, 90)), "fraction_ge_0.7": float((sims >= 0.7).mean())})

    scores = pd.DataFrame(rows)
    scores.to_csv(DIRS["reports"] / f"baseline_scores{args.decoys_tag}.csv", index=False)
    is_active = scores["kind"] == "active"
    results = {
        "vs_decoys": evaluate(scores[is_active | (scores["kind"] == "decoy")], "actives vs decoys", args.n_boot),
        "vs_real_negatives": evaluate(scores[is_active | scores["kind"].str.startswith("real_negative")], "actives vs real ChEMBL negatives", args.n_boot),
        "leakage_per_fold": leakage,
    }
    all_sims = scores.loc[is_active, "score"].to_numpy()
    results["leakage_overall"] = {"median_max_sim": float(np.median(all_sims)), "p90_max_sim": float(np.percentile(all_sims, 90)),
                                  "fraction_ge_0.7": float((all_sims >= 0.7).mean())}
    results["gate_2_6_leakage"] = "PASS" if results["leakage_overall"]["fraction_ge_0.7"] <= 0.10 else "WARN: tighten clustering cutoff"

    print("\n=== Similarity baseline (max Tanimoto to training actives, cluster-based CV) ===")
    for key in ("vs_decoys", "vs_real_negatives"):
        r = results[key]
        if "auc" not in r:
            print(f"{r['scenario']}: {r.get('note')}")
            continue
        print(f"\n{r['scenario']}  (actives {r['n_actives']}, negatives {r['n_negatives']})")
        print(f"  ROC-AUC {r['auc']:.3f}  95% CI [{r['auc_ci95'][0]:.3f}, {r['auc_ci95'][1]:.3f}]  permutation p = {r['auc_permutation_p']:.4f}")
        print(f"  EF1% {r['ef1']:.1f} [{r['ef1_ci95'][0]:.1f}, {r['ef1_ci95'][1]:.1f}]   EF5% {r['ef5']:.1f} [{r['ef5_ci95'][0]:.1f}, {r['ef5_ci95'][1]:.1f}]")
        print("  AUC per fold:", {k: round(v, 3) for k, v in r["auc_per_fold"].items()})
    print("\n=== Leakage (similarity of test actives to training actives) ===")
    print(pd.DataFrame(leakage).round(3).to_string(index=False))
    print("overall:", {k: round(v, 3) for k, v in results["leakage_overall"].items()}, "->", results["gate_2_6_leakage"])
    decoy_auc = results["vs_decoys"].get("auc")
    if decoy_auc is not None and decoy_auc > 0.85:
        print("\nWARNING: the trivial baseline already scores AUC > 0.85 against decoys. The decoys are probably too easy "
              "(they differ from ChEMBL openers in chemistry style), so beating this bar would prove little.")
    (DIRS["reports"] / f"baseline_metrics{args.decoys_tag}.json").write_text(json.dumps(results, indent=2, default=float), encoding="utf-8")
    print(f"\nSaved reports/baseline_scores{args.decoys_tag}.csv and baseline_metrics{args.decoys_tag}.json")


if __name__ == "__main__":
    main()