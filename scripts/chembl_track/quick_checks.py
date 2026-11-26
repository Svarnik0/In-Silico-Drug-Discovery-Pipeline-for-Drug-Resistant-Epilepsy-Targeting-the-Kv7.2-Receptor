"""
Two quick diagnostics on the docking scores you already have (no new docking).

1. Native-ligand check: what share of decoys (and actives) score BETTER than the redocked retigabine?
   If most decoys outscore the ligand the pocket was built around, Vina is rewarding something other than
   complementarity to this pocket (typically size / hydrophobic surface).
2. Size check: how strongly do Vina scores track heavy-atom count among decoys and among actives?

Uses the project paths, so it works from any working directory (PyCharm run button, scripts folder, project root).
Usage: python scripts/chembl_track/quick_checks.py [--scores-file pore_7CR2_scores.csv] [--site pore_7CR2]
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))  # scripts/ (common, metrics, stats_utils, chem_utils)

import argparse

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from scipy.stats import spearmanr

from common import DIRS

RDLogger.DisableLog("rdApp.*")


def heavy_atoms(smiles):
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    return mol.GetNumHeavyAtoms() if mol else np.nan


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--site", default="pore_7CR2")
    parser.add_argument("--scores-file", default="pore_7CR2_scores.csv")
    parser.add_argument("--decoys-tag", default="_uncapped")
    parser.add_argument("--ligand", default="retigabine")
    args = parser.parse_args()

    scores = pd.read_csv(DIRS["docking_results"] / args.scores_file)
    scores = scores[scores["status"] == "ok"].drop_duplicates("compound_id", keep="last")
    decoys = scores[scores["kind"] == "decoy"]["vina_score"]
    actives = scores[scores["kind"] == "active"]["vina_score"]
    print(f"{args.scores_file}: {len(scores)} compounds ({len(actives)} actives, {len(decoys)} decoys); folds {sorted(scores['fold'].unique())}")

    # ---- check 1
    redock_file = DIRS["reports"] / "redocking_results.csv"
    native = None
    if redock_file.exists():
        redock = pd.read_csv(redock_file)
        part = redock[(redock["site"] == args.site) & (redock["ligand"] == args.ligand) & (redock["status"] == "ok")]
        if len(part):
            native = part["best_score"].astype(float)
    if native is None:
        print("redocking_results.csv has no matching rows; using -8.0 kcal/mol as the retigabine score.")
        native = pd.Series([-8.0])
    print(f"\n=== 1. {args.ligand} redocked into {args.site}: best score per seed {native.round(2).tolist()} ===")
    for label, value in (("best seed", native.min()), ("median seed", native.median())):
        print(f"  with the {label} score ({value:.2f}): {(decoys < value).mean():.0%} of decoys and {(actives < value).mean():.0%} of actives score better")
    print(f"  Vina score (kcal/mol), mean +/- sd: decoys {decoys.mean():.2f} +/- {decoys.std():.2f}; actives {actives.mean():.2f} +/- {actives.std():.2f}")

    # ---- check 2
    bench = pd.read_csv(DIRS["processed"] / "kv7_benchmark_compounds.csv")
    dec = pd.read_csv(DIRS["processed"] / f"kv7_decoys{args.decoys_tag}.csv")
    smiles = {**dict(zip(bench["inchikey"], bench["smiles"])), **dict(zip(dec["decoy_id"], dec["smiles"]))}
    scores["heavy_atoms"] = scores["compound_id"].map(lambda c: heavy_atoms(smiles.get(c)))
    scores["better"] = -scores["vina_score"]
    print("\n=== 2. Does the Vina score just track molecule size? (Spearman of heavy atoms vs -score) ===")
    for kind in ("decoy", "active"):
        part = scores[(scores["kind"] == kind) & scores["heavy_atoms"].notna()]
        if len(part) > 10:
            r = spearmanr(part["heavy_atoms"], part["better"])
            print(f"  {kind:<7} n={len(part):<5} rho = {r.statistic:+.2f} (p = {r.pvalue:.3g}); mean heavy atoms {part['heavy_atoms'].mean():.1f}")
    both = scores[scores["kind"].isin(["active", "decoy"]) & scores["heavy_atoms"].notna()].copy()
    both["size_bin"] = pd.cut(both["heavy_atoms"], [0, 20, 24, 28, 32, 36, 100])
    table = both.pivot_table(index="size_bin", columns="kind", values="vina_score", aggfunc=["mean", "count"], observed=True)
    print("\n  mean Vina score by size bin (more negative = better):")
    print(table.round(2).to_string())
    print("\nReading: a strong positive rho means larger molecules score better regardless of activity; if actives and decoys "
          "have similar scores inside every size bin, size is the only thing the score is measuring.")


if __name__ == "__main__":
    main()
