"""
Gate 2.1: redocking. Dock each co-crystal ligand back into its own receptor and compare with the crystal pose.

  retigabine -> pore_7CR2   (7CR2, chains around the retigabine pocket)
  ztz240     -> vsd_7CR1    (7CR1, voltage-sensor pocket)

Each ligand is docked from a different random starting conformer (one per seed), because starting from the
crystal conformer would be cheating. Reported per run: best Vina score, RMSD of the top-ranked pose, and the best
RMSD among the top 3 poses (symmetry-aware, heavy atoms, no re-alignment).

PASS rule (fixed before running): best-of-top-3 RMSD <= 3.0 angstrom in at least two thirds of the seeds (2 of 3)
(cryo-EM resolution here is 3.2-3.4 angstrom, so the usual 2.0 is unrealistic; top-1 RMSD is reported too).

Control: every ligand is also docked into the OTHER pocket. Vina scores from different pockets are not strictly
comparable, but a ligand that scores much better in its own pocket than in the other is encouraging.

Outputs: reports/redocking_results.csv, poses in docking/results/redocking/
Usage: python scripts/chembl_track/redock.py [--seeds 3] [--exhaustiveness 16] [--cpu 4]
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))  # scripts/ (common, metrics, stats_utils, chem_utils)

import argparse
import math
import os

import pandas as pd

from common import DIRS, ensure_directories, find_vina
from dock_utils import build_reference_mol, load_box, pose_rmsds, prepare_ligand_pdbqt, receptor_pdbqt, run_vina

DEFAULT_PAIRS = ["pore_7CR2=retigabine", "vsd_7CR1=ztz240"]
RMSD_LIMIT = 3.0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pair", action="append", help="SITE=LIGAND_NAME (repeatable); default retigabine/pore and ztz240/vsd")
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--exhaustiveness", type=int, default=16)
    parser.add_argument("--cpu", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--num-modes", type=int, default=9)
    parser.add_argument("--no-cross", action="store_true", help="skip the other-pocket control")
    args = parser.parse_args()

    ensure_directories()
    vina = find_vina()
    if vina is None:
        raise SystemExit("Vina executable not found (expected vina/vina.exe in the project or on PATH).")
    pairs = [p.split("=") for p in (args.pair or DEFAULT_PAIRS)]
    refs = pd.read_csv(DIRS["ligands"] / "reference_ligands.csv").dropna(subset=["smiles"])
    smiles = dict(zip(refs["name"], refs["smiles"]))
    missing = [lig for _, lig in pairs if lig not in smiles]
    if missing:
        raise SystemExit(f"No SMILES for {missing} in ligands/reference_ligands.csv")

    out_dir = DIRS["docking_results"] / "redocking"
    out_dir.mkdir(parents=True, exist_ok=True)
    sites = [s for s, _ in pairs]
    ligands = [l for _, l in pairs]
    native = set(map(tuple, pairs))
    jobs = [(s, l) for s in sites for l in ligands if (s, l) in native or not args.no_cross]

    rows = []
    for site, ligand in jobs:
        is_native = (site, ligand) in native
        box, receptor = load_box(site), receptor_pdbqt(site)
        reference = None
        if is_native:
            reference = build_reference_mol(DIRS["docking_receptors"] / f"{site}_ligand_ref.pdb", smiles[ligand])
        for seed in range(1, args.seeds + 1):
            tag = f"{site}__{ligand}__seed{seed}"
            ligand_file, pose_file = out_dir / f"{tag}_in.pdbqt", out_dir / f"{tag}_out.pdbqt"
            ok, message = prepare_ligand_pdbqt(smiles[ligand], ligand_file, seed=seed)
            row = {"site": site, "ligand": ligand, "native": is_native, "seed": seed}
            if not ok:
                rows.append({**row, "status": f"ligand prep failed: {message}"})
                print(f"{tag}: ligand prep failed: {message}")
                continue
            result = run_vina(vina, receptor, ligand_file, box, pose_file, args.exhaustiveness, args.cpu, seed, args.num_modes)
            row.update({"status": "ok" if result["ok"] else f"vina failed: {result['message']}",
                        "best_score": min(result["scores"]) if result["scores"] else None,
                        "n_poses": len(result["scores"]), "seconds": round(result["seconds"], 1)})
            if result["ok"] and is_native:
                try:
                    rmsds = pose_rmsds(pose_file, reference)
                    row.update({"top1_rmsd": round(rmsds[0], 2), "best_top3_rmsd": round(min(rmsds[:3]), 2)})
                except Exception as exc:  # noqa: BLE001
                    row["status"] = f"rmsd failed: {exc}"
            rows.append(row)
            print(f"{tag}: score {row.get('best_score')} | top1 RMSD {row.get('top1_rmsd', '-')} | "
                  f"best of top3 {row.get('best_top3_rmsd', '-')} | {row['seconds']} s | {row['status']}")

    table = pd.DataFrame(rows)
    table.to_csv(DIRS["reports"] / "redocking_results.csv", index=False)

    print("\n=== Gate 2.1 redocking (native pocket) ===")
    verdicts = {}
    for site, ligand in pairs:
        part = table[(table["site"] == site) & (table["ligand"] == ligand) & (table["status"] == "ok")]
        passing = int((part["best_top3_rmsd"] <= RMSD_LIMIT).sum()) if "best_top3_rmsd" in part else 0
        required = max(1, math.ceil(2 * args.seeds / 3))
        verdict = "PASS" if passing >= required else "FAIL"
        verdicts[(site, ligand)] = verdict
        print(f"{ligand} -> {site}: {verdict}  ({passing}/{args.seeds} seeds with best-of-top3 RMSD <= {RMSD_LIMIT} A, {required} needed; "
              f"top1 RMSDs {part.get('top1_rmsd', pd.Series(dtype=float)).tolist()}, scores {part['best_score'].round(2).tolist()})")
    if not args.no_cross:
        print("\n=== Control: best Vina score (kcal/mol) of each ligand in each pocket (more negative = better) ===")
        control = table[table["status"] == "ok"].groupby(["ligand", "site"])["best_score"].min().unstack()
        print(control.round(2).to_string())
    print("\nSaved reports/redocking_results.csv")
    if "FAIL" in verdicts.values():
        print("At least one pair FAILED: do not dock thousands of ligands yet. Options: another structure (7CR7 / 7CR0), "
              "a larger box, higher exhaustiveness, or flexible pocket side chains. Send me the table.")


if __name__ == "__main__":
    main()