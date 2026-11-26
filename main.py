"""
Run pipeline steps.

  python main.py                          # Phase 0: check, pdb, chembl, inspect, structures
  python main.py --steps geo geo_inspect  # Phase 1 downloads (then fill the samples template by hand)
  python main.py --steps benchmark receptors protonate check_receptors   # Phase 2 groundwork
  python main.py --steps decoys baseline  # gates 2.3 / 2.6 / 2.7 / 2.8
  python main.py --steps pdbqt redock     # gate 2.1 (redocking)
  python main.py --refresh                # re-download ChEMBL data

Scripts that need arguments are run directly:
  python scripts/chembl_track/dock_benchmark.py --site pore_7CR2 --timing 20   # then the pilot
  python scripts/chembl_track/evaluate_docking.py --site pore_7CR2
  python scripts/analyze_expression.py --name GSE134697 --counts <file> --samples <template.csv> --compare A B

HTS pipeline (current track), run directly:
  python scripts/download_pubchem_hts.py --download
  python scripts/build_hts_benchmark.py
  python scripts/evaluate_hts.py
  python scripts/train_hts_models.py [--variants]
  python scripts/locked_hts_test.py --confirm-single-use      (single use)
  python scripts/check_all_gates.py
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SCRIPTS = ROOT / "scripts"
TRACK = SCRIPTS / "chembl_track"          # closed ChEMBL / docking track, kept for reproducibility

# step -> script path relative to scripts/
STEPS = {
    "check": "check_environment.py",
    "pdb": "chembl_track/download_pdb.py",
    "chembl": "chembl_track/download_chembl.py",
    "inspect": "chembl_track/inspect_chembl.py",
    "structures": "chembl_track/inspect_structures.py",
    "geo": "download_geo.py",
    "geo_inspect": "inspect_geo.py",
    "benchmark": "chembl_track/build_benchmark.py",
    "receptors": "chembl_track/trim_receptors.py",
    "protonate": "chembl_track/protonate_receptors.py",
    "check_receptors": "chembl_track/check_receptors.py",
    "decoys": "chembl_track/make_decoys.py",
    "baseline": "chembl_track/evaluate_baseline.py",
    "pdbqt": "chembl_track/prepare_receptors_pdbqt.py",
    "redock": "chembl_track/redock.py",
}
DEFAULT_STEPS = ["check", "pdb", "chembl", "inspect", "structures"]  # Phase 0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--steps", nargs="+", choices=STEPS, default=DEFAULT_STEPS)
    parser.add_argument("--refresh", action="store_true", help="pass --refresh to the ChEMBL download")
    args = parser.parse_args()

    for step in args.steps:
        script = SCRIPTS / STEPS[step]
        if not script.exists():
            sys.exit(f"Step '{step}': script not found: {script}")
        command = [sys.executable, str(script)]
        if step == "chembl" and args.refresh:
            command.append("--refresh")
        print(f"\n=== Step: {step} ===")
        result = subprocess.run(command, cwd=ROOT)
        if result.returncode != 0:
            sys.exit(f"Step '{step}' failed (exit code {result.returncode}). Fix it before continuing.")
    print("\nAll requested steps finished.")


if __name__ == "__main__":
    main()
