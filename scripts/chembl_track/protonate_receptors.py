"""
Add missing atoms and hydrogens to the trimmed receptors with PDBFixer (needs pdbfixer + openmm).

  python scripts/chembl_track/protonate_receptors.py [--ph 7.0]

Reads docking/receptors/*_receptor.pdb, writes docking/receptors/*_receptor_H.pdb.
Cryo-EM structures often lack flexible loops; this script does NOT invent missing residues, it only
completes atoms of residues that are present. Review histidine / aspartate / glutamate protonation
near the pocket before trusting results.
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))  # scripts/ (common, metrics, stats_utils, chem_utils)

import argparse

from common import DIRS

try:
    from openmm.app import PDBFile
    from pdbfixer import PDBFixer
except ImportError:
    raise SystemExit("Install with: conda install -n kcnq2_project -c conda-forge pdbfixer openmm")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ph", type=float, default=7.0)
    args = parser.parse_args()

    files = sorted(DIRS["docking_receptors"].glob("*_receptor.pdb"))
    if not files:
        raise SystemExit("No *_receptor.pdb files. Run trim_receptors.py first.")
    for path in files:
        fixer = PDBFixer(filename=str(path))
        fixer.findMissingResidues()
        n_gaps = len(fixer.missingResidues)
        fixer.missingResidues = {}  # do not model missing loops
        fixer.findNonstandardResidues()
        fixer.replaceNonstandardResidues()
        fixer.removeHeterogens(keepWater=False)
        fixer.findMissingAtoms()
        added = sum(len(v) for v in fixer.missingAtoms.values())
        fixer.addMissingAtoms()
        fixer.addMissingHydrogens(args.ph)
        out = path.with_name(path.stem + "_H.pdb")
        with out.open("w") as handle:
            PDBFile.writeFile(fixer.topology, fixer.positions, handle, keepIds=True)
        print(f"{path.name}: {n_gaps} chain gaps left unmodelled, {added} heavy atoms completed -> {out.name}")


if __name__ == "__main__":
    main()
