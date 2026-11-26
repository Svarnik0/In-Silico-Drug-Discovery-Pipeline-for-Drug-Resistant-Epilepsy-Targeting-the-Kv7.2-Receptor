"""
Receptor integrity check (a Phase 2 gate): are there chain breaks near the docking pocket, and are all the
pocket residues present in the prepared receptor?

Cryo-EM models often leave loops unmodelled. A gap close to the ligand means the pocket may be incomplete or
that PDBFixer added artificial chain ends there. Reads docking/receptors/<site>_receptor.pdb, <site>_box.json
and pockets_<PDB>.json; writes reports/receptor_checks.csv.

Usage: python scripts/chembl_track/check_receptors.py [--gap-distance 12]
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))  # scripts/ (common, metrics, stats_utils, chem_utils)

import argparse
import json
import re

import gemmi
import numpy as np
import pandas as pd

from common import DIRS, ensure_directories


def min_distance(residues, center):
    coords = np.array([[a.pos.x, a.pos.y, a.pos.z] for r in residues for a in r])
    return float(np.linalg.norm(coords - center, axis=1).min())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gap-distance", type=float, default=12.0, help="flag chain breaks closer than this (angstrom) to the box centre")
    args = parser.parse_args()

    ensure_directories()
    boxes = sorted(DIRS["docking_receptors"].glob("*_box.json"))
    if not boxes:
        raise SystemExit("No *_box.json files. Run trim_receptors.py first.")
    rows = []
    for box_path in boxes:
        box = json.loads(box_path.read_text(encoding="utf-8"))
        site, center = box["site"], np.array(box["center"])
        receptor = DIRS["docking_receptors"] / f"{site}_receptor.pdb"
        structure = gemmi.read_structure(str(receptor))
        structure.setup_entities()
        model = structure[0]
        pockets = json.loads((DIRS["docking_receptors"] / f"pockets_{box['pdb_id']}.json").read_text(encoding="utf-8"))
        pocket = next(p for p in pockets if p["ligand"] == box["ligand"])

        gaps = []
        for chain in model:
            polymer = list(chain.get_polymer())
            for first, second in zip(polymer, polymer[1:]):
                missing = second.seqid.num - first.seqid.num - 1
                if missing > 0:
                    gaps.append({"chain": chain.name, "after": first.seqid.num, "before": second.seqid.num,
                                 "n_missing": missing, "min_dist_to_box_centre_A": round(min_distance([first, second], center), 1)})
        close = [g for g in gaps if g["min_dist_to_box_centre_A"] < args.gap_distance]

        present = {(chain.name, res.seqid.num) for chain in model for res in chain}
        absent = []
        for item in pocket["contact_residues"]:
            match = re.match(r"^(\w+):([A-Za-z0-9]{3})(-?\d+)$", item)
            if match and (match.group(1), int(match.group(3))) not in present:
                absent.append(item)

        verdict = "PASS" if not close and not absent else "WARN"
        print(f"\n{site}: {verdict} | chain breaks in receptor: {len(gaps)} | within {args.gap_distance} A of pocket: {len(close)} "
              f"| pocket residues missing: {len(absent)}")
        for g in close:
            print("   chain break near pocket:", g)
        if absent:
            print("   missing pocket residues:", absent)
        rows.append({"site": site, "verdict": verdict, "n_chain_breaks": len(gaps), "n_breaks_near_pocket": len(close),
                     "missing_pocket_residues": ";".join(absent),
                     "nearest_break_A": min((g["min_dist_to_box_centre_A"] for g in gaps), default=np.nan)})
    out = DIRS["reports"] / "receptor_checks.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print("\nSaved:", out)


if __name__ == "__main__":
    main()
