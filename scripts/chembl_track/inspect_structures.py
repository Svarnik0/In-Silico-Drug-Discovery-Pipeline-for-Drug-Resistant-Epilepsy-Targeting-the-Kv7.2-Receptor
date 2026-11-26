"""
Inspect the downloaded KCNQ2 structures directly from the coordinate files (needs gemmi).

For each structure it reports chains, residue counts and every non-water HETATM group
(ligands, lipids, ions). For ligands with >= MIN_HEAVY heavy atoms it lists the protein
residues within CONTACT_A angstrom, which is how you define a docking pocket, and suggests
a Vina search box centred on the ligand.

Reads : data/raw/pdb/*.cif (only entries the manifest marks as KCNQ2, if a manifest exists)
Writes: reports/structure_inspection.csv
        docking/receptors/pockets_<PDBID>.json   (ligand centroid, extent, contact residues)

Usage: python scripts/chembl_track/inspect_structures.py [--contact 4.5] [--min-heavy 10]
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

try:
    import gemmi
except ImportError:
    raise SystemExit("gemmi is required: conda install -n kcnq2_project -c conda-forge gemmi")

WATER = {"HOH", "WAT", "DOD"}


def heavy_atoms(residue):
    return [a for a in residue if a.element.name != "H"]


def select_files(pdb_dir):
    manifest = pdb_dir / "download_manifest.csv"
    files = sorted(list(pdb_dir.glob("*.cif")) + list(pdb_dir.glob("*.pdb")))
    if manifest.exists():
        table = pd.read_csv(manifest)
        keep = set(table.loc[table["contains_kcnq2"].astype(str).str.lower() == "true", "pdb_id"])
        skipped = sorted({f.stem for f in files} - keep)
        if skipped:
            print("Skipping entries the manifest marks as not KCNQ2:", ", ".join(skipped))
        files = [f for f in files if f.stem in keep]
    return files


def inspect_one(path, contact_a, min_heavy):
    structure = gemmi.read_structure(str(path))
    structure.setup_entities()
    model = structure[0]

    protein_atoms, protein_labels = [], []
    chain_rows = []
    for chain in model:
        polymer = chain.get_polymer()
        chain_rows.append(f"{chain.name}:{len(polymer)}res")
        for res in polymer:
            for atom in heavy_atoms(res):
                protein_atoms.append([atom.pos.x, atom.pos.y, atom.pos.z])
                protein_labels.append((chain.name, res.name, res.seqid.num))
    protein_xyz = np.array(protein_atoms) if protein_atoms else np.zeros((0, 3))

    groups, pockets, rows = {}, [], []
    for chain in model:
        for res in chain.get_ligands():
            if res.name in WATER:
                continue
            atoms = heavy_atoms(res)
            xyz = np.array([[a.pos.x, a.pos.y, a.pos.z] for a in atoms]) if atoms else np.zeros((0, 3))
            groups.setdefault(res.name, []).append(len(atoms))
            if len(atoms) < min_heavy or not len(protein_xyz):
                continue
            dist = np.linalg.norm(protein_xyz[:, None, :] - xyz[None, :, :], axis=2).min(axis=1)
            near = sorted({protein_labels[i] for i in np.where(dist <= contact_a)[0]},
                          key=lambda t: (t[0], t[2]))
            centre = xyz.mean(axis=0)
            pockets.append({
                "ligand": res.name, "chain": chain.name, "resnum": res.seqid.num,
                "n_heavy_atoms": len(atoms),
                "centroid_xyz": [round(float(c), 2) for c in centre],
                "extent_A": [round(float(e), 1) for e in (xyz.max(axis=0) - xyz.min(axis=0))],
                "contact_cutoff_A": contact_a,
                "contact_residues": [f"{c}:{n}{r}" for c, n, r in near],
            })

    for pocket in pockets:
        rows.append({
            "pdb_id": path.stem, "ligand": pocket["ligand"], "chain": pocket["chain"],
            "resnum": pocket["resnum"], "n_heavy_atoms": pocket["n_heavy_atoms"],
            "centroid_xyz": pocket["centroid_xyz"], "n_contact_residues": len(pocket["contact_residues"]),
            "contact_residues": " ".join(pocket["contact_residues"]),
        })

    print(f"\n=== {path.stem} ===")
    print("Chains:", ", ".join(chain_rows))
    print("Non-water HETATM groups (name: copies, heavy atoms each):")
    if groups:
        for name, counts in sorted(groups.items()):
            print(f"  {name:<6} x{len(counts):<3} heavy atoms: {sorted(set(counts))}")
    else:
        print("  none")
    for pocket in pockets:
        print(f"  Pocket {pocket['ligand']} chain {pocket['chain']}: centroid {pocket['centroid_xyz']}, "
              f"{len(pocket['contact_residues'])} residues within {contact_a} A")
    out = DIRS["docking_receptors"] / f"pockets_{path.stem}.json"
    out.write_text(json.dumps(pockets, indent=2), encoding="utf-8")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--contact", type=float, default=4.5, help="contact distance in angstrom")
    parser.add_argument("--min-heavy", type=int, default=10, help="min heavy atoms to treat as a drug-like ligand")
    args = parser.parse_args()

    ensure_directories()
    files = select_files(DIRS["pdb_raw"])
    if not files:
        raise SystemExit("No structure files found in data/raw/pdb. Run download_pdb.py first.")

    all_rows = []
    for path in files:
        all_rows.extend(inspect_one(path, args.contact, args.min_heavy))
    report = DIRS["reports"] / "structure_inspection.csv"
    pd.DataFrame(all_rows).to_csv(report, index=False)
    print(f"\nSaved {report}")
    print("Suggested next step: open each structure in ChimeraX/PyMOL, confirm the ligand sits where the contact list says.")


if __name__ == "__main__":
    main()