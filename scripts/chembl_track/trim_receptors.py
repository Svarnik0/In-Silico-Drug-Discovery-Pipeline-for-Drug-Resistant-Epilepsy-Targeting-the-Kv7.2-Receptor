"""
Phase 2 groundwork: build clean docking receptors and search boxes from the co-crystal structures.

For each site it uses the pocket description written by inspect_structures.py
(docking/receptors/pockets_<PDB>.json) to
  - keep ONLY the protein chains that line the pocket (the retigabine site spans several subunits),
  - remove ligands, lipids, waters, hydrogens and alternate conformations,
  - save the co-crystal ligand separately (for redocking RMSD),
  - write a Vina-style box (centre = ligand centroid, cube of --box-size angstrom).

Outputs in docking/receptors/:  <site>_receptor.pdb  <site>_ligand_ref.pdb  <site>_box.json  <site>_vina_box.txt

Usage:
  python scripts/chembl_track/trim_receptors.py
  python scripts/chembl_track/trim_receptors.py --site pore_7CR2=7CR2:FBX --site vsd_7CR1=7CR1:GB9 --box-size 22
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))  # scripts/ (common, metrics, stats_utils, chem_utils)

import argparse
import json

import gemmi

from common import DIRS, ensure_directories

DEFAULT_SITES = ["pore_7CR2=7CR2:FBX", "vsd_7CR1=7CR1:GB9"]


def find_structure_file(pdb_id):
    for suffix in (".cif", ".pdb"):
        path = DIRS["pdb_raw"] / f"{pdb_id}{suffix}"
        if path.exists():
            return path
    raise FileNotFoundError(f"No structure file for {pdb_id} in {DIRS['pdb_raw']}")


def load_pocket(pdb_id, ligand):
    path = DIRS["docking_receptors"] / f"pockets_{pdb_id}.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing. Run inspect_structures.py first.")
    pockets = [p for p in json.loads(path.read_text(encoding="utf-8")) if p["ligand"] == ligand]
    if not pockets:
        raise ValueError(f"No pocket with ligand {ligand} in {path}")
    return pockets[0]  # first copy; the four copies are symmetry equivalents


def extract_ligand(structure, chain_name, resnum, ligand):
    """Copy of the structure containing only the requested ligand residue."""
    lig = structure.clone()
    model = lig[0]
    for chain_id in [c.name for c in model]:  # collect names first: chain handles are index-based
        if chain_id != chain_name:
            model.remove_chain(chain_id)
    chain = model[chain_name]
    for index in reversed(range(len(chain))):
        residue = chain[index]
        if not (residue.name == ligand and residue.seqid.num == resnum):
            del chain[index]
    return lig


def build_site(name, pdb_id, ligand, box_size):
    structure = gemmi.read_structure(str(find_structure_file(pdb_id)))
    structure.setup_entities()
    pocket = load_pocket(pdb_id, ligand)
    keep = {pocket["chain"]} | {item.split(":")[0] for item in pocket["contact_residues"]}

    out_dir = DIRS["docking_receptors"]
    extract_ligand(structure, pocket["chain"], pocket["resnum"], ligand).write_pdb(str(out_dir / f"{name}_ligand_ref.pdb"))

    structure.remove_ligands_and_waters()
    structure.remove_hydrogens()
    structure.remove_alternative_conformations()
    model = structure[0]
    for chain_id in [c.name for c in model]:  # collect names first: chain handles are index-based
        if chain_id not in keep:
            model.remove_chain(chain_id)
    structure.write_pdb(str(out_dir / f"{name}_receptor.pdb"))

    cx, cy, cz = pocket["centroid_xyz"]
    box = {"site": name, "pdb_id": pdb_id, "ligand": ligand, "ligand_chain": pocket["chain"],
           "chains_kept": sorted(keep), "center": [cx, cy, cz], "size": [box_size] * 3,
           "ligand_extent_A": pocket["extent_A"], "n_contact_residues": len(pocket["contact_residues"]),
           "note": "coordinates are in the original cryo-EM frame; do not re-center the receptor"}
    (out_dir / f"{name}_box.json").write_text(json.dumps(box, indent=2), encoding="utf-8")
    (out_dir / f"{name}_vina_box.txt").write_text(
        f"center_x = {cx}\ncenter_y = {cy}\ncenter_z = {cz}\n"
        f"size_x = {box_size}\nsize_y = {box_size}\nsize_z = {box_size}\n", encoding="utf-8")
    print(f"{name}: chains kept {sorted(keep)} | centre {pocket['centroid_xyz']} | "
          f"{len(pocket['contact_residues'])} pocket residues")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--site", action="append", help="NAME=PDBID:LIGAND (repeatable)")
    parser.add_argument("--box-size", type=float, default=22.0)
    args = parser.parse_args()

    ensure_directories()
    for spec in args.site or DEFAULT_SITES:
        name, rest = spec.split("=")
        pdb_id, ligand = rest.split(":")
        build_site(name, pdb_id.upper(), ligand, args.box_size)
    print("\nNext: python scripts/chembl_track/protonate_receptors.py, then convert to PDBQT (see docs/phase2_next_steps.md).")


if __name__ == "__main__":
    main()
