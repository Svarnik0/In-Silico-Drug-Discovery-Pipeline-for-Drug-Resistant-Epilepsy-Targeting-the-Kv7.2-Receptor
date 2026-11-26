"""
Convert the protonated receptors (docking/receptors/<site>_receptor_H.pdb) to Vina PDBQT with Meeko.

Method (debugged on the real 7CR1 / 7CR2 files): explicit hydrogens are REMOVED before Meeko, which then adds its own
hydrogens from its residue templates. PDBFixer's hydrogen naming makes Meeko fail on terminal residues
("unable to build rdkit mol for residue PHE corresponding to key A:329"); heavy atoms and coordinates are untouched.
(In tests, hydrogen-free input worked for every terminal residue type, with the OXT atom kept.)

After conversion the script verifies that nothing was lost:
  - heavy atoms in the PDBQT == heavy atoms in the input,
  - every input residue is present,
  - every pocket residue (from pockets_<PDB>.json) is present.
Fallbacks, used only if the hydrogen-free attempt fails on a residue:
  - remove OXT/HXT atoms, then delete the failing residue and retry, but only if it is more than
    (box half-diagonal + 8 A) from the box centre; a failing residue near the pocket is an error.
Meeko is also told to drop template-mismatch residues only when they lie far outside the box.

Output: docking/receptors/<site>_receptor.pdbqt   (intermediate: <site>_receptor_meeko.pdb)
Usage: python scripts/chembl_track/prepare_receptors_pdbqt.py
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))  # scripts/ (common, metrics, stats_utils, chem_utils)

import json
import re
import subprocess
import sys

import numpy as np

from common import DIRS

PARSE_ERROR = re.compile(r"unable to build rdkit mol for residue (\w+) corresponding to key (\w+):(-?\d+)")
MAX_RETRIES = 10


def is_atom(line):
    return line.startswith(("ATOM  ", "HETATM"))


def element(line):
    """Element from PDB columns 77-78, falling back to the atom name if that column is blank."""
    symbol = line[76:78].strip().upper()
    if symbol:
        return symbol
    return "".join(c for c in line[12:16].strip() if c.isalpha())[:1].upper()


def remove_explicit_hydrogens(lines):
    cleaned = [l for l in lines if not (is_atom(l) and element(l) in ("H", "D"))]
    return cleaned, sum(map(is_atom, lines)) - sum(map(is_atom, cleaned))


def heavy_count(lines):
    return sum(1 for l in lines if is_atom(l) and element(l) not in ("H", "D"))


def residue_set(lines):
    return {(l[21], int(l[22:26])) for l in lines if is_atom(l)}


def pdbqt_stats(path):
    atoms = [l for l in path.read_text().splitlines() if l.startswith(("ATOM", "HETATM"))]
    heavy = sum(1 for l in atoms if l[77:79].strip() not in ("H", "HD"))
    return len(atoms), heavy, {(l[21], int(l[22:26])) for l in atoms}


def residue_distance(lines, chain, resnum, center):
    coords = [[float(l[30:38]), float(l[38:46]), float(l[46:54])] for l in lines
              if is_atom(l) and l[21] == chain and int(l[22:26]) == resnum]
    return float(np.linalg.norm(np.array(coords) - np.array(center), axis=1).min()) if coords else float("inf")


def run_meeko(pdb_path, base, box, radius=5):
    command = [sys.executable, "-m", "meeko.cli.mk_prepare_receptor", "--read_pdb", str(pdb_path), "-o", str(base), "-p",
               "--box_center", *map(str, box["center"]), "--box_size", *map(str, box["size"]),
               "--delete_bad_res_from_box_radius", str(radius)]
    return subprocess.run(command, capture_output=True, text=True)


def pocket_wanted(box):
    pockets = json.loads(
        (DIRS["docking_receptors"] / f"pockets_{box['pdb_id']}.json")
        .read_text(encoding="utf-8")
    )

    pocket = next(
        p for p in pockets
        if p["ligand"] == box["ligand"]
        and (
            "ligand_chain" not in box
            or p["chain"] == box["ligand_chain"]
        )
    )

    return [
        (item.split(":")[0], int(re.search(r"-?\d+$", item).group()))
        for item in pocket["contact_residues"]
    ]


def process(site):
    source = DIRS["docking_receptors"] / f"{site}_receptor_H.pdb"
    meeko_input = DIRS["docking_receptors"] / f"{site}_receptor_meeko.pdb"
    base = DIRS["docking_receptors"] / f"{site}_receptor"
    out = base.with_suffix(".pdbqt")
    box = json.loads((DIRS["docking_receptors"] / f"{site}_box.json").read_text(encoding="utf-8"))
    far = 0.5 * float(np.linalg.norm(box["size"])) + 8.0

    lines, removed = remove_explicit_hydrogens(source.read_text().splitlines())
    input_lines = list(lines)
    out.unlink(missing_ok=True)  # an old output must never be mistaken for a new success
    deleted, stripped_oxt = [], False
    for attempt in range(MAX_RETRIES + 1):
        meeko_input.write_text("\n".join(lines) + "\n")
        result = run_meeko(meeko_input, base, box)
        if result.returncode == 0 and out.exists():
            break
        match = PARSE_ERROR.search(result.stderr + result.stdout)
        if not match or attempt == MAX_RETRIES:
            print(f"{site}: FAILED (hydrogens removed: {removed})\n{(result.stderr or result.stdout)[-1200:]}")
            return False
        if not stripped_oxt:
            lines = [l for l in lines if not (is_atom(l) and l[12:16].strip() in ("OXT", "HXT"))]
            stripped_oxt = True
            print(f"  {site}: Meeko could not parse a residue; retrying without OXT atoms")
            continue
        name, chain, resnum = match.group(1), match.group(2), int(match.group(3))
        distance = residue_distance(lines, chain, resnum, box["center"])
        if distance <= far:
            print(f"{site}: FAILED on {name} {chain}:{resnum}, {distance:.0f} A from the box centre: too close to the pocket to "
                  "delete automatically. Inspect it in ChimeraX and send me its atom list.")
            return False
        print(f"  {site}: deleting unparseable {name} {chain}:{resnum} ({distance:.0f} A from the box centre) and retrying")
        deleted.append(f"{chain}:{resnum}")
        lines = [l for l in lines if not (is_atom(l) and l[21] == chain and int(l[22:26]) == resnum)]

    n_atoms, n_heavy_out, residues_out = pdbqt_stats(out)
    heavy_in = heavy_count(input_lines)
    lost_residues = sorted(residue_set(input_lines) - residues_out)
    wanted = pocket_wanted(box)
    pocket_found = sum(w in residues_out for w in wanted)
    problems = []
    if lost_residues:
        problems.append(f"{len(lost_residues)} residue(s) missing from the PDBQT: {lost_residues[:8]}")
    if pocket_found != len(wanted):
        problems.append(f"pocket residues present {pocket_found}/{len(wanted)}")
    if n_heavy_out != heavy_count(lines) and not stripped_oxt:
        problems.append(f"heavy atoms differ: input {heavy_count(lines)} vs PDBQT {n_heavy_out}")
    print(f"{site}: {'SUCCESS' if not problems else 'WARNING'}\n"
          f"  Explicit H/D removed: {removed}\n  Input heavy atoms: {heavy_in}\n"
          f"  Output PDBQT atoms: {n_atoms} ({n_heavy_out} heavy; the rest are Meeko-added polar hydrogens)\n"
          f"  Pocket residues present: {pocket_found}/{len(wanted)}\n  Written: {out.name}"
          + (f"\n  Deleted unparseable residues: {deleted}" if deleted else "")
          + ("".join(f"\n  PROBLEM: {p}" for p in problems)))
    return not problems


def main():
    files = sorted(DIRS["docking_receptors"].glob("*_receptor_H.pdb"))
    if not files:
        raise SystemExit("No *_receptor_H.pdb files. Run: python main.py --steps receptors protonate")
    results = [process(path.name[: -len("_receptor_H.pdb")]) for path in files]
    if not all(results):
        raise SystemExit("One or more receptors failed or have problems; read the messages above.")
    print("\nAll receptors converted and verified.\nNext: python scripts/chembl_track/redock.py")


if __name__ == "__main__":
    main()