
from Bio.PDB import MMCIFParser, PDBParser, PDBIO, Select
from Bio.SVDSuperimposer import SVDSuperimposer
from itertools import permutations
from scipy.spatial.distance import cdist
import numpy as np
import json
from pathlib import Path

ROOT = Path("../Validation Scripts/scripts")
OUT = ROOT / "docking" / "receptors"
OUT.mkdir(parents=True, exist_ok=True)

parser = MMCIFParser(QUIET=True)
pdb_parser = PDBParser(QUIET=True)

s0 = parser.get_structure("7CR0", str(ROOT / "data/raw/pdb/7CR0.cif"))
s2 = parser.get_structure("7CR2", str(ROOT / "data/raw/pdb/7CR2.cif"))

m0, m2 = s0[0], s2[0]

def get_ca(chain):
    return {
        r.id: r["CA"]
        for r in chain
        if r.id[0] == " " and "CA" in r
    }

# Determine the best whole-tetramer chain mapping.
best = None

for perm in permutations(["A", "B", "C", "D"]):
    fixed, moving = [], []

    for chain2, chain0 in zip(["A", "B", "C", "D"], perm):
        ca2 = get_ca(m2[chain2])
        ca0 = get_ca(m0[chain0])
        common = sorted(set(ca2) & set(ca0))

        for residue in common:
            fixed.append(ca2[residue].coord)
            moving.append(ca0[residue].coord)

    sup = SVDSuperimposer()
    sup.set(np.asarray(fixed), np.asarray(moving))
    sup.run()

    result = (sup.get_rms(), perm, sup.get_rotran())

    if best is None or result[0] < best[0]:
        best = result

rmsd, perm, (rotation, translation) = best

print(f"Whole-tetramer RMSD: {rmsd:.3f} A")
print("Mapping 7CR2 A/B/C/D -> 7CR0:", perm)

# Confirm the expected mapping before writing anything.
if perm != ("A", "B", "C", "D"):
    raise RuntimeError(
        "Unexpected chain mapping. Stop and inspect before preparing receptor."
    )

if rmsd > 2.0:
    raise RuntimeError(
        f"Tetramer RMSD {rmsd:.3f} A exceeds the 2 A preparation limit."
    )

# Load 7CR2 retigabine reference ligand.
ligand_structure = pdb_parser.get_structure(
    "ligand",
    str(OUT / "pore_7CR2_ligand_ref.pdb")
)

ligand_atoms = [
    a for a in ligand_structure.get_atoms()
    if a.element not in ("H", "D")
]

# Transform ligand coordinates from 7CR2 into 7CR0 frame.
for atom in ligand_atoms:
    atom.coord = atom.coord @ rotation + translation

# Write transferred ligand reference.
class HeavyAtomsOnly(Select):
    def accept_atom(self, atom):
        return atom.element not in ("H", "D")

io = PDBIO()
io.set_structure(ligand_structure)
io.save(str(OUT / "pore_7CR0_ligand_ref.pdb"), HeavyAtomsOnly())

# Retain the corresponding A/B/D chains from 7CR0.
class PocketChains(Select):
    def accept_chain(self, chain):
        return chain.id in ("A", "B", "D")

    def accept_residue(self, residue):
        return residue.id[0] == " "

    def accept_atom(self, atom):
        return atom.element not in ("H", "D")

io = PDBIO()
io.set_structure(s0)
io.save(str(OUT / "pore_7CR0_receptor.pdb"), PocketChains())

# Calculate box center from the transferred ligand.
coords = np.asarray([a.coord for a in ligand_atoms])
center = coords.mean(axis=0)
extent = coords.max(axis=0) - coords.min(axis=0)

box = {
    "site": "pore_7CR0",
    "pdb_id": "7CR0",
    "ligand": "transferred_FBX",
    "ligand_chain": "A",
    "chains_kept": ["A", "B", "D"],
    "center": [round(float(x), 3) for x in center],
    "size": [22.0, 22.0, 22.0],
    "ligand_extent_A": [round(float(x), 3) for x in extent],
    "n_contact_residues": None,
    "note": (
        "Transferred 7CR2 retigabine coordinates using whole-tetramer "
        "alignment. Apo receptor coordinates preserved."
    )
}

with open(OUT / "pore_7CR0_box.json", "w") as f:
    json.dump(box, f, indent=2)

with open(OUT / "pore_7CR0_vina_box.txt", "w") as f:
    f.write(
        f"center_x = {center[0]:.3f}\n"
        f"center_y = {center[1]:.3f}\n"
        f"center_z = {center[2]:.3f}\n"
        "size_x = 22.000\n"
        "size_y = 22.000\n"
        "size_z = 22.000\n"
    )

# Report ligand-to-receptor contacts in the transferred structure.
receptor_atoms = [
    a for a in s0.get_atoms()
    if a.get_parent().get_parent().id in ("A", "B", "D")
    and a.get_parent().id[0] == " "
    and a.element not in ("H", "D")
]

receptor_xyz = np.asarray([a.coord for a in receptor_atoms])
distances = cdist(coords, receptor_xyz)

print("\nTransferred ligand checks")
print("-------------------------")
print("Heavy atoms:", len(ligand_atoms))
print("Ligand extent (A):", np.round(extent, 3))
print("Box center:", np.round(center, 3))
print("Minimum receptor distance:", round(float(distances.min()), 3), "A")
print("Atom contacts <2 A:", int(np.sum(distances < 2.0)))
print("Atom contacts <3 A:", int(np.sum(distances < 3.0)))
print("Atom contacts <5 A:", int(np.sum(distances < 5.0)))

print("\nCreated:")
print(OUT / "pore_7CR0_ligand_ref.pdb")
print(OUT / "pore_7CR0_receptor.pdb")
print(OUT / "pore_7CR0_box.json")
print(OUT / "pore_7CR0_vina_box.txt")
print("\nDo not dock yet: inspect the geometry and prepare the receptor first.")
