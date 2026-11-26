
from pathlib import Path
import gemmi
import numpy as np

CIF_FILE = Path("../data/raw/pdb/7CR7.cif")

if not CIF_FILE.exists():
    raise FileNotFoundError(CIF_FILE)

structure = gemmi.read_structure(str(CIF_FILE))
model = structure[0]

print("=" * 65)
print("7CR7 STRUCTURE INSPECTION")
print("=" * 65)

print("CIF:", CIF_FILE)
print("Models:", len(structure))
print("Chains:", [chain.name for chain in model])

print("\n" + "=" * 65)
print("FBX LIGAND COPIES")
print("=" * 65)

found = 0

for chain in model:
    for residue in chain:
        if residue.name.strip().upper() != "FBX":
            continue

        atoms = [
            atom for atom in residue
            if atom.element.name.upper() not in ("H", "D")
        ]

        if not atoms:
            continue

        coords = np.array([
            [atom.pos.x, atom.pos.y, atom.pos.z]
            for atom in atoms
        ])

        centroid = coords.mean(axis=0)
        extent = coords.max(axis=0) - coords.min(axis=0)

        found += 1

        print(f"\nLigand copy {found}")
        print("Chain:", chain.name)
        print("Residue number:", residue.seqid.num)
        print("Insertion code:", residue.seqid.icode)
        print("Heavy atoms:", len(atoms))
        print("Centroid:", np.round(centroid, 3).tolist())
        print("Extent:", np.round(extent, 3).tolist())

        print("Atom names:", [atom.name for atom in atoms])

print("\nTotal FBX copies found:", found)

if found == 0:
    print("WARNING: No FBX residues found. Check ligand naming.")
