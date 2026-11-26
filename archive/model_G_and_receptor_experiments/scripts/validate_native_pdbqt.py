
from pathlib import Path
from rdkit import Chem
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent

sdf_path = PROJECT_ROOT / "ligands" / "FBX_native.sdf"
pdbqt_path = PROJECT_ROOT / "ligands" / "FBX_native.pdbqt"

mol = Chem.SDMolSupplier(str(sdf_path), removeHs=False)[0]
if mol is None:
    raise ValueError("Could not read native SDF")

# Read original experimental coordinates
conf = mol.GetConformer()
native = {
    i + 1: np.array(conf.GetAtomPosition(i))
    for i, atom in enumerate(mol.GetAtoms())
    if atom.GetSymbol() != "H"
}

# Read Meeko index map and PDBQT atom coordinates
index_map = {}
pdbqt_coords = {}

with open(pdbqt_path) as f:
    for line in f:
        if line.startswith("REMARK INDEX MAP"):
            values = [int(x) for x in line.split()[3:]]
            for j in range(0, len(values), 2):
                index_map[values[j]] = values[j + 1]

        elif line.startswith(("ATOM", "HETATM")):
            serial = int(line[6:11])
            xyz = np.array([
                float(line[30:38]),
                float(line[38:46]),
                float(line[46:54])
            ])
            pdbqt_coords[serial] = xyz

# Compare every heavy atom using Meeko's index map
differences = []

for original_index, native_xyz in native.items():
    if original_index not in index_map:
        raise ValueError(f"Missing atom index {original_index} in Meeko map")

    serial = index_map[original_index]

    if serial not in pdbqt_coords:
        raise ValueError(f"Missing PDBQT atom serial {serial}")

    differences.append(
        np.linalg.norm(native_xyz - pdbqt_coords[serial])
    )

print("Native heavy atoms:", len(native))
print("Mapped heavy atoms:", len(differences))
print("Coordinate RMSD:", np.sqrt(np.mean(np.square(differences))), "A")
print("Maximum difference:", max(differences), "A")

if len(differences) != 22 or max(differences) > 0.002:
    raise ValueError("Native coordinates were not preserved correctly")

print("PASS: Meeko preserved all native heavy-atom coordinates.")
