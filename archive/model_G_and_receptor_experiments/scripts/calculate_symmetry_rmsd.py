
from pathlib import Path
import numpy as np
from rdkit import Chem
from rdkit.Chem import rdMolAlign
from rdkit.Geometry import Point3D

ROOT = Path(__file__).resolve().parent

sdf_file = ROOT / "ligands" / "FBX_native.sdf"
input_pdbqt = ROOT / "ligands" / "FBX_native.pdbqt"
docked_file = ROOT / "docking" / "results" / "FBX_native_redocked.pdbqt"

# Load native experimental ligand
native = Chem.SDMolSupplier(str(sdf_file), removeHs=False)[0]
if native is None:
    raise RuntimeError("Could not load native FBX SDF")

native_heavy = Chem.RemoveHs(native)
n_heavy = native_heavy.GetNumAtoms()

# Read Meeko input atom index -> PDBQT serial mapping
atom_map = {}

with open(input_pdbqt) as f:
    for line in f:
        if line.startswith("REMARK INDEX MAP"):
            values = [int(x) for x in line.split()[3:]]
            for j in range(0, len(values), 2):
                atom_map[values[j]] = values[j + 1]

if not all(i in atom_map for i in range(1, n_heavy + 1)):
    raise RuntimeError("Incomplete Meeko heavy-atom index map")

# Extract Vina poses, indexed by PDBQT serial number
poses = []
current_pose = None

with open(docked_file) as f:
    for line in f:
        if line.startswith("MODEL"):
            current_pose = {}

        elif line.startswith(("ATOM", "HETATM")) and current_pose is not None:
            serial = int(line[6:11])
            xyz = np.array([
                float(line[30:38]),
                float(line[38:46]),
                float(line[46:54])
            ])
            current_pose[serial] = xyz

        elif line.startswith("ENDMDL"):
            if current_pose is not None:
                poses.append(current_pose)
                current_pose = None

if not poses:
    raise RuntimeError("No docked poses found")

print("Symmetry-corrected heavy-atom RMSD")
print("(No coordinate alignment)")
print("----------------------------------")

results = []

for mode_number, pose_coords in enumerate(poses, start=1):

    # Reconstruct docked coordinates in original SDF atom order
    pose = Chem.Mol(native_heavy)
    conf = pose.GetConformer()

    for input_index in range(1, n_heavy + 1):
        serial = atom_map[input_index]

        if serial not in pose_coords:
            raise RuntimeError(
                f"Mode {mode_number}: missing atom serial {serial}"
            )

        xyz = pose_coords[serial]
        conf.SetAtomPosition(
            input_index - 1,
            Point3D(float(xyz[0]), float(xyz[1]), float(xyz[2]))
        )

    # Symmetry-aware RMSD without fitting/alignment
    rmsd = rdMolAlign.CalcRMS(pose, native_heavy)

    results.append((mode_number, rmsd))
    print(f"Mode {mode_number:2d}: {rmsd:.3f} A")

best = min(results, key=lambda x: x[1])

print("----------------------------------")
print(f"Lowest symmetry-corrected RMSD: {best[1]:.3f} A")
print(f"Best matching mode: {best[0]}")
