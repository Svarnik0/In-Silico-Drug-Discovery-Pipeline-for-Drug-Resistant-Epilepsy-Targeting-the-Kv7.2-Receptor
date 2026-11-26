
from pathlib import Path
import numpy as np
from rdkit import Chem

ROOT = Path(__file__).resolve().parent

sdf_file = ROOT / "ligands" / "FBX_native.sdf"
input_pdbqt = ROOT / "ligands" / "FBX_native.pdbqt"
docked_pdbqt = ROOT / "docking" / "results" / "FBX_native_redocked.pdbqt"

# Load experimental native ligand coordinates
mol = Chem.SDMolSupplier(str(sdf_file), removeHs=False)[0]
if mol is None:
    raise RuntimeError("Could not read native SDF")

conf = mol.GetConformer()

# Read Meeko input-atom -> PDBQT-serial mapping
atom_map = {}

with open(input_pdbqt) as f:
    for line in f:
        if line.startswith("REMARK INDEX MAP"):
            values = [int(x) for x in line.split()[3:]]
            for i in range(0, len(values), 2):
                atom_map[values[i]] = values[i + 1]

# Native heavy atoms are the first 22 atoms in the SDF
native_coords = {}
for input_index in range(1, 23):
    pos = conf.GetAtomPosition(input_index - 1)
    native_coords[input_index] = np.array([pos.x, pos.y, pos.z])

# Extract docked poses
poses = []
current_pose = {}
inside_model = False

with open(docked_pdbqt) as f:
    for line in f:
        if line.startswith("MODEL"):
            if current_pose:
                poses.append(current_pose)
            current_pose = {}
            inside_model = True

        elif line.startswith(("ATOM", "HETATM")):
            serial = int(line[6:11])
            xyz = np.array([
                float(line[30:38]),
                float(line[38:46]),
                float(line[46:54])
            ])
            current_pose[serial] = xyz

        elif line.startswith("ENDMDL"):
            if current_pose:
                poses.append(current_pose)
            current_pose = {}
            inside_model = False

if current_pose:
    poses.append(current_pose)

if not poses:
    raise RuntimeError("No docked poses found in output PDBQT")

# Calculate direct heavy-atom RMSD for every pose
print("Native redocking RMSD")
print("----------------------")

results = []

for pose_number, pose in enumerate(poses, start=1):
    squared_differences = []

    for input_index in range(1, 23):
        pdbqt_serial = atom_map[input_index]

        if pdbqt_serial not in pose:
            raise RuntimeError(
                f"Pose {pose_number}: missing PDBQT atom {pdbqt_serial}"
            )

        difference = (
            pose[pdbqt_serial] - native_coords[input_index]
        )
        squared_differences.append(np.dot(difference, difference))

    rmsd = np.sqrt(np.mean(squared_differences))
    results.append((pose_number, rmsd))

for pose_number, rmsd in results:
    print(f"Mode {pose_number:2d}: {rmsd:.3f} A")

best = min(results, key=lambda x: x[1])
print("----------------------")
print(f"Lowest direct RMSD: {best[1]:.3f} A (mode {best[0]})")
