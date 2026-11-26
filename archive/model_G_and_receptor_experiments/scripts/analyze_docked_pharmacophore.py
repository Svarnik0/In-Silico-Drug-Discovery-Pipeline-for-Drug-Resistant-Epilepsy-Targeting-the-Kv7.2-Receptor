
from pathlib import Path
import numpy as np
from Bio.PDB import PDBParser
from rdkit import Chem
from math import acos, degrees

# ============================================================
# FILE PATHS
# ============================================================

ROOT = Path(__file__).resolve().parent

SDF = ROOT / "ligands" / "FBX_native.sdf"
INPUT_PDBQT = ROOT / "ligands" / "FBX_native.pdbqt"
DOCKED = ROOT / "docking" / "results" / "FBX_native_redocked.pdbqt"
RECEPTOR = ROOT / "docking" / "receptors" / "pore_7CR2_receptor.pdbqt"

# ============================================================
# ORIGINAL STAGE A CRITERIA — DO NOT CHANGE
# ============================================================

DA_MAX = 3.5
HA_MAX = 2.6
ANGLE_MIN = 120.0

# ============================================================
# LOAD NATIVE LIGAND
# ============================================================

mol = Chem.SDMolSupplier(str(SDF), removeHs=False)[0]

if mol is None:
    raise RuntimeError("Could not load native FBX SDF")

atom_names = [
    "C10", "C13", "C15", "C17", "C20", "C21", "C22",
    "C7", "C8", "C9", "C11", "C12", "C14", "C16",
    "C18", "C19", "F1", "N4", "N5", "N6", "O2", "O3",
    "H1", "H2", "H3", "H4", "H5", "H6", "H7", "H8",
    "H9", "H10", "H11", "H12", "H13", "H14", "H15",
    "H16", "H17", "H18"
]

if mol.GetNumAtoms() != len(atom_names):
    raise RuntimeError("Unexpected number/order of atoms in native SDF")

# ============================================================
# READ MEEKO INDEX MAP
# ============================================================

atom_map = {}

with open(INPUT_PDBQT) as f:
    for line in f:
        if line.startswith("REMARK INDEX MAP"):
            values = [int(x) for x in line.split()[3:]]

            for j in range(0, len(values), 2):
                atom_map[values[j]] = values[j + 1]

# ============================================================
# LOAD RECEPTOR
# ============================================================

parser = PDBParser(QUIET=True)
structure = parser.get_structure("receptor", str(RECEPTOR))

receptor_atoms = {}

for atom in structure.get_atoms():
    residue = atom.get_parent()
    chain = residue.get_parent().id

    key = (
        chain,
        residue.id[1],
        residue.resname,
        atom.name
    )

    receptor_atoms[key] = atom.coord.astype(float)

# Experimental chain assignments from Stage A
targets = {
    "W236": ("A", 236, "TRP", "NE1"),
    "S303": ("B", 303, "SER", "OG"),
    "L299": ("B", 299, "LEU", "O"),
    "F305": ("A", 305, "PHE", "O"),
}

# Verify required receptor atoms
required_receptor_atoms = [
    targets["W236"],
    ("A", 236, "TRP", "HE1"),
    targets["S303"],
    targets["L299"],
    targets["F305"],
]

for key in required_receptor_atoms:
    if key not in receptor_atoms:
        raise RuntimeError(f"Missing receptor atom: {key}")

# ============================================================
# GEOMETRY FUNCTIONS
# ============================================================

def angle_dha(donor, hydrogen, acceptor):
    """Calculate donor-hydrogen-acceptor angle."""

    v1 = donor - hydrogen
    v2 = acceptor - hydrogen

    cosine = np.dot(v1, v2) / (
        np.linalg.norm(v1) * np.linalg.norm(v2)
    )

    cosine = np.clip(cosine, -1.0, 1.0)

    return degrees(acos(cosine))


def check_pair(donor, hydrogen, acceptor):
    """Evaluate one hydrogen-bond geometry."""

    da = np.linalg.norm(donor - acceptor)
    ha = np.linalg.norm(hydrogen - acceptor)
    angle = angle_dha(donor, hydrogen, acceptor)

    passed = (
        da <= DA_MAX
        and ha <= HA_MAX
        and angle >= ANGLE_MIN
    )

    return passed, da, ha, angle


# ============================================================
# READ DOCKED VINA POSES
# ============================================================

poses = []
current = None

with open(DOCKED) as f:
    for line in f:

        if line.startswith("MODEL"):
            current = {}

        elif line.startswith(("ATOM", "HETATM")) and current is not None:

            serial = int(line[6:11])

            current[serial] = np.array([
                float(line[30:38]),
                float(line[38:46]),
                float(line[46:54])
            ])

        elif line.startswith("ENDMDL"):

            if current is not None:
                poses.append(current)
                current = None

if not poses:
    raise RuntimeError("No Vina poses found")

# ============================================================
# MAP LIGAND ATOM NAMES TO DOCKED COORDINATES
# ============================================================

def ligand_coord(pose, atom_name):

    input_index = atom_names.index(atom_name) + 1

    serial = atom_map.get(input_index)

    if serial is None:
        raise RuntimeError(
            f"No Meeko index mapping for {atom_name}"
        )

    if serial not in pose:
        raise RuntimeError(
            f"Missing docked coordinate for {atom_name}"
        )

    return pose[serial]


# ============================================================
# VALIDATE N-H BOND LENGTHS
# ============================================================

print("\nDONOR-HYDROGEN MAPPING CHECK")

for mode_number, pose in enumerate(poses, start=1):

    print(f"\nMode {mode_number}")

    for donor_name, hydrogen_name in [
        ("N6", "H17"),
        ("N6", "H18"),
        ("N5", "H16"),
    ]:

        donor = ligand_coord(pose, donor_name)
        hydrogen = ligand_coord(pose, hydrogen_name)

        distance = np.linalg.norm(donor - hydrogen)

        print(
            f"{donor_name}-{hydrogen_name}: "
            f"{distance:.3f} A"
        )

# ============================================================
# ANALYZE ALL DOCKED POSES
# ============================================================

print("\n" + "=" * 65)
print("ALL-POSE PHARMACOPHORE VALIDATION")
print("=" * 65)

results = []

for mode_number, pose in enumerate(poses, start=1):

    passed_features = []
    details = {}

    # --------------------------------------------------------
    # L299: N5-H16 -> LEU299 backbone oxygen
    # --------------------------------------------------------

    passed, da, ha, angle = check_pair(
        ligand_coord(pose, "N5"),
        ligand_coord(pose, "H16"),
        receptor_atoms[targets["L299"]]
    )

    details["L299"] = (passed, da, ha, angle)

    if passed:
        passed_features.append("L299")

    # --------------------------------------------------------
    # W236: TRP236 NE1-HE1 -> ligand O3
    # --------------------------------------------------------

    passed, da, ha, angle = check_pair(
        receptor_atoms[targets["W236"]],
        receptor_atoms[("A", 236, "TRP", "HE1")],
        ligand_coord(pose, "O3")
    )

    details["W236"] = (passed, da, ha, angle)

    if passed:
        passed_features.append("W236")

    # --------------------------------------------------------
    # N6 HYDROGEN ASSIGNMENTS
    #
    # H17 and H18 are both attached to N6.
    # Test both one-to-one assignments:
    #
    # Assignment 1:
    #   S303 <- H17
    #   F305 <- H18
    #
    # Assignment 2:
    #   S303 <- H18
    #   F305 <- H17
    #
    # Each hydrogen can only be used once.
    # --------------------------------------------------------

    n6 = ligand_coord(pose, "N6")

    s_acceptor = receptor_atoms[targets["S303"]]
    f_acceptor = receptor_atoms[targets["F305"]]

    assignments = []

    for s_h in ("H17", "H18"):

        for f_h in ("H17", "H18"):

            if s_h == f_h:
                continue

            s_result = check_pair(
                n6,
                ligand_coord(pose, s_h),
                s_acceptor
            )

            f_result = check_pair(
                n6,
                ligand_coord(pose, f_h),
                f_acceptor
            )

            score = (
                int(s_result[0])
                + int(f_result[0])
            )

            assignments.append((
                score,
                s_h,
                f_h,
                s_result,
                f_result
            ))

    # Select assignment recovering the most N6 interactions
    best = max(assignments, key=lambda x: x[0])

    _, s_h, f_h, s_result, f_result = best

    details["S303"] = s_result
    details["F305"] = f_result

    if s_result[0]:
        passed_features.append("S303")

    if f_result[0]:
        passed_features.append("F305")

    # --------------------------------------------------------
    # TOTAL RECOVERY
    # --------------------------------------------------------

    recovered = len(passed_features)

    results.append({
        "mode": mode_number,
        "recovered": recovered,
        "features": passed_features,
        "S303_H": s_h,
        "F305_H": f_h,
        "details": details
    })

    # --------------------------------------------------------
    # PRINT INDIVIDUAL POSE RESULTS
    # --------------------------------------------------------

    print("\n" + "-" * 55)

    print(f"MODE {mode_number}")

    print(
        f"Recovered features: {recovered}/4"
    )

    print(
        f"N6 assignment: S303={s_h}, F305={f_h}"
    )

    for label in ("W236", "S303", "L299", "F305"):

        passed, da, ha, angle = details[label]

        print(
            f"{label}: "
            f"D-A={da:.3f} A, "
            f"H-A={ha:.3f} A, "
            f"angle={angle:.2f} deg "
            f"=> {'PASS' if passed else 'FAIL'}"
        )

# ============================================================
# FINAL SUMMARY
# ============================================================

best_recovery = max(
    result["recovered"]
    for result in results
)

best_modes = [
    result["mode"]
    for result in results
    if result["recovered"] == best_recovery
]

print("\n" + "=" * 65)
print("ALL-POSE SUMMARY")
print("=" * 65)

print(f"Poses evaluated: {len(results)}")

print(
    f"Best pharmacophore recovery: "
    f"{best_recovery}/4"
)

print(f"Pose(s) with best recovery: {best_modes}")

print("\nRecovery by pose:")

for result in results:

    print(
        f"Mode {result['mode']:2d}: "
        f"{result['recovered']}/4"
    )

print("\nAnalysis complete.")
