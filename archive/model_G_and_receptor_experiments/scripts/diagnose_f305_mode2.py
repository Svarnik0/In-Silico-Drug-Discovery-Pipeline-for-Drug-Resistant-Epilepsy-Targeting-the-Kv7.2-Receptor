import openmm as mm
from openmm import app
from openmm import unit as mm_unit
from openmmforcefields.generators import GAFFTemplateGenerator
from openff.toolkit import Molecule
from openff.units import unit as off_unit
from pathlib import Path
import re
import math
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem
from Bio.PDB import PDBParser

ROOT = Path(__file__).resolve().parent

SDF_FILE = ROOT / "ligands" / "FBX_native.sdf"
POSE_FILE = ROOT / "docking" / "results" / "FBX_native_redocked.pdbqt"
RECEPTOR_FILE = ROOT / "docking" / "receptors" / "pore_7CR2_receptor.pdbqt"
RECEPTOR_PDB = ROOT / "docking" / "receptors" / "pore_7CR2_receptor_H.pdb"

# Atom names in the same order as the original FBX CIF/SDF.
ATOM_NAMES = [
    "C10", "C13", "C15", "C17", "C20", "C21", "C22",
    "C7", "C8", "C9", "C11", "C12", "C14", "C16",
    "C18", "C19", "F1", "N4", "N5", "N6", "O2", "O3",
    "H1", "H2", "H3", "H4", "H5", "H6", "H7", "H8",
    "H9", "H10", "H11", "H12", "H13", "H14", "H15",
    "H16", "H17", "H18"
]


def distance(a, b):
    return float(np.linalg.norm(np.array(a) - np.array(b)))


def dha_angle(donor, hydrogen, acceptor):
    d = np.array(donor) - np.array(hydrogen)
    a = np.array(acceptor) - np.array(hydrogen)

    cosine = np.dot(d, a) / (np.linalg.norm(d) * np.linalg.norm(a))
    cosine = np.clip(cosine, -1.0, 1.0)

    return math.degrees(math.acos(cosine))


def read_index_map(pdbqt_file):
    """Map original SDF atom index (1-based) to PDBQT serial."""
    mapping = {}

    with open(pdbqt_file) as handle:
        for line in handle:
            if "REMARK INDEX MAP" not in line:
                continue

            content = line.split("REMARK INDEX MAP", 1)[1]
            numbers = [int(x) for x in re.findall(r"\d+", content)]

            for i in range(0, len(numbers) - 1, 2):
                mapping[numbers[i]] = numbers[i + 1]

    return mapping


def read_pose_coordinates(pdbqt_file, model_number):
    """Read atom coordinates from one Vina MODEL."""
    coordinates = {}
    current_model = None

    with open(pdbqt_file) as handle:
        for line in handle:
            if line.startswith("MODEL"):
                current_model = int(line.split()[1])
                continue

            if line.startswith("ENDMDL"):
                current_model = None
                continue

            if current_model != model_number:
                continue

            if line.startswith(("ATOM", "HETATM")):
                serial = int(line[6:11])
                xyz = np.array([
                    float(line[30:38]),
                    float(line[38:46]),
                    float(line[46:54])
                ])
                coordinates[serial] = xyz

    if not coordinates:
        raise RuntimeError(f"Could not read MODEL {model_number}")

    return coordinates


def get_receptor_f305_oxygen():
    parser = PDBParser(QUIET=True)
    structure = parser.get_structure("receptor", str(RECEPTOR_FILE))

    for atom in structure.get_atoms():
        residue = atom.get_parent()
        chain = residue.get_parent()

        if (
            chain.id == "A"
            and residue.id[1] == 305
            and residue.resname == "PHE"
            and atom.get_name() == "O"
        ):
            return np.array(atom.coord)

    raise RuntimeError("Could not find chain A PHE305 backbone O")


def print_geometry(label, donor, hydrogen, acceptor):
    da = distance(donor, acceptor)
    ha = distance(hydrogen, acceptor)
    angle = dha_angle(donor, hydrogen, acceptor)

    passed = da <= 3.5 and ha <= 2.6 and angle >= 120.0

    print(
        f"{label:8s} "
        f"D-A={da:6.3f} A  "
        f"H-A={ha:6.3f} A  "
        f"angle={angle:7.2f} deg  "
        f"{'PASS' if passed else 'FAIL'}"
    )


# Load experimental native ligand coordinates.
mol = Chem.SDMolSupplier(str(SDF_FILE), removeHs=False)[0]
if mol is None:
    raise RuntimeError("Could not read native FBX SDF")

conf = mol.GetConformer()
native = {
    name: np.array(conf.GetAtomPosition(i))
    for i, name in enumerate(ATOM_NAMES)
}


# ============================================================
# LOAD MODE 2 COORDINATES AND VALIDATE MEEKO ATOM MAPPING
# ============================================================

index_map = read_index_map(POSE_FILE)
mode2_serials = read_pose_coordinates(
    POSE_FILE,
    model_number=2
)

# Report mapping completeness.
print("\n========================================")
print("MEEKO ATOM MAPPING VALIDATION")
print("========================================")

print("Mapped SDF atoms:", len(index_map))

# Important atoms: indices are 1-based, matching Meeko INDEX MAP.
important_atoms = {
    20: "N6",
    37: "H17",
    38: "H18"
}

for atom_index, atom_name in important_atoms.items():
    if atom_index in index_map:
        serial = index_map[atom_index]
        present = serial in mode2_serials

        print(
            f"{atom_name:4s} | "
            f"SDF index={atom_index:2d} | "
            f"PDBQT serial={serial:2d} | "
            f"{'PRESENT' if present else 'MISSING FROM MODE 2'}"
        )
    else:
        print(
            f"{atom_name:4s} | "
            f"SDF index={atom_index:2d} | "
            "NOT MAPPED"
        )

# Reconstruct Mode 2 coordinates.
mode2 = {}

for index, name in enumerate(ATOM_NAMES, start=1):
    if index not in index_map:
        continue

    serial = index_map[index]

    if serial in mode2_serials:
        mode2[name] = mode2_serials[serial]

# Require the three critical atoms for F305/S303 analysis.
required_atoms = ("N6", "H17", "H18")

missing_atoms = [
    name for name in required_atoms
    if name not in mode2
]

if missing_atoms:
    raise RuntimeError(
        "Cannot perform N6 hydrogen analysis. "
        f"Missing Mode 2 atoms: {missing_atoms}"
    )

print("\nCritical Mode 2 atom mapping: PASS")
print("N6, H17 and H18 coordinates are available.")


mode2 = {}
for index, name in enumerate(ATOM_NAMES, start=1):
    if index not in index_map:
        continue

    serial = index_map[index]
    if serial in mode2_serials:
        mode2[name] = mode2_serials[serial]

f305_o = get_receptor_f305_oxygen()

print("\nF305 BACKBONE O:")
print(" ", np.round(f305_o, 3))

print("\n--- NATIVE EXPERIMENTAL POSE ---")
for name in ("N6", "H17", "H18"):
    print(f"{name:4s}", np.round(native[name], 3))

print_geometry("H17", native["N6"], native["H17"], f305_o)
print_geometry("H18", native["N6"], native["H18"], f305_o)

print("\n--- DOCKED MODE 2 ---")
for name in ("N6", "H17", "H18"):
    print(f"{name:4s}", np.round(mode2[name], 3))

print_geometry("H17", mode2["N6"], mode2["H17"], f305_o)
print_geometry("H18", mode2["N6"], mode2["H18"], f305_o)

print("\n--- COORDINATE MOVEMENT: NATIVE TO MODE 2 ---")
for name in ("N6", "H17", "H18"):
    movement = mode2[name] - native[name]
    print(
        f"{name:4s} displacement = {distance(native[name], mode2[name]):.3f} A"
    )
    print("     vector:", np.round(movement, 3))

print("\n--- N6-H BOND VECTORS ---")
for label, pose in (("Native", native), ("Mode 2", mode2)):
    for hydrogen in ("H17", "H18"):
        vector = pose[hydrogen] - pose["N6"]
        print(
            f"{label:8s} {hydrogen}:",
            np.round(vector, 3)
        )


# ============================================================
# ADDITIONAL INVESTIGATION:
# N6 aromatic attachment geometry and hydrogen-only optimization
# ============================================================

def angle_at_center(point1, center, point2):
    """Calculate point1-center-point2 angle in degrees."""
    v1 = np.array(point1) - np.array(center)
    v2 = np.array(point2) - np.array(center)

    cosine = np.dot(v1, v2) / (
        np.linalg.norm(v1) * np.linalg.norm(v2)
    )
    cosine = np.clip(cosine, -1.0, 1.0)

    return math.degrees(math.acos(cosine))


# Find N6 in the original molecular graph.
name_to_index = {
    name: i for i, name in enumerate(ATOM_NAMES)
}

n6_index = name_to_index["N6"]
n6_atom = mol.GetAtomWithIdx(n6_index)

# Identify N6's directly bonded heavy-atom neighbors.
n6_heavy_neighbors = [
    atom.GetIdx()
    for atom in n6_atom.GetNeighbors()
    if atom.GetAtomicNum() > 1
]

print("\n\n========================================")
print("N6 LOCAL HEAVY-ATOM GEOMETRY")
print("========================================")

if not n6_heavy_neighbors:
    raise RuntimeError("N6 has no heavy-atom neighbors")

for neighbor_index in n6_heavy_neighbors:
    neighbor_name = ATOM_NAMES[neighbor_index]

    print(f"\nN6 bonded heavy neighbor: {neighbor_name}")

    for pose_name, pose in (
        ("Native", native),
        ("Mode 2", mode2)
    ):
        if neighbor_name not in pose:
            continue

        c_n6_distance = distance(
            pose[neighbor_name],
            pose["N6"]
        )

        print(
            f"{pose_name:8s} "
            f"{neighbor_name}-N6 distance = "
            f"{c_n6_distance:.3f} A"
        )

        for hydrogen in ("H17", "H18"):
            angle = angle_at_center(
                pose[neighbor_name],
                pose["N6"],
                pose[hydrogen]
            )

            print(
                f"         "
                f"{neighbor_name}-N6-{hydrogen} angle = "
                f"{angle:.2f} deg"
            )



# ============================================================
# REBUILD MODE 2 LIGAND HYDROGENS
# ============================================================

print("\n\n========================================")
print("REBUILDING MODE 2 LIGAND HYDROGENS")
print("========================================")

# Start from the original ligand graph.
# Keep all heavy atoms and their Mode 2 coordinates.
heavy_mol = Chem.RemoveHs(Chem.Mol(mol))

heavy_conf = heavy_mol.GetConformer()

# The first 22 entries in ATOM_NAMES are the heavy atoms.
# Chem.RemoveHs() has removed all hydrogen atoms.
if heavy_mol.GetNumAtoms() != 22:
    raise RuntimeError(
        f"Expected 22 heavy atoms, found {heavy_mol.GetNumAtoms()}"
    )

for atom_index, atom_name in enumerate(ATOM_NAMES[:22]):

    if atom_name not in mode2:
        raise RuntimeError(
            f"Missing Mode 2 heavy atom: {atom_name}"
        )

    heavy_conf.SetAtomPosition(
        atom_index,
        tuple(float(x) for x in mode2[atom_name])
    )

# Regenerate every hydrogen from the docked heavy-atom geometry.
rebuilt_mol = Chem.AddHs(
    heavy_mol,
    addCoords=True
)

rebuilt_conf = rebuilt_mol.GetConformer()

# Map regenerated hydrogens to the original named hydrogens
# by their bonded heavy-atom parent.
old_hydrogens = {}
new_hydrogens = {}

for atom in mol.GetAtoms():
    if atom.GetAtomicNum() == 1:
        parent = atom.GetNeighbors()[0].GetIdx()
        old_hydrogens.setdefault(parent, []).append(atom.GetIdx())

for atom in rebuilt_mol.GetAtoms():
    if atom.GetAtomicNum() == 1:
        parent = atom.GetNeighbors()[0].GetIdx()
        new_hydrogens.setdefault(parent, []).append(atom.GetIdx())

# Rebuild the original named molecule using the new H coordinates.
mode2_mol = Chem.Mol(mol)
mode2_conf = mode2_mol.GetConformer()

for atom_index, atom_name in enumerate(ATOM_NAMES):
    atom = mol.GetAtomWithIdx(atom_index)

    if atom.GetAtomicNum() > 1:
        mode2_conf.SetAtomPosition(
            atom_index,
            tuple(float(x) for x in mode2[atom_name])
        )

for parent, old_indices in old_hydrogens.items():
    new_indices = new_hydrogens.get(parent, [])

    if len(old_indices) != len(new_indices):
        raise RuntimeError(
            f"Hydrogen mapping mismatch at parent atom {parent}"
        )

    for old_index, new_index in zip(
        sorted(old_indices),
        sorted(new_indices)
    ):
        mode2_conf.SetAtomPosition(
            old_index,
            rebuilt_conf.GetAtomPosition(new_index)
        )

print("Original ligand atoms:", mol.GetNumAtoms())
print("Regenerated ligand atoms:", rebuilt_mol.GetNumAtoms())
print("Regenerated hydrogens:", len(ATOM_NAMES) - 22)


# ============================================================
# OPENMM RECEPTOR-AWARE HYDROGEN-ONLY OPTIMIZATION
# Amber14 receptor + GAFF 2.11 ligand
# ============================================================

print("\n========================================")
print("OPENMM RECEPTOR-AWARE HYDROGEN OPTIMIZATION")
print("========================================")

# ------------------------------------------------------------
# Load the hydrogenated receptor.
# ------------------------------------------------------------

if not RECEPTOR_PDB.exists():
    raise FileNotFoundError(RECEPTOR_PDB)

receptor_pdb = app.PDBFile(str(RECEPTOR_PDB))

print("Receptor atoms:", receptor_pdb.topology.getNumAtoms())

# ------------------------------------------------------------
# Build an OpenFF molecule from the docked ligand.
# Preserve the existing RDKit atom order and Mode 2 coordinates.
# ------------------------------------------------------------

ligand = Molecule.from_rdkit(
    mode2_mol,
    allow_undefined_stereo=True,
    hydrogens_are_explicit=True
)

if ligand.n_atoms != mode2_mol.GetNumAtoms():
    raise RuntimeError(
        "OpenFF/RDKit atom count mismatch: "
        f"{ligand.n_atoms} vs {mode2_mol.GetNumAtoms()}"
    )

# Confirm that OpenFF preserved the atom order.
rdkit_elements = [
    atom.GetSymbol() for atom in mode2_mol.GetAtoms()
]

openff_elements = [
    atom.symbol for atom in ligand.atoms
]

if rdkit_elements != openff_elements:
    raise RuntimeError(
        "OpenFF atom order differs from RDKit atom order."
    )

# Replace any imported conformer with the exact Mode 2 coordinates.
ligand.clear_conformers()

mode2_conf = mode2_mol.GetConformer()

ligand_coordinates = np.array([
    list(mode2_conf.GetAtomPosition(i))
    for i in range(mode2_mol.GetNumAtoms())
])

ligand.add_conformer(
    ligand_coordinates * off_unit.angstrom
)

ligand.name = "FBX"

print("Ligand atoms:", ligand.n_atoms)
print("Ligand hydrogens:", sum(
    atom.atomic_number == 1 for atom in ligand.atoms
))

# ------------------------------------------------------------
# Generate GAFF 2.11 ligand parameters.
# ------------------------------------------------------------

print("\nGenerating GAFF 2.11 parameters...")

gaff = GAFFTemplateGenerator(
    molecules=ligand,
    forcefield="gaff-2.11"
)

forcefield = app.ForceField("amber14-all.xml")

forcefield.registerTemplateGenerator(gaff.generator)

# ------------------------------------------------------------
# Combine receptor and ligand into one OpenMM model.
# ------------------------------------------------------------

modeller = app.Modeller(
    receptor_pdb.topology,
    receptor_pdb.positions
)

ligand_topology = ligand.to_topology().to_openmm()

ligand_positions = ligand.conformers[0].m_as(
    off_unit.nanometer
)

receptor_atom_count = receptor_pdb.topology.getNumAtoms()
ligand_atom_count = ligand.n_atoms

modeller.add(
    ligand_topology,
    ligand_positions * mm_unit.nanometer
)

print("Combined atoms:", modeller.topology.getNumAtoms())

# ------------------------------------------------------------
# Create the complete receptor-ligand system.
# ------------------------------------------------------------

print("\nCreating Amber14 + GAFF system...")

system = forcefield.createSystem(
    modeller.topology,
    nonbondedMethod=app.NoCutoff,
    constraints=None,
    rigidWater=False
)

if system.getNumParticles() != modeller.topology.getNumAtoms():
    raise RuntimeError("OpenMM particle/topology mismatch")

# ------------------------------------------------------------
# Freeze every receptor atom and every ligand heavy atom.
# Only ligand hydrogens are allowed to move.
# ------------------------------------------------------------

fixed_count = 0
mobile_hydrogens = 0

for atom in modeller.topology.atoms():

    index = atom.index

    # All receptor atoms are fixed.
    if index < receptor_atom_count:
        system.setParticleMass(
            index,
            0 * mm_unit.dalton
        )
        fixed_count += 1
        continue

    # Ligand atom indices follow receptor atom indices.
    ligand_index = index - receptor_atom_count

    if ligand_index >= ligand_atom_count:
        raise RuntimeError("Unexpected atom index in combined system")

    if atom.element.atomic_number > 1:
        # Freeze ligand heavy atoms.
        system.setParticleMass(
            index,
            0 * mm_unit.dalton
        )
        fixed_count += 1

    else:
        # Ligand hydrogens remain mobile.
        mobile_hydrogens += 1

print("Fixed atoms:", fixed_count)
print("Mobile ligand hydrogens:", mobile_hydrogens)

# ------------------------------------------------------------
# Initialize OpenMM.
# ------------------------------------------------------------


# ------------------------------------------------------------
# MULTI-START RECEPTOR-AWARE HYDROGEN OPTIMIZATION
# ------------------------------------------------------------

print("\n========================================")
print("MULTI-START OPENMM OPTIMIZATION")
print("========================================")

# Get the initial combined coordinates in Angstrom.
base_positions = modeller.positions.value_in_unit(
    mm_unit.angstrom
)

base_positions = np.array(base_positions, dtype=float)

# Identify the N6, C12, H17 and H18 positions in the
# combined receptor-ligand system.
def combined_index(atom_name):
    return receptor_atom_count + name_to_index[atom_name]


c12_index = combined_index("C12")
n6_combined_index = combined_index("N6")
h17_combined_index = combined_index("H17")
h18_combined_index = combined_index("H18")

# Rotation axis: C12 -> N6.
axis_start = base_positions[c12_index]
axis_end = base_positions[n6_combined_index]

rotation_axis = axis_end - axis_start
rotation_axis /= np.linalg.norm(rotation_axis)

n6_origin = base_positions[n6_combined_index].copy()


def rotate_about_axis(point, origin, axis, angle_degrees):
    """Rotate a point around an axis passing through origin."""

    angle = math.radians(angle_degrees)

    vector = point - origin

    rotated = (
        vector * math.cos(angle)
        + np.cross(axis, vector) * math.sin(angle)
        + axis * np.dot(axis, vector) * (1.0 - math.cos(angle))
    )

    return origin + rotated


# One OpenMM context is reused for all starting orientations.
integrator = mm.VerletIntegrator(
    1.0 * mm_unit.femtoseconds
)

simulation = app.Simulation(
    modeller.topology,
    system,
    integrator
)

# Twelve orientations covering a full 360-degree rotation.
starting_angles = list(range(0, 360, 30))

multistart_candidates = []

print("Starting orientations:", starting_angles)
print("Number of optimization runs:", len(starting_angles))

for run_number, angle in enumerate(starting_angles, start=1):

    # Start each run from the same original coordinates.
    start_positions = base_positions.copy()

    # Rotate both N6 hydrogens together around C12-N6.
    start_positions[h17_combined_index] = rotate_about_axis(
        base_positions[h17_combined_index],
        n6_origin,
        rotation_axis,
        angle
    )

    start_positions[h18_combined_index] = rotate_about_axis(
        base_positions[h18_combined_index],
        n6_origin,
        rotation_axis,
        angle
    )

    # Reset the OpenMM system to this starting orientation.
    simulation.context.setPositions(
        start_positions * mm_unit.angstrom
    )

    initial_state = simulation.context.getState(
        getEnergy=True
    )

    initial_energy = (
        initial_state.getPotentialEnergy().value_in_unit(
            mm_unit.kilocalories_per_mole
        )
    )

    # Minimize all mobile ligand hydrogens.
    mm.LocalEnergyMinimizer.minimize(
        simulation.context,
        tolerance=10 * mm_unit.kilojoule_per_mole / mm_unit.nanometer,
        maxIterations=2000
    )

    final_state = simulation.context.getState(
        getEnergy=True,
        getPositions=True
    )

    final_energy = (
        final_state.getPotentialEnergy().value_in_unit(
            mm_unit.kilocalories_per_mole
        )
    )

    final_positions = final_state.getPositions(
        asNumpy=True
    ).value_in_unit(mm_unit.angstrom)

    final_positions = np.array(final_positions, dtype=float)

    # Extract this run's ligand coordinates.
    ligand_coordinates = final_positions[
        receptor_atom_count:
        receptor_atom_count + ligand_atom_count
    ]

    candidate_coordinates = {
        name: ligand_coordinates[index].copy()
        for index, name in enumerate(ATOM_NAMES)
    }

    candidate = {
        "run": run_number,
        "starting_angle": angle,
        "initial_energy": initial_energy,
        "final_energy": final_energy,
        "coordinates": candidate_coordinates
    }

    multistart_candidates.append(candidate)

    print(
        f"Run {run_number:02d} | "
        f"rotation={angle:3d} deg | "
        f"initial={initial_energy:12.4f} | "
        f"final={final_energy:12.4f} kcal/mol"
    )


# ------------------------------------------------------------
# Select the lowest-energy candidate.
# This selection is based on energy, not pharmacophore score.
# ------------------------------------------------------------

best_candidate = min(
    multistart_candidates,
    key=lambda item: item["final_energy"]
)

optimized = best_candidate["coordinates"]

print("\n========================================")
print("MULTI-START ENERGY SUMMARY")
print("========================================")

print(
    "Lowest-energy run:",
    best_candidate["run"]
)

print(
    "Starting rotation:",
    best_candidate["starting_angle"],
    "degrees"
)

print(
    f"Lowest final energy: "
    f"{best_candidate['final_energy']:.4f} kcal/mol"
)

print("\nAll candidate energies:")

for candidate in sorted(
    multistart_candidates,
    key=lambda item: item["final_energy"]
):
    print(
        f"Run {candidate['run']:02d} | "
        f"{candidate['starting_angle']:3d} deg | "
        f"{candidate['final_energy']:.4f} kcal/mol"
    )

print("\nLowest-energy optimized N6 coordinates:")

for name in ("N6", "H17", "H18"):
    print(name, np.round(optimized[name], 3))

print("\nMulti-start receptor-aware optimization complete.")


print("\nReceptor-aware hydrogen optimization complete.")

# ============================================================
# EXPORT STRUCTURES FOR PYMOL
# ============================================================

output_dir = ROOT / "docking" / "results"
output_dir.mkdir(parents=True, exist_ok=True)


def export_pose(pose, filename):
    export_mol = Chem.Mol(mol)
    export_conf = export_mol.GetConformer()

    for index, atom_name in enumerate(ATOM_NAMES):
        if atom_name not in pose:
            continue

        export_conf.SetAtomPosition(
            index,
            tuple(float(v) for v in pose[atom_name])
        )

    output_path = output_dir / filename
    Chem.MolToPDBFile(export_mol, str(output_path))

    print("Exported:", output_path)


export_pose(native, "FBX_native_pose.pdb")
export_pose(mode2, "FBX_mode2_pose.pdb")
export_pose(optimized, "FBX_mode2_Hoptimized.pdb")

print("\nOptimized N6 and hydrogen coordinates:")
for name in ("N6", "H17", "H18"):
    print(name, np.round(optimized[name], 3))


print("\nOptimized N6 and hydrogen coordinates:")
for name in ("N6", "H17", "H18"):
    print(f"{name:4s}", np.round(optimized[name], 3))


# ------------------------------------------------------------
# Compare F305 geometry before and after hydrogen optimization.
# ------------------------------------------------------------

print("\nF305 hydrogen-bond geometry comparison:")

for pose_name, pose in (
    ("Native", native),
    ("Mode 2", mode2),
    ("Optimized", optimized)
):
    print(f"\n{pose_name}:")

    for hydrogen in ("H17", "H18"):
        print_geometry(
            hydrogen,
            pose["N6"],
            pose[hydrogen],
            f305_o
        )


# ------------------------------------------------------------
# Confirm that heavy atoms did not move during optimization.
# ------------------------------------------------------------

print("\nHeavy-atom coordinate preservation:")

heavy_displacements = []

for atom_index, atom_name in enumerate(ATOM_NAMES):
    atom = mol.GetAtomWithIdx(atom_index)

    if atom.GetAtomicNum() <= 1:
        continue

    displacement = distance(
        mode2[atom_name],
        optimized[atom_name]
    )

    heavy_displacements.append(displacement)

print(
    "Maximum heavy-atom displacement:",
    f"{max(heavy_displacements):.8f} A"
)


# ============================================================
# FINAL FOUR-FEATURE PHARMACOPHORE COMPARISON
# Native vs Mode 2 vs hydrogen-optimized Mode 2
# ============================================================

print("\n\n========================================")
print("FOUR-FEATURE PHARMACOPHORE COMPARISON")
print("========================================")

# Retrieve receptor atoms from the same PDBQT used for docking.
parser = PDBParser(QUIET=True)
receptor_structure = parser.get_structure(
    "receptor",
    str(RECEPTOR_FILE)
)


def get_receptor_atom(chain_id, residue_number, residue_name, atom_name):
    for atom in receptor_structure.get_atoms():
        residue = atom.get_parent()
        chain = residue.get_parent()

        if (
            chain.id == chain_id
            and residue.id[1] == residue_number
            and residue.resname == residue_name
            and atom.get_name() == atom_name
        ):
            return np.array(atom.coord)

    raise RuntimeError(
        f"Missing receptor atom: {chain_id} "
        f"{residue_name}{residue_number} {atom_name}"
    )


# Receptor feature coordinates.
w236_ne1 = get_receptor_atom("A", 236, "TRP", "NE1")
w236_he1 = get_receptor_atom("A", 236, "TRP", "HE1")

s303_og = get_receptor_atom("B", 303, "SER", "OG")
l299_o = get_receptor_atom("B", 299, "LEU", "O")
f305_o = get_receptor_atom("A", 305, "PHE", "O")


def feature_result(donor, hydrogen, acceptor):
    da = distance(donor, acceptor)
    ha = distance(hydrogen, acceptor)
    angle = dha_angle(donor, hydrogen, acceptor)

    passed = (
        da <= 3.5
        and ha <= 2.6
        and angle >= 120.0
    )

    return {
        "DA": da,
        "HA": ha,
        "angle": angle,
        "pass": passed
    }


def show_feature(label, donor, hydrogen, acceptor):
    result = feature_result(donor, hydrogen, acceptor)

    print(
        f"{label:12s} "
        f"D-A={result['DA']:.3f} A  "
        f"H-A={result['HA']:.3f} A  "
        f"angle={result['angle']:.2f} deg  "
        f"{'PASS' if result['pass'] else 'FAIL'}"
    )

    return result


def evaluate_pose(pose_name, pose):
    print(f"\n\n--- {pose_name} ---")

    # W236: receptor donor NE1-HЕ1 to ligand oxygen.
    w236_results = []

    for oxygen in ("O2", "O3"):
        result = feature_result(
            w236_ne1,
            w236_he1,
            pose[oxygen]
        )
        w236_results.append((oxygen, result))

    best_w236 = max(
        w236_results,
        key=lambda item: (
            item[1]["pass"],
            -item[1]["DA"],
            -item[1]["HA"]
        )
    )

    oxygen_name, result = best_w236

    print(
        f"W236 ({oxygen_name}): "
        f"D-A={result['DA']:.3f} A  "
        f"H-A={result['HA']:.3f} A  "
        f"angle={result['angle']:.2f} deg  "
        f"{'PASS' if result['pass'] else 'FAIL'}"
    )

    # L299: ligand N5-H16 to receptor backbone O.
    l299_result = show_feature(
        "L299",
        pose["N5"],
        pose["H16"],
        l299_o
    )

    # S303 and F305: test both one-to-one N6 hydrogen assignments.
    assignments = [
        ("S303=H17, F305=H18", "H17", "H18"),
        ("S303=H18, F305=H17", "H18", "H17")
    ]

    assignment_results = []

    for assignment_name, s_h, f_h in assignments:
        s_result = feature_result(
            pose["N6"],
            pose[s_h],
            s303_og
        )

        f_result = feature_result(
            pose["N6"],
            pose[f_h],
            f305_o
        )

        assignment_results.append(
            (
                assignment_name,
                s_result,
                f_result
            )
        )

    # Select the assignment with the most passing features.
    # If tied, prefer the smaller total geometric violation.
    def assignment_rank(item):
        _, s_result, f_result = item

        passes = int(s_result["pass"]) + int(f_result["pass"])

        def violation(result):
            return (
                max(0, result["DA"] - 3.5)
                + max(0, result["HA"] - 2.6)
                + max(0, 120.0 - result["angle"]) / 100
            )

        total_violation = (
            violation(s_result) + violation(f_result)
        )

        return passes, -total_violation

    best_assignment = max(
        assignment_results,
        key=assignment_rank
    )

    print("\nN6 hydrogen assignment comparisons:")

    for assignment_name, s_result, f_result in assignment_results:
        print(f"\n  {assignment_name}")

        for label, result in (
            ("S303", s_result),
            ("F305", f_result)
        ):
            print(
                f"    {label}: "
                f"D-A={result['DA']:.3f} A  "
                f"H-A={result['HA']:.3f} A  "
                f"angle={result['angle']:.2f} deg  "
                f"{'PASS' if result['pass'] else 'FAIL'}"
            )

    assignment_name, s_result, f_result = best_assignment

    total_passes = (
        int(best_w236[1]["pass"])
        + int(l299_result["pass"])
        + int(s_result["pass"])
        + int(f_result["pass"])
    )

    print("\nBest one-to-one assignment:", assignment_name)
    print(f"Best total: {total_passes}/4 features")

    return {
        "W236": best_w236[1]["pass"],
        "S303": s_result["pass"],
        "L299": l299_result["pass"],
        "F305": f_result["pass"],
        "total": total_passes,
        "assignment": assignment_name
    }


# ============================================================
# SCORE ALL MULTI-START CANDIDATES AGAINST THE PHARMACOPHORE
# ============================================================

def score_multistart_candidate(pose):

    # W236: choose the better of ligand O2 and O3.
    w236_options = [
        feature_result(w236_ne1, w236_he1, pose[oxygen])
        for oxygen in ("O2", "O3")
    ]

    w236 = max(
        w236_options,
        key=lambda result: (
            result["pass"],
            -result["DA"],
            -result["HA"]
        )
    )

    # L299.
    l299 = feature_result(
        pose["N5"],
        pose["H16"],
        l299_o
    )

    # Test both one-to-one assignments of N6 hydrogens.
    assignments = []

    for s_h, f_h in (
        ("H17", "H18"),
        ("H18", "H17")
    ):
        s303 = feature_result(
            pose["N6"],
            pose[s_h],
            s303_og
        )

        f305 = feature_result(
            pose["N6"],
            pose[f_h],
            f305_o
        )

        assignments.append((s303, f305))

    def assignment_rank(item):

        s303, f305 = item

        passes = int(s303["pass"]) + int(f305["pass"])

        def violation(result):
            return (
                max(0, result["DA"] - 3.5)
                + max(0, result["HA"] - 2.6)
                + max(0, 120.0 - result["angle"]) / 100
            )

        total_violation = (
            violation(s303) + violation(f305)
        )

        return passes, -total_violation

    best_s303, best_f305 = max(
        assignments,
        key=assignment_rank
    )

    total = (
        int(w236["pass"])
        + int(l299["pass"])
        + int(best_s303["pass"])
        + int(best_f305["pass"])
    )

    return {
        "W236": w236["pass"],
        "S303": best_s303["pass"],
        "L299": l299["pass"],
        "F305": best_f305["pass"],
        "total": total,
        "S303_HA": best_s303["HA"],
        "S303_angle": best_s303["angle"],
        "F305_HA": best_f305["HA"],
        "F305_angle": best_f305["angle"]
    }


print("\n\n========================================")
print("MULTI-START PHARMACOPHORE COMPARISON")
print("========================================")

print(
    f"{'Run':<5}"
    f"{'Rotation':<10}"
    f"{'Energy':<15}"
    f"{'W236':<8}"
    f"{'S303':<8}"
    f"{'L299':<8}"
    f"{'F305':<8}"
    f"{'Total':<8}"
)

multistart_scores = []

for candidate in multistart_candidates:

    result = score_multistart_candidate(
        candidate["coordinates"]
    )

    candidate["pharmacophore"] = result
    multistart_scores.append((candidate, result))

    def status(value):
        return "PASS" if value else "FAIL"

    print(
        f"{candidate['run']:<5}"
        f"{candidate['starting_angle']:<10}"
        f"{candidate['final_energy']:<15.3f}"
        f"{status(result['W236']):<8}"
        f"{status(result['S303']):<8}"
        f"{status(result['L299']):<8}"
        f"{status(result['F305']):<8}"
        f"{result['total']}/4"
    )

# Check whether any candidate recovers both native N6 interactions.
joint_recovery = [
    (candidate, result)
    for candidate, result in multistart_scores
    if result["S303"] and result["F305"]
]

print("\nCandidates recovering S303 and F305 simultaneously:")

if joint_recovery:
    for candidate, result in joint_recovery:
        print(
            f"Run {candidate['run']} | "
            f"rotation={candidate['starting_angle']} deg | "
            f"energy={candidate['final_energy']:.4f} kcal/mol | "
            f"S303 H-A={result['S303_HA']:.3f} A, "
            f"angle={result['S303_angle']:.2f} deg | "
            f"F305 H-A={result['F305_HA']:.3f} A, "
            f"angle={result['F305_angle']:.2f} deg"
        )
else:
    print("None of the 12 candidates passed both features.")


# Evaluate the three coordinate sets.
native_summary = evaluate_pose("NATIVE EXPERIMENTAL", native)
mode2_summary = evaluate_pose("DOCKED MODE 2", mode2)
optimized_summary = evaluate_pose("HYDROGEN-OPTIMIZED MODE 2", optimized)


# Final summary table.
print("\n\n========================================")
print("FINAL PHARMACOPHORE SUMMARY")
print("========================================")

print(
    f"{'Feature':<12}"
    f"{'Native':<12}"
    f"{'Mode 2':<12}"
    f"{'Optimized':<12}"
)

for feature in ("W236", "S303", "L299", "F305"):
    values = []

    for summary in (
        native_summary,
        mode2_summary,
        optimized_summary
    ):
        values.append(
            "PASS" if summary[feature] else "FAIL"
        )

    print(
        f"{feature:<12}"
        f"{values[0]:<12}"
        f"{values[1]:<12}"
        f"{values[2]:<12}"
    )

print(
    f"\nTotal features: "
    f"{native_summary['total']}/4 native, "
    f"{mode2_summary['total']}/4 Mode 2, "
    f"{optimized_summary['total']}/4 optimized"
)

print("\nDiagnostic complete.")


