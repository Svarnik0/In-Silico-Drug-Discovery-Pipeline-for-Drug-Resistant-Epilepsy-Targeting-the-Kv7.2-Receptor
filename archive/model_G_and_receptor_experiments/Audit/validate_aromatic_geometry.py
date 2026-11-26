
from pathlib import Path
import ast
import math

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
POSE_DIR = ROOT / "docking" / "results" / "pore_7CR2" / "poses"
RECEPTOR_FILE = ROOT / "docking" / "receptors" / "pore_7CR2_receptor_H.pdb"
POSE_FEATURE_FILE = (
    ROOT / "reports" / "structural_interaction_fingerprints_pose_level.csv"
)

OUT_RECORDS = ROOT / "reports" / "aromatic_geometry_validation_records_v2.csv"
OUT_SUMMARY = ROOT / "reports" / "aromatic_geometry_validation_summary_v2.csv"
OUT_TEXT = ROOT / "reports" / "aromatic_geometry_validation_summary_v2.txt"

CENTROID_CUTOFF = 5.5
RING_BOND_DISTANCE = 1.90
MIN_RING_ATOMS = 5
MAX_RING_ATOMS = 6

# Protein aromatic ring atom definitions.
PROTEIN_RINGS = {
    "PHE": ["CG", "CD1", "CD2", "CE1", "CE2", "CZ"],
    "TYR": ["CG", "CD1", "CD2", "CE1", "CE2", "CZ"],
    "TRP": ["CD2", "CE2", "CE3", "CZ2", "CZ3", "CH2"],
    "HIS": ["CG", "ND1", "CD2", "CE1", "NE2"],
}


def parse_cell(value):
    if not isinstance(value, str) or not value.strip():
        return []
    try:
        result = ast.literal_eval(value)
        return result if isinstance(result, list) else []
    except (ValueError, SyntaxError):
        return []


def load_protein_atoms(path):
    """Read protein coordinates from the receptor PDB."""
    residues = {}

    with open(path, "r", errors="replace") as handle:
        for line in handle:
            if not line.startswith(("ATOM  ", "HETATM")):
                continue

            atom_name = line[12:16].strip()
            resname = line[17:20].strip()
            chain = line[21].strip()
            try:
                resnum = int(line[22:26])
                xyz = np.array([
                    float(line[30:38]),
                    float(line[38:46]),
                    float(line[46:54]),
                ])
            except ValueError:
                continue

            element = line[76:78].strip().upper()
            if element not in ("C", "N"):
                continue

            key = (chain, resname, resnum)
            residues.setdefault(key, {})[atom_name] = xyz

    return residues


def load_ligand_models(path):
    """
    Read ligand PDBQT models.
    Atom indices are the zero-based ATOM-record order within each MODEL.
    """
    models = []
    current = []
    in_model = False

    with open(path, "r", errors="replace") as handle:
        for line in handle:
            if line.startswith("MODEL"):
                if current:
                    models.append(current)
                current = []
                in_model = True
                continue

            if line.startswith("ENDMDL"):
                if current:
                    models.append(current)
                current = []
                in_model = False
                continue

            if line.startswith(("ATOM  ", "HETATM")):
                try:
                    xyz = np.array([
                        float(line[30:38]),
                        float(line[38:46]),
                        float(line[46:54]),
                    ])
                except ValueError:
                    continue

                atom_type = line.split()[-1].upper()
                current.append({
                    "xyz": xyz,
                    "type": atom_type,
                    "name": line[12:16].strip(),
                })

    if current:
        models.append(current)

    return models


def ring_geometry(coords):
    """Return centroid and best-fit plane normal using SVD."""
    coords = np.asarray(coords, dtype=float)

    if len(coords) < 3:
        return None, None

    centroid = coords.mean(axis=0)
    centered = coords - centroid

    try:
        _, _, vh = np.linalg.svd(centered, full_matrices=False)
        normal = vh[-1]
        norm = np.linalg.norm(normal)
        if norm < 1e-10:
            return None, None
        normal = normal / norm
    except np.linalg.LinAlgError:
        return None, None

    return centroid, normal


def ligand_ring_topology(atom_records, ring_indices):
    """
    Geometry-only topology check.

    This checks aromatic atom types, connectivity, and approximate cycle
    closure. It does NOT establish bond orders or definitive chemical
    aromaticity.
    """
    indices = [int(i) for i in ring_indices]

    if len(indices) < MIN_RING_ATOMS or len(indices) > MAX_RING_ATOMS:
        return False, "noncanonical_ring_size"

    if len(set(indices)) != len(indices):
        return False, "duplicate_atom_indices"

    if min(indices) < 0 or max(indices) >= len(atom_records):
        return False, "atom_index_out_of_range"

    selected = [atom_records[i] for i in indices]

    if any(atom["type"] not in ("A", "NA") for atom in selected):
        return False, "nonaromatic_pdbqt_atom_type"

    coords = np.array([atom["xyz"] for atom in selected])

    n = len(coords)
    adjacency = [[] for _ in range(n)]

    for i in range(n):
        for j in range(i + 1, n):
            distance = np.linalg.norm(coords[i] - coords[j])
            if distance <= RING_BOND_DISTANCE:
                adjacency[i].append(j)
                adjacency[j].append(i)

    # All selected atoms should belong to one connected component.
    visited = set()
    stack = [0]

    while stack:
        node = stack.pop()
        if node in visited:
            continue
        visited.add(node)
        stack.extend(adjacency[node])

    if len(visited) != n:
        return False, "disconnected_atom_cluster"

    if any(len(neighbors) < 2 for neighbors in adjacency):
        return False, "ring_atom_degree_below_two"

    edge_count = sum(len(x) for x in adjacency) // 2
    cycle_rank = edge_count - n + 1

    if cycle_rank != 1:
        return False, "not_single_simple_cycle"

    # Quantify how planar the selected atoms are.
    centroid, normal = ring_geometry(coords)
    if centroid is None:
        return False, "plane_fit_failed"

    deviations = np.abs((coords - centroid) @ normal)
    max_deviation = float(deviations.max())

    if max_deviation > 0.35:
        return False, "nonplanar_ring_geometry"

    return True, f"geometry_consistent_max_plane_dev_{max_deviation:.3f}A"


def get_protein_ring(protein, residue):
    if not isinstance(residue, (list, tuple)) or len(residue) < 3:
        return None

    chain, resname, resnum = residue[0], residue[1], residue[2]

    try:
        key = (str(chain), str(resname), int(resnum))
    except (ValueError, TypeError):
        return None

    atoms = protein.get(key)
    if atoms is None or resname not in PROTEIN_RINGS:
        return None

    required = PROTEIN_RINGS[resname]

    if not all(name in atoms for name in required):
        return None

    return np.array([atoms[name] for name in required])


def validate_interaction(atom_records, interaction, protein):
    ring_indices = interaction.get("ligand_ring_atoms", [])
    residue = interaction.get("protein_residue")

    result = {
        "protein_residue": str(residue),
        "recorded_centroid_distance_A": interaction.get(
            "centroid_distance_A"
        ),
        "recorded_geometry": interaction.get("geometry"),
        "recorded_ring_normal_angle_deg": interaction.get(
            "ring_normal_angle_deg"
        ),
        "n_ligand_ring_atoms": len(ring_indices),
    }

    valid, reason = ligand_ring_topology(atom_records, ring_indices)
    result["ligand_ring_geometry_valid"] = valid
    result["ligand_ring_validation"] = reason

    if not valid:
        result["validation_status"] = "ligand_ring_failed"
        return result

    ligand_coords = np.array([
        atom_records[int(i)]["xyz"] for i in ring_indices
    ])

    ligand_centroid, ligand_normal = ring_geometry(ligand_coords)

    protein_coords = get_protein_ring(protein, residue)

    if protein_coords is None:
        result["validation_status"] = "protein_ring_atoms_missing"
        return result

    protein_centroid, protein_normal = ring_geometry(protein_coords)

    if protein_centroid is None:
        result["validation_status"] = "protein_plane_fit_failed"
        return result

    vector = protein_centroid - ligand_centroid
    centroid_distance = float(np.linalg.norm(vector))

    cosine = abs(float(np.dot(ligand_normal, protein_normal)))
    cosine = np.clip(cosine, 0.0, 1.0)
    angle = math.degrees(math.acos(cosine))

    # Resolve centroid vector into components relative to ligand plane.
    vertical_separation = abs(float(np.dot(vector, ligand_normal)))
    lateral_offset = float(np.linalg.norm(
        vector - np.dot(vector, ligand_normal) * ligand_normal
    ))

    # For edge-to-face arrangements, measure how close the ligand
    # centroid is to the protein ring plane and its projected offset.
    protein_plane_separation = abs(float(
        np.dot(ligand_centroid - protein_centroid, protein_normal)
    ))

    protein_plane_projection = (
        ligand_centroid
        - np.dot(ligand_centroid - protein_centroid, protein_normal)
        * protein_normal
    )

    protein_plane_lateral_offset = float(np.linalg.norm(
        protein_plane_projection - protein_centroid
    ))

    result.update({
        "recomputed_centroid_distance_A": centroid_distance,
        "ring_normal_angle_deg": angle,
        "parallel_plane_separation_A": vertical_separation,
        "parallel_lateral_offset_A": lateral_offset,
        "ligand_to_protein_plane_distance_A": protein_plane_separation,
        "protein_plane_lateral_offset_A": protein_plane_lateral_offset,
    })

    if centroid_distance > CENTROID_CUTOFF:
        classification = "outside_centroid_cutoff"
    elif angle <= 30:
        if vertical_separation <= 5.0 and lateral_offset <= 2.5:
            classification = "parallel_displaced_plausible"
        elif vertical_separation <= 5.0:
            classification = "parallel_but_large_lateral_offset"
        else:
            classification = "parallel_but_large_plane_separation"
    elif angle >= 60:
        if protein_plane_separation <= 4.0:
            classification = "edge_to_face_candidate"
        else:
            classification = "edge_or_t_but_plane_separation_large"
    else:
        classification = "intermediate_orientation"

    result["recomputed_geometry_class"] = classification

    # Compare old and recomputed centroid distances.
    try:
        old_distance = float(result["recorded_centroid_distance_A"])
        result["centroid_distance_difference_A"] = abs(
            old_distance - centroid_distance
        )
    except (ValueError, TypeError):
        result["centroid_distance_difference_A"] = np.nan

    result["validation_status"] = "geometry_recomputed"
    return result


def main():
    print("AROMATIC GEOMETRY VALIDATION")
    print("=" * 60)

    for path in (POSE_FEATURE_FILE, RECEPTOR_FILE, POSE_DIR):
        if not path.exists():
            raise FileNotFoundError(path)

    poses = pd.read_csv(POSE_FEATURE_FILE, low_memory=False)
    protein = load_protein_atoms(RECEPTOR_FILE)

    print(f"Pose records: {len(poses)}")
    print(f"Protein residues loaded: {len(protein)}")

    output = []
    missing_pose_files = 0
    missing_pose_models = 0

    # Cache parsed ligand models so each file is read only once.
    model_cache = {}

    for row in poses.itertuples(index=False):
        compound_id = str(row.compound_id)
        pose_index = int(row.pose_index) - 1

        pose_file = POSE_DIR / f"{compound_id}.pdbqt"

        if not pose_file.exists():
            missing_pose_files += 1
            continue

        if pose_file not in model_cache:
            model_cache[pose_file] = load_ligand_models(pose_file)

        models = model_cache[pose_file]

        if pose_index < 0 or pose_index >= len(models):
            missing_pose_models += 1
            continue

        atom_records = models[pose_index]
        interactions = parse_cell(row.aromatic_interactions)

        for interaction_number, interaction in enumerate(interactions):
            if not isinstance(interaction, dict):
                continue

            result = validate_interaction(
                atom_records, interaction, protein
            )

            result.update({
                "compound_id": compound_id,
                "pose_index": pose_index,
                "interaction_number": interaction_number,
                "kind": getattr(row, "kind", None),
                "fold": getattr(row, "fold", None),
                "vina_score": getattr(row, "vina_score", np.nan),
            })

            output.append(result)

    records = pd.DataFrame(output)

    if records.empty:
        raise RuntimeError(
            "No aromatic records were validated. Check pose filenames, "
            "pose indexing, and CSV columns."
        )

    records.to_csv(OUT_RECORDS, index=False)

    summary = (
        records.groupby(
            ["validation_status", "recomputed_geometry_class"],
            dropna=False
        )
        .size()
        .reset_index(name="n_interactions")
        .sort_values("n_interactions", ascending=False)
    )

    summary.to_csv(OUT_SUMMARY, index=False)

    status_counts = records["validation_status"].value_counts()
    class_counts = records["recomputed_geometry_class"].value_counts(
        dropna=False
    )

    lines = [
        "AROMATIC GEOMETRY VALIDATION SUMMARY",
        "=" * 55,
        f"Validated interaction records: {len(records)}",
        f"Compounds represented: {records['compound_id'].nunique()}",
        f"Pose files missing: {missing_pose_files}",
        f"Pose models missing: {missing_pose_models}",
        "",
        "VALIDATION STATUS",
        status_counts.to_string(),
        "",
        "RECOMPUTED GEOMETRY CLASS",
        class_counts.to_string(),
        "",
        "LIGAND RING GEOMETRY",
        records["ligand_ring_validation"].value_counts(
            dropna=False
        ).to_string(),
        "",
        "Centroid distance difference (recorded vs recomputed):",
        records["centroid_distance_difference_A"].describe().to_string(),
        "",
        "Important: this is a geometric consistency audit, not a complete",
        "bond-order-aware aromaticity assignment or experimental validation.",
    ]

    OUT_TEXT.write_text("\n".join(lines), encoding="utf-8")

    print("\nVALIDATION STATUS")
    print(status_counts.to_string())

    print("\nRECOMPUTED GEOMETRY CLASS")
    print(class_counts.to_string())

    print("\nLIGAND RING GEOMETRY")
    print(records["ligand_ring_validation"].value_counts().to_string())

    print("\nWrote:")
    print(OUT_RECORDS)
    print(OUT_SUMMARY)
    print(OUT_TEXT)


if __name__ == "__main__":
    main()
