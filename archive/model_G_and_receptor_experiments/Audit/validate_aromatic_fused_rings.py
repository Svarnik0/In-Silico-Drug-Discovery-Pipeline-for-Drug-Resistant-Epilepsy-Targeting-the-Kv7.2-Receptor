
from pathlib import Path
import math

import numpy as np
import pandas as pd

import validate_aromatic_geometry as base


ROOT = Path(__file__).resolve().parents[1]
POSE_FEATURE_FILE = (
    ROOT / "reports" / "structural_interaction_fingerprints_pose_level.csv"
)

OUT_CYCLES = ROOT / "reports" / "aromatic_fused_ring_cycles.csv"
OUT_SUMMARY = ROOT / "reports" / "aromatic_fused_ring_summary.csv"
OUT_TEXT = ROOT / "reports" / "aromatic_fused_ring_summary.txt"

BOND_DISTANCE = 1.90
MIN_CYCLE_SIZE = 5
MAX_CYCLE_SIZE = 6
MAX_PLANE_DEVIATION = 0.35
CENTROID_CUTOFF = 5.5


def canonical_cycle(cycle):
    """Canonicalize a cycle independent of start atom and direction."""
    cycle = tuple(cycle)
    variants = []

    for seq in (cycle, tuple(reversed(cycle))):
        for i in range(len(seq)):
            variants.append(seq[i:] + seq[:i])

    return min(variants)


def find_aromatic_cycles(atom_records, atom_indices):
    """
    Find simple 5- and 6-membered cycles in an aromatic atom group.

    Atom indices are PDBQT atom-record indices. This is a coordinate-based
    connectivity approximation, not a replacement for bond-order-aware
    molecular graph perception.
    """
    indices = sorted(set(int(i) for i in atom_indices))

    if len(indices) < MIN_CYCLE_SIZE:
        return [], "too_few_atoms"

    if min(indices) < 0 or max(indices) >= len(atom_records):
        return [], "atom_index_out_of_range"

    if any(atom_records[i]["type"] not in ("A", "NA") for i in indices):
        return [], "nonaromatic_atom_type_in_group"

    coords = {i: atom_records[i]["xyz"] for i in indices}

    adjacency = {i: set() for i in indices}

    for pos, i in enumerate(indices):
        for j in indices[pos + 1:]:
            distance = float(np.linalg.norm(coords[i] - coords[j]))
            if distance <= BOND_DISTANCE:
                adjacency[i].add(j)
                adjacency[j].add(i)

    cycles = set()

    # DFS: require start to be the smallest index in each cycle.
    for start in indices:
        stack = [(start, [start])]

        while stack:
            current, path = stack.pop()

            if len(path) > MAX_CYCLE_SIZE:
                continue

            for neighbor in adjacency[current]:
                if neighbor == start and len(path) in (
                    MIN_CYCLE_SIZE, MAX_CYCLE_SIZE
                ):
                    cycles.add(canonical_cycle(path))
                    continue

                if neighbor <= start or neighbor in path:
                    continue

                if len(path) < MAX_CYCLE_SIZE:
                    stack.append((neighbor, path + [neighbor]))

    valid = []
    for cycle in sorted(cycles):
        ring_coords = np.array([coords[i] for i in cycle])
        centroid, normal = base.ring_geometry(ring_coords)

        if centroid is None:
            continue

        deviations = np.abs((ring_coords - centroid) @ normal)
        max_deviation = float(deviations.max())

        if max_deviation <= MAX_PLANE_DEVIATION:
            valid.append({
                "atom_indices": list(cycle),
                "ring_size": len(cycle),
                "centroid": centroid,
                "normal": normal,
                "max_plane_deviation_A": max_deviation,
            })

    if valid:
        return valid, "constituent_cycles_found"

    if cycles:
        return [], "cycles_found_but_nonplanar"

    return [], "no_5_or_6_member_cycle_found"


def classify_cycle(cycle, protein_coords):
    protein_centroid, protein_normal = base.ring_geometry(protein_coords)

    if protein_centroid is None:
        return {"geometry_class": "protein_plane_fit_failed"}

    ligand_centroid = cycle["centroid"]
    ligand_normal = cycle["normal"]

    vector = protein_centroid - ligand_centroid
    distance = float(np.linalg.norm(vector))

    cosine = abs(float(np.dot(ligand_normal, protein_normal)))
    angle = math.degrees(math.acos(np.clip(cosine, 0.0, 1.0)))

    vertical = abs(float(np.dot(vector, ligand_normal)))
    lateral = float(np.linalg.norm(
        vector - np.dot(vector, ligand_normal) * ligand_normal
    ))

    protein_plane_distance = abs(float(
        np.dot(ligand_centroid - protein_centroid, protein_normal)
    ))

    protein_projection = (
        ligand_centroid
        - np.dot(ligand_centroid - protein_centroid, protein_normal)
        * protein_normal
    )

    protein_lateral = float(np.linalg.norm(
        protein_projection - protein_centroid
    ))

    if distance > CENTROID_CUTOFF:
        geometry_class = "outside_cycle_centroid_cutoff"
    elif angle <= 30:
        if vertical <= 5.0 and lateral <= 2.5:
            geometry_class = "parallel_displaced_plausible"
        elif vertical <= 5.0:
            geometry_class = "parallel_large_lateral_offset"
        else:
            geometry_class = "parallel_large_plane_separation"
    elif angle >= 60:
        if protein_plane_distance <= 4.0:
            geometry_class = "edge_to_face_candidate"
        else:
            geometry_class = "edge_or_t_large_plane_separation"
    else:
        geometry_class = "intermediate_orientation"

    return {
        "cycle_centroid_distance_A": distance,
        "ring_normal_angle_deg": angle,
        "parallel_plane_separation_A": vertical,
        "parallel_lateral_offset_A": lateral,
        "ligand_to_protein_plane_distance_A": protein_plane_distance,
        "protein_plane_lateral_offset_A": protein_lateral,
        "geometry_class": geometry_class,
    }


def main():
    print("FUSED AROMATIC RING VALIDATION")
    print("=" * 60)

    for path in (
        POSE_FEATURE_FILE,
        base.RECEPTOR_FILE,
        base.POSE_DIR,
    ):
        if not path.exists():
            raise FileNotFoundError(path)

    poses = pd.read_csv(POSE_FEATURE_FILE, low_memory=False)
    protein = base.load_protein_atoms(base.RECEPTOR_FILE)

    model_cache = {}
    cycle_rows = []
    group_rows = []

    missing_files = 0
    missing_models = 0
    interaction_groups = 0

    for row in poses.itertuples(index=False):
        compound_id = str(row.compound_id)
        pose_index = int(row.pose_index) - 1

        pose_file = base.POSE_DIR / f"{compound_id}.pdbqt"

        if not pose_file.exists():
            missing_files += 1
            continue

        if pose_file not in model_cache:
            model_cache[pose_file] = base.load_ligand_models(pose_file)

        models = model_cache[pose_file]

        if pose_index < 0 or pose_index >= len(models):
            missing_models += 1
            continue

        atoms = models[pose_index]
        interactions = base.parse_cell(row.aromatic_interactions)

        for interaction_number, interaction in enumerate(interactions):
            if not isinstance(interaction, dict):
                continue

            interaction_groups += 1

            indices = interaction.get("ligand_ring_atoms", [])
            residue = interaction.get("protein_residue")

            cycles, status = find_aromatic_cycles(atoms, indices)

            group_info = {
                "compound_id": compound_id,
                "pose_index": pose_index,
                "interaction_number": interaction_number,
                "protein_residue": str(residue),
                "n_group_atoms": len(indices),
                "n_constituent_cycles": len(cycles),
                "cycle_search_status": status,
                "recorded_group_centroid_distance_A":
                    interaction.get("centroid_distance_A"),
            }
            group_rows.append(group_info)

            protein_coords = base.get_protein_ring(protein, residue)

            for cycle_number, cycle in enumerate(cycles):
                result = {
                    **group_info,
                    "cycle_number": cycle_number,
                    "cycle_atom_indices": str(cycle["atom_indices"]),
                    "cycle_size": cycle["ring_size"],
                    "max_plane_deviation_A":
                        cycle["max_plane_deviation_A"],
                }

                if protein_coords is None:
                    result["geometry_class"] = "protein_ring_atoms_missing"
                else:
                    result.update(classify_cycle(cycle, protein_coords))

                cycle_rows.append(result)

    groups = pd.DataFrame(group_rows)
    cycles = pd.DataFrame(cycle_rows)

    if groups.empty:
        raise RuntimeError("No aromatic interaction groups were processed.")

    groups.to_csv(OUT_SUMMARY, index=False)
    cycles.to_csv(OUT_CYCLES, index=False)

    status_counts = groups["cycle_search_status"].value_counts()
    size_counts = groups["n_group_atoms"].value_counts().sort_index()

    if not cycles.empty:
        geometry_counts = cycles["geometry_class"].value_counts()
        cycle_size_counts = cycles["cycle_size"].value_counts().sort_index()
    else:
        geometry_counts = pd.Series(dtype=int)
        cycle_size_counts = pd.Series(dtype=int)

    lines = [
        "FUSED AROMATIC RING VALIDATION",
        "=" * 55,
        f"Pose CSV rows: {len(poses)}",
        f"Interaction groups processed: {interaction_groups}",
        f"Groups with constituent cycles: "
        f"{int((groups.n_constituent_cycles > 0).sum())}",
        f"Total constituent cycles: {len(cycles)}",
        f"Missing pose files: {missing_files}",
        f"Missing pose models: {missing_models}",
        "",
        "CYCLE SEARCH STATUS",
        status_counts.to_string(),
        "",
        "ORIGINAL GROUP SIZES",
        size_counts.to_string(),
        "",
        "CONSTITUENT CYCLE SIZES",
        cycle_size_counts.to_string(),
        "",
        "GEOMETRY CLASSIFICATIONS",
        geometry_counts.to_string(),
        "",
        "Interpretation: cycles are inferred from PDBQT atom types and",
        "coordinate distances. These are candidate ring geometries, not",
        "definitive bond-order-aware aromaticity assignments.",
    ]

    OUT_TEXT.write_text("\n".join(lines), encoding="utf-8")

    print("\nCYCLE SEARCH STATUS")
    print(status_counts.to_string())

    print("\nCONSTITUENT CYCLE SIZES")
    print(cycle_size_counts.to_string())

    print("\nGEOMETRY CLASSIFICATIONS")
    print(geometry_counts.to_string())

    print("\nWrote:")
    print(OUT_CYCLES)
    print(OUT_SUMMARY)
    print(OUT_TEXT)


if __name__ == "__main__":
    main()
