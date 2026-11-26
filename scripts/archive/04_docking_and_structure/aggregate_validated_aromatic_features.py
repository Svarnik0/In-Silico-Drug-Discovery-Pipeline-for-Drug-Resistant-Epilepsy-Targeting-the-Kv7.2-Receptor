
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = next(p for p in Path(__file__).resolve().parents if (p / "scripts" / "common.py").exists())
REPORTS = ROOT / "reports"

CYCLE_FILE = REPORTS / "aromatic_fused_ring_cycles.csv"
GROUP_FILE = REPORTS / "aromatic_fused_ring_summary.csv"
POSE_FILE = REPORTS / "structural_interaction_fingerprints_pose_level.csv"

OUT_GROUP = REPORTS / "aromatic_validated_interaction_groups.csv"
OUT_POSE = REPORTS / "aromatic_validated_pose_features.csv"
OUT_COMPOUND = REPORTS / "aromatic_validated_compound_features.csv"
OUT_AUDIT = REPORTS / "aromatic_validated_aggregation_audit.txt"

GROUP_KEYS = [
    "compound_id",
    "pose_index",
    "interaction_number",
    "protein_residue",
]

# Fixed priority for choosing one representative cycle per interaction group.
# This is a geometric ranking, not a claim about binding energy.
GEOMETRY_PRIORITY = {
    "parallel_displaced_plausible": 0,
    "edge_to_face_candidate": 1,
    "intermediate_orientation": 2,
    "parallel_large_lateral_offset": 3,
    "edge_or_t_large_plane_separation": 4,
    "parallel_large_plane_separation": 5,
    "outside_cycle_centroid_cutoff": 6,
    "protein_ring_atoms_missing": 7,
}


def safe_mean(series):
    values = pd.to_numeric(series, errors="coerce").dropna()
    return float(values.mean()) if len(values) else np.nan


def safe_min(series):
    values = pd.to_numeric(series, errors="coerce").dropna()
    return float(values.min()) if len(values) else np.nan


def main():
    for path in (CYCLE_FILE, GROUP_FILE, POSE_FILE):
        if not path.exists():
            raise FileNotFoundError(path)

    cycles = pd.read_csv(CYCLE_FILE, low_memory=False)
    groups = pd.read_csv(GROUP_FILE, low_memory=False)
    poses = pd.read_csv(POSE_FILE, low_memory=False)

    print("AROMATIC FEATURE AGGREGATION")
    print("=" * 60)
    print("Cycle rows:", len(cycles))
    print("Original interaction groups:", len(groups))
    print("Pose rows:", len(poses))

    # Check required columns.
    for col in GROUP_KEYS:
        if col not in groups.columns or col not in cycles.columns:
            raise ValueError(f"Missing group key: {col}")

    required_cycle_cols = [
        "geometry_class",
        "cycle_centroid_distance_A",
        "ring_normal_angle_deg",
        "parallel_lateral_offset_A",
        "parallel_plane_separation_A",
        "ligand_to_protein_plane_distance_A",
        "cycle_size",
    ]
    for col in required_cycle_cols:
        if col not in cycles.columns:
            raise ValueError(f"Missing cycle column: {col}")

    # Convert numeric fields safely.
    numeric_cols = [
        "cycle_centroid_distance_A",
        "ring_normal_angle_deg",
        "parallel_lateral_offset_A",
        "parallel_plane_separation_A",
        "ligand_to_protein_plane_distance_A",
        "cycle_size",
        "max_plane_deviation_A",
    ]
    for col in numeric_cols:
        if col in cycles.columns:
            cycles[col] = pd.to_numeric(cycles[col], errors="coerce")

    # One representative cycle per original interaction group.
    cycles["geometry_priority"] = (
        cycles["geometry_class"]
        .map(GEOMETRY_PRIORITY)
        .fillna(99)
        .astype(int)
    )

    cycles = cycles.sort_values(
        GROUP_KEYS + [
            "geometry_priority",
            "cycle_centroid_distance_A",
            "max_plane_deviation_A",
        ],
        ascending=True,
        na_position="last",
    )

    best_cycles = cycles.drop_duplicates(GROUP_KEYS, keep="first").copy()

    # Keep every original group, including the 239 groups with no detected cycle.
    group_features = groups.merge(
        best_cycles[
            GROUP_KEYS
            + [
                "cycle_number",
                "cycle_size",
                "cycle_atom_indices",
                "geometry_class",
                "cycle_centroid_distance_A",
                "ring_normal_angle_deg",
                "parallel_lateral_offset_A",
                "parallel_plane_separation_A",
                "ligand_to_protein_plane_distance_A",
                "max_plane_deviation_A",
                "geometry_priority",
            ]
        ],
        on=GROUP_KEYS,
        how="left",
        validate="one_to_one",
    )

    group_features["has_validated_cycle"] = (
        group_features["n_constituent_cycles"].fillna(0) > 0
    )

    group_features["is_parallel_displaced"] = (
        group_features["geometry_class"]
        == "parallel_displaced_plausible"
    ).astype(int)

    group_features["is_edge_to_face"] = (
        group_features["geometry_class"]
        == "edge_to_face_candidate"
    ).astype(int)

    group_features["is_intermediate"] = (
        group_features["geometry_class"]
        == "intermediate_orientation"
    ).astype(int)

    group_features["is_geometrically_plausible"] = (
        group_features["geometry_class"].isin([
            "parallel_displaced_plausible",
            "edge_to_face_candidate",
        ])
    ).astype(int)

    group_features["is_within_centroid_cutoff"] = (
        pd.to_numeric(
            group_features["cycle_centroid_distance_A"],
            errors="coerce",
        ) <= 5.5
    ).astype(int)

    # Pose-level aggregation: one contribution per original group.
    pose_group = group_features.groupby(
        ["compound_id", "pose_index"],
        dropna=False,
    )

    pose_features = pose_group.agg(
        n_aromatic_interaction_groups=("interaction_number", "size"),
        n_groups_with_valid_cycle=("has_validated_cycle", "sum"),
        n_groups_parallel_displaced=("is_parallel_displaced", "sum"),
        n_groups_edge_to_face=("is_edge_to_face", "sum"),
        n_groups_intermediate=("is_intermediate", "sum"),
        n_groups_geometrically_plausible=("is_geometrically_plausible", "sum"),
        n_groups_within_centroid_cutoff=("is_within_centroid_cutoff", "sum"),
        mean_best_cycle_centroid_distance_A=(
            "cycle_centroid_distance_A", safe_mean
        ),
        min_best_cycle_centroid_distance_A=(
            "cycle_centroid_distance_A", safe_min
        ),
        mean_best_ring_normal_angle_deg=(
            "ring_normal_angle_deg", safe_mean
        ),
        mean_best_parallel_lateral_offset_A=(
            "parallel_lateral_offset_A", safe_mean
        ),
        mean_best_parallel_plane_separation_A=(
            "parallel_plane_separation_A", safe_mean
        ),
        mean_best_ligand_to_protein_plane_distance_A=(
            "ligand_to_protein_plane_distance_A", safe_mean
        ),
    ).reset_index()

    # Fractions use the number of original groups as denominator.
    denominator = pose_features["n_aromatic_interaction_groups"].replace(0, np.nan)

    pose_features["fraction_groups_with_valid_cycle"] = (
        pose_features["n_groups_with_valid_cycle"] / denominator
    )
    pose_features["fraction_groups_parallel_displaced"] = (
        pose_features["n_groups_parallel_displaced"] / denominator
    )
    pose_features["fraction_groups_edge_to_face"] = (
        pose_features["n_groups_edge_to_face"] / denominator
    )
    pose_features["fraction_groups_geometrically_plausible"] = (
        pose_features["n_groups_geometrically_plausible"] / denominator
    )

    # Add all poses, including poses with zero aromatic interaction groups.
    pose_base = poses[["compound_id", "pose_index"]].copy()
    pose_base["pose_index"] = (
        pd.to_numeric(pose_base["pose_index"], errors="raise").astype(int) - 1
    )

    pose_features = pose_base.merge(
        pose_features,
        on=["compound_id", "pose_index"],
        how="left",
        validate="one_to_one",
    )

    count_cols = [
        col for col in pose_features.columns
        if col.startswith("n_aromatic_") or col.startswith("n_groups_")
    ]
    pose_features[count_cols] = pose_features[count_cols].fillna(0)

    # Compounds: mean pose-level values and pose consistency.
    feature_cols = [
        col for col in pose_features.columns
        if col not in ("compound_id", "pose_index")
    ]

    compound_features = pose_features.groupby("compound_id").agg(
        n_pose_records=("pose_index", "count"),
        **{
            f"{col}_mean": (col, "mean")
            for col in feature_cols
            if pd.api.types.is_numeric_dtype(pose_features[col])
        },
        **{
            f"{col}_max": (col, "max")
            for col in [
                "n_groups_parallel_displaced",
                "n_groups_edge_to_face",
                "n_groups_geometrically_plausible",
            ]
        },
    ).reset_index()

    # Pose fractions: proportion of poses containing at least one group of a type.
    for source, target in [
        ("n_groups_parallel_displaced", "pose_fraction_parallel_displaced"),
        ("n_groups_edge_to_face", "pose_fraction_edge_to_face"),
        ("n_groups_geometrically_plausible", "pose_fraction_geometrically_plausible"),
        ("n_groups_with_valid_cycle", "pose_fraction_with_valid_cycle"),
    ]:
        fractions = (
            pose_features.assign(_present=pose_features[source] > 0)
            .groupby("compound_id")["_present"]
            .mean()
            .rename(target)
        )
        compound_features = compound_features.merge(
            fractions, on="compound_id", how="left", validate="one_to_one"
        )

    # Audit summary.
    n_groups = len(group_features)
    n_valid = int(group_features["has_validated_cycle"].sum())
    n_unresolved = n_groups - n_valid
    n_multi = int((group_features["n_constituent_cycles"] > 1).sum())

    lines = [
        "AROMATIC VALIDATED FEATURE AGGREGATION",
        "=" * 60,
        f"Original interaction groups: {n_groups}",
        f"Groups with >=1 constituent cycle: {n_valid}",
        f"Groups without a detected cycle: {n_unresolved}",
        f"Groups with multiple cycles: {n_multi}",
        f"Cycles retained in detailed input: {len(cycles)}",
        f"Deduplicated interaction groups: {len(group_features)}",
        f"Pose records: {len(pose_features)}",
        f"Unique compounds: {compound_features.compound_id.nunique()}",
        "",
        "SELECTED GROUP GEOMETRY",
        group_features["geometry_class"].fillna(
            "unresolved_no_cycle"
        ).value_counts().to_string(),
        "",
        "IMPORTANT:",
        "Each original ligand-group/protein-residue interaction contributes",
        "once, even when multiple constituent cycles were detected.",
        "Cycle-level records are preserved in the original detailed file.",
        "Geometry labels are exploratory geometric descriptors, not",
        "experimentally validated interaction energies.",
    ]

    group_features.to_csv(OUT_GROUP, index=False)
    pose_features.to_csv(OUT_POSE, index=False)
    compound_features.to_csv(OUT_COMPOUND, index=False)
    OUT_AUDIT.write_text("\n".join(lines), encoding="utf-8")

    print("\nDEDUPLICATION CHECK")
    print("Original groups:", n_groups)
    print("Deduplicated groups:", len(group_features))
    print("Groups with multiple cycles:", n_multi)
    print("Groups without a detected cycle:", n_unresolved)

    print("\nSELECTED GEOMETRY")
    print(
        group_features["geometry_class"]
        .fillna("unresolved_no_cycle")
        .value_counts()
        .to_string()
    )

    print("\nOUTPUTS")
    print(OUT_GROUP)
    print(OUT_POSE)
    print(OUT_COMPOUND)
    print(OUT_AUDIT)


if __name__ == "__main__":
    main()
