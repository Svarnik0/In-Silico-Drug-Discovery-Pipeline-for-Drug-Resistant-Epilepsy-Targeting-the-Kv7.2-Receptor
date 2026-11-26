
import json
from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# FILES
# ============================================================

MATCHED_PATH = Path(
    "reports/structural_fingerprint_matched_dataset.csv"
)

POSE_PATH = Path(
    "reports/structural_interaction_fingerprints_pose_level.csv"
)

OUTPUT_PATH = Path(
    "reports/diagnose_ser110_pose_records.csv"
)

FEATURE = "contact_freq_D:SER110"
RESIDUE = "D:SER110"


# ============================================================
# HELPERS
# ============================================================

def parse_json(value, default):
    """Safely parse JSON stored in a CSV cell."""

    if isinstance(value, (dict, list)):
        return value

    if value is None:
        return default

    if isinstance(value, float) and np.isnan(value):
        return default

    if not isinstance(value, str) or not value.strip():
        return default

    try:
        return json.loads(value)
    except (ValueError, TypeError):
        return default


def get_residue_distance(distance_data, residue):
    """Return a residue's minimum distance, if available."""

    if not isinstance(distance_data, dict):
        return np.nan

    value = distance_data.get(residue, np.nan)

    try:
        return float(value)
    except (TypeError, ValueError):
        return np.nan


# ============================================================
# LOAD DATA
# ============================================================

print("Loading matched compound data...")
matched = pd.read_csv(MATCHED_PATH)

print("Loading pose-level fingerprints...")
poses = pd.read_csv(POSE_PATH)

required_matched = [
    "compound_id",
    "n_ligand_heavy_atoms_mean",
    FEATURE,
]

required_pose = [
    "compound_id",
    "pose_index",
    "n_ligand_heavy_atoms",
    "contact_residues_le5A",
    "residue_min_distances_A",
]

missing_matched = [
    column for column in required_matched
    if column not in matched.columns
]

missing_pose = [
    column for column in required_pose
    if column not in poses.columns
]

if missing_matched:
    raise ValueError(
        f"Missing matched-data columns: {missing_matched}"
    )

if missing_pose:
    raise ValueError(
        f"Missing pose-level columns: {missing_pose}"
    )

matched["compound_id"] = matched["compound_id"].astype(str)
poses["compound_id"] = poses["compound_id"].astype(str)


# ============================================================
# PART 1: ORIGINAL COMPOUND-LEVEL DIAGNOSTIC
# ============================================================

print("\n")
print("=" * 65)
print("PART 1: COMPOUND-LEVEL SER110 DIAGNOSTIC")
print("=" * 65)

print("\nSER110 feature value counts:")
print(
    matched[FEATURE]
    .value_counts(dropna=False)
    .sort_index()
    .to_string()
)

print("\nCompounds with non-null SER110 feature:")

case_columns = [
    "compound_id",
    "fold",
    "label",
    "n_ligand_heavy_atoms_mean",
    FEATURE,
]

case_columns = [
    column for column in case_columns
    if column in matched.columns
]

cases = matched.loc[
    matched[FEATURE].notna(),
    case_columns,
].copy()

if len(cases):
    print(cases.to_string(index=False))
else:
    print("No compounds have a non-null SER110 feature.")

print("\nUnique ligand heavy-atom counts:")
print(
    matched.groupby("n_ligand_heavy_atoms_mean")[
        FEATURE
    ].agg(["count", "min", "max", "mean"]).to_string()
)

print("\nSER110 feature versus ligand size:")
print(
    matched[
        [
            "n_ligand_heavy_atoms_mean",
            FEATURE,
        ]
    ].corr(method="spearman").to_string()
)


# ============================================================
# PART 2: INSPECT EVERY POSE FOR D:SER110
# ============================================================

print("\n")
print("=" * 65)
print("PART 2: ALL POSE-LEVEL SER110 CONTACTS")
print("=" * 65)

pose_records = []

for _, row in poses.iterrows():

    contact_residues = parse_json(
        row["contact_residues_le5A"],
        [],
    )

    residue_distances = parse_json(
        row["residue_min_distances_A"],
        {},
    )

    if not isinstance(contact_residues, list):
        contact_residues = []

    if not isinstance(residue_distances, dict):
        residue_distances = {}

    listed_as_contact = RESIDUE in contact_residues

    minimum_distance = get_residue_distance(
        residue_distances,
        RESIDUE,
    )

    # A residue is considered a <=5 A contact if either:
    # 1. It is explicitly present in the contact residue list.
    # 2. Its recorded minimum distance is <=5 A.
    distance_contact = (
        pd.notna(minimum_distance)
        and minimum_distance <= 5.0
    )

    is_contact = listed_as_contact or distance_contact

    if is_contact or pd.notna(minimum_distance):

        pose_records.append({
            "compound_id": row["compound_id"],
            "pose_index": row["pose_index"],
            "n_ligand_heavy_atoms": row[
                "n_ligand_heavy_atoms"
            ],
            "listed_in_contact_residues": listed_as_contact,
            "minimum_distance_A": minimum_distance,
            "distance_le_5A": distance_contact,
            "is_ser110_contact": is_contact,
        })


pose_detail = pd.DataFrame(pose_records)

if pose_detail.empty:
    print("\nNo pose records contain D:SER110.")
else:
    contacts_only = pose_detail.loc[
        pose_detail["is_ser110_contact"]
    ].copy()

    print(
        "\nPose records with a D:SER110 distance entry:",
        len(pose_detail),
    )

    print(
        "Pose records classified as D:SER110 contacts:",
        len(contacts_only),
    )

    print(
        "Compounds with at least one D:SER110 contact:",
        contacts_only["compound_id"].nunique(),
    )

    print("\nPose-level SER110 contact records:")

    if len(contacts_only):
        print(
            contacts_only.sort_values(
                ["compound_id", "pose_index"]
            ).to_string(index=False)
        )
    else:
        print("No contacts found at the 5 A threshold.")


# ============================================================
# PART 3: CALCULATE CONTACT FREQUENCY PER COMPOUND
# ============================================================

print("\n")
print("=" * 65)
print("PART 3: RECOMPUTED SER110 CONTACT FREQUENCIES")
print("=" * 65)

# Include every compound represented in the pose file.
# Compounds without SER110 contacts must receive frequency zero,
# rather than being silently omitted from the calculation.

pose_summary = (
    poses.groupby("compound_id")
    .size()
    .rename("n_pose_records")
    .to_frame()
)

if pose_detail.empty:
    pose_summary["n_ser110_contacts"] = 0
else:
    contact_counts = (
        pose_detail.loc[
            pose_detail["is_ser110_contact"]
        ]
        .groupby("compound_id")
        .size()
        .rename("n_ser110_contacts")
    )

    pose_summary = pose_summary.join(
        contact_counts,
        how="left",
    )

    pose_summary["n_ser110_contacts"] = (
        pose_summary["n_ser110_contacts"]
        .fillna(0)
        .astype(int)
    )

pose_summary["ser110_contact_frequency_recomputed"] = (
    pose_summary["n_ser110_contacts"]
    / pose_summary["n_pose_records"]
)

comparison_columns = [
    "compound_id",
    "fold",
    "label",
    "n_ligand_heavy_atoms_mean",
    FEATURE,
]

comparison_columns = [
    column for column in comparison_columns
    if column in matched.columns
]

comparison = matched[comparison_columns].merge(
    pose_summary.reset_index(),
    on="compound_id",
    how="left",
    validate="one_to_one",
)

comparison["n_pose_records"] = (
    comparison["n_pose_records"].fillna(0)
)

comparison["n_ser110_contacts"] = (
    comparison["n_ser110_contacts"].fillna(0)
)

comparison["ser110_contact_frequency_recomputed"] = (
    comparison["ser110_contact_frequency_recomputed"]
    .fillna(0)
)

print("\nRecomputed frequency distribution:")
print(
    comparison[
        "ser110_contact_frequency_recomputed"
    ].value_counts().sort_index().to_string()
)

print("\nCompounds with recomputed SER110 contacts:")

recomputed_contacts = comparison.loc[
    comparison["n_ser110_contacts"] > 0
].sort_values(
    "ser110_contact_frequency_recomputed",
    ascending=False,
)

if len(recomputed_contacts):
    print(recomputed_contacts.to_string(index=False))
else:
    print("No compounds have recomputed SER110 contacts.")


# ============================================================
# PART 4: COMPARE ORIGINAL AND RECOMPUTED FEATURES
# ============================================================

print("\n")
print("=" * 65)
print("PART 4: ORIGINAL VERSUS RECOMPUTED FEATURE")
print("=" * 65)

comparison["frequency_difference"] = (
    comparison[FEATURE]
    - comparison["ser110_contact_frequency_recomputed"]
)

original_present = comparison[FEATURE].notna()

print(
    "\nOriginal feature non-null compounds:",
    int(original_present.sum()),
)

print(
    "Recomputed feature nonzero compounds:",
    int(
        (
            comparison[
                "ser110_contact_frequency_recomputed"
            ] > 0
        ).sum()
    ),
)

print(
    "Compounds with both original and recomputed values:",
    int(original_present.sum()),
)

print("\nOriginal versus recomputed values:")
print(
    comparison.loc[
        original_present,
        [
            "compound_id",
            "n_pose_records",
            "n_ser110_contacts",
            FEATURE,
            "ser110_contact_frequency_recomputed",
            "frequency_difference",
        ],
    ].to_string(index=False)
)

# Check whether original non-null values agree with the
# independently recomputed pose-level frequencies.

valid_comparison = comparison.loc[
    original_present
    & comparison[
        "ser110_contact_frequency_recomputed"
    ].notna()
].copy()

if len(valid_comparison):
    agreement = np.isclose(
        valid_comparison[FEATURE].astype(float),
        valid_comparison[
            "ser110_contact_frequency_recomputed"
        ].astype(float),
        atol=1e-6,
    )

    print(
        "\nOriginal/recomputed agreement:",
        int(agreement.sum()),
        "/",
        len(agreement),
    )
else:
    print("\nNo valid original/recomputed comparisons.")


# ============================================================
# PART 5: SAVE DETAILED OUTPUT
# ============================================================

comparison.to_csv(
    OUTPUT_PATH,
    index=False,
)

print("\n")
print("=" * 65)
print("OUTPUT")
print("=" * 65)

print("Saved compound comparison:")
print(OUTPUT_PATH.resolve())

if not pose_detail.empty:
    pose_output = Path(
        "reports/diagnose_ser110_pose_level_details.csv"
    )

    pose_detail.to_csv(
        pose_output,
        index=False,
    )

    print("Saved pose-level details:")
    print(pose_output.resolve())

print("\nDiagnostic completed.")
print("No model was trained or modified.")
