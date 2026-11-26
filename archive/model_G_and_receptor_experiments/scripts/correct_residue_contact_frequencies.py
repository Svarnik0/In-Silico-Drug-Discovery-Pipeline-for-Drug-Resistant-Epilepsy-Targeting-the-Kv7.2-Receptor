
from pathlib import Path
import ast
import re
import sys

import numpy as np
import pandas as pd


# ------------------------------------------------------------
# Paths
# ------------------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

POSE_FILE = (
    ROOT / "reports" /
    "structural_interaction_fingerprints_pose_level.csv"
)

COMPOUND_FILE = (
    ROOT / "reports" /
    "structural_interaction_fingerprints_compound.csv"
)

OUTPUT_FILE = (
    ROOT / "reports" /
    "structural_interaction_fingerprints_compound_zero_filled.csv"
)

AUDIT_FILE = (
    ROOT / "reports" /
    "residue_contact_frequency_correction_audit.csv"
)


# ------------------------------------------------------------
# Configuration
# ------------------------------------------------------------

ACCEPTED_POSE_COUNTS = {8, 9}

# Contact frequency columns are expected to have this prefix.
CONTACT_PREFIX = "contact_freq_"

# Pose-level contact column.
POSE_CONTACT_COLUMN = "contact_residues_le5A"


# ------------------------------------------------------------
# Helpers
# ------------------------------------------------------------

def parse_contact_residues(value):
    """
    Convert a pose-level contact-residue field into a set of
    residue identifiers.

    Supports common representations such as:
        ['A:GLY239', 'B:SER303']
        A:GLY239;B:SER303
        A:GLY239, B:SER303

    Missing or empty values mean no contacts.
    """

    if pd.isna(value):
        return set()

    if isinstance(value, (list, tuple, set)):
        return {str(x).strip() for x in value if str(x).strip()}

    text = str(value).strip()

    if not text or text.lower() in {"nan", "none", "null", "[]"}:
        return set()

    # First try Python literal parsing.
    try:
        parsed = ast.literal_eval(text)

        if isinstance(parsed, (list, tuple, set)):
            return {
                str(x).strip()
                for x in parsed
                if str(x).strip()
            }

    except (ValueError, SyntaxError):
        pass

    # Otherwise parse delimiter-separated residue identifiers.
    # Expected examples: A:GLY239, B:SER303
    matches = re.findall(
        r"[A-Za-z0-9]+:[A-Za-z]{3}\d+[A-Za-z]?",
        text
    )

    if matches:
        return set(matches)

    # Empty-looking representations are valid.
    if text in {"-", "0"}:
        return set()

    raise ValueError(
        "Could not parse contact-residue value:\n"
        f"{text}"
    )


def residue_from_feature_column(column):
    """
    Convert:
        contact_freq_A:GLY239

    into:
        A:GLY239
    """

    return column[len(CONTACT_PREFIX):]


# ------------------------------------------------------------
# Load data
# ------------------------------------------------------------

print("Loading pose-level fingerprints...")
poses = pd.read_csv(POSE_FILE)

print("Loading original compound-level fingerprints...")
compounds = pd.read_csv(COMPOUND_FILE)


# ------------------------------------------------------------
# Basic validation
# ------------------------------------------------------------

required_pose_columns = {
    "compound_id",
    POSE_CONTACT_COLUMN,
}

missing_pose_columns = required_pose_columns - set(poses.columns)

if missing_pose_columns:
    raise ValueError(
        "Missing required pose-level columns: "
        f"{sorted(missing_pose_columns)}"
    )

if "compound_id" not in compounds.columns:
    raise ValueError(
        "Compound-level file does not contain compound_id."
    )

if poses["compound_id"].isna().any():
    raise ValueError(
        "Pose-level file contains missing compound_id values."
    )

if compounds["compound_id"].isna().any():
    raise ValueError(
        "Compound-level file contains missing compound_id values."
    )

if compounds["compound_id"].duplicated().any():
    duplicates = compounds.loc[
        compounds["compound_id"].duplicated(keep=False),
        "compound_id"
    ].tolist()

    raise ValueError(
        "Duplicate compound IDs in compound-level file:\n"
        f"{duplicates[:20]}"
    )


# ------------------------------------------------------------
# Pose counts
# ------------------------------------------------------------

pose_counts = poses.groupby("compound_id").size()

print("\nPose count distribution:")
print(pose_counts.value_counts().sort_index())

unexpected_counts = pose_counts[
    ~pose_counts.isin(ACCEPTED_POSE_COUNTS)
]

if not unexpected_counts.empty:
    raise ValueError(
        "Some compounds have unexpected pose counts. "
        "Expected 8 or 9 poses:\n"
        f"{unexpected_counts}"
    )

print(
    "\nAccepted pose counts: "
    f"{(pose_counts == 9).sum()} compounds with 9 poses; "
    f"{(pose_counts == 8).sum()} compounds with 8 poses."
)


# ------------------------------------------------------------
# Confirm compound coverage
# ------------------------------------------------------------

pose_ids = set(pose_counts.index)
compound_ids = set(compounds["compound_id"])

missing_pose_ids = compound_ids - pose_ids
extra_pose_ids = pose_ids - compound_ids

print("\nCompound coverage:")
print(f"Compound-level rows: {len(compounds)}")
print(f"Compounds with pose records: {len(pose_ids)}")
print(f"Compound rows without poses: {len(missing_pose_ids)}")
print(f"Pose compounds absent from compound file: {len(extra_pose_ids)}")

if extra_pose_ids:
    raise ValueError(
        "Pose-level file contains compounds absent from the "
        "compound-level file. Inspect before proceeding:\n"
        f"{sorted(extra_pose_ids)[:20]}"
    )


# ------------------------------------------------------------
# Parse pose-level contacts
# ------------------------------------------------------------

print("\nParsing pose-level contact residues...")

poses = poses.copy()

poses["_contact_residue_set"] = poses[
    POSE_CONTACT_COLUMN
].apply(parse_contact_residues)


# ------------------------------------------------------------
# Identify all residue identifiers
# ------------------------------------------------------------

all_residues = sorted({
    residue
    for residue_set in poses["_contact_residue_set"]
    for residue in residue_set
})

if not all_residues:
    raise ValueError(
        "No residue contacts were found in the pose-level data."
    )

print(f"Unique contacting residues found: {len(all_residues)}")


# ------------------------------------------------------------
# Identify existing residue-frequency columns
# ------------------------------------------------------------

existing_contact_columns = [
    column
    for column in compounds.columns
    if column.startswith(CONTACT_PREFIX)
]

print(
    "Existing compound-level residue-frequency columns: "
    f"{len(existing_contact_columns)}"
)


# ------------------------------------------------------------
# Reconstruct residue contact frequencies
# ------------------------------------------------------------

print("\nReconstructing residue contact frequencies...")

# Build a mapping:
# compound_id -> residue -> number of poses containing contact

contact_counts = {}

for compound_id, group in poses.groupby("compound_id"):

    counts = {}

    for residue_set in group["_contact_residue_set"]:
        for residue in residue_set:
            counts[residue] = counts.get(residue, 0) + 1

    contact_counts[compound_id] = counts


corrected = compounds.copy()

audit_rows = []

for residue in all_residues:

    feature_column = CONTACT_PREFIX + residue

    reconstructed_values = []

    for compound_id in corrected["compound_id"]:

        if compound_id not in pose_counts.index:
            reconstructed_values.append(np.nan)
            continue

        n_poses = int(pose_counts.loc[compound_id])

        n_contacts = contact_counts.get(
            compound_id, {}
        ).get(residue, 0)

        reconstructed_values.append(
            n_contacts / n_poses
        )

    reconstructed = pd.Series(
        reconstructed_values,
        index=corrected.index,
        dtype=float
    )

    # Compare reconstructed values with existing non-null values.
    if feature_column in corrected.columns:

        original = pd.to_numeric(
            corrected[feature_column],
            errors="coerce"
        )

        comparable = original.notna() & reconstructed.notna()

        mismatch = comparable & (
            ~np.isclose(
                original,
                reconstructed,
                atol=1e-8,
                rtol=0
            )
        )

        mismatch_count = int(mismatch.sum())

        if mismatch_count:
            examples = corrected.loc[
                mismatch,
                ["compound_id"]
            ].copy()

            examples["original"] = original.loc[mismatch]
            examples["reconstructed"] = reconstructed.loc[mismatch]

            print("\nMismatch examples:")
            print(examples.head(20).to_string(index=False))

            raise ValueError(
                f"Consistency check failed for {feature_column}: "
                f"{mismatch_count} mismatches."
            )

        original_non_null = int(original.notna().sum())

    else:
        mismatch_count = 0
        original_non_null = 0

    # Replace/create the residue-frequency feature.
    # Compounds with valid poses and no contact receive zero.
    # Compounds without pose records remain NaN.
    corrected[feature_column] = reconstructed

    audit_rows.append({
        "feature": feature_column,
        "residue": residue,
        "n_compounds_with_poses": int(
            reconstructed.notna().sum()
        ),
        "n_compounds_with_nonzero_frequency": int(
            (reconstructed > 0).sum()
        ),
        "n_compounds_zero_frequency": int(
            (reconstructed == 0).sum()
        ),
        "n_compounds_without_pose_records": int(
            reconstructed.isna().sum()
        ),
        "original_non_null_values": original_non_null,
        "original_value_mismatches": mismatch_count,
        "mean_frequency": reconstructed.mean(),
        "max_frequency": reconstructed.max(),
    })


# ------------------------------------------------------------
# Validate reconstructed frequencies
# ------------------------------------------------------------

print("\nValidating reconstructed frequencies...")

new_contact_columns = [
    column
    for column in corrected.columns
    if column.startswith(CONTACT_PREFIX)
]

for column in new_contact_columns:

    values = pd.to_numeric(
        corrected[column],
        errors="coerce"
    )

    invalid = values.notna() & (
        (values < 0) | (values > 1)
    )

    if invalid.any():
        raise ValueError(
            f"Invalid contact frequencies outside [0, 1]: {column}"
        )

print("All reconstructed contact frequencies are within [0, 1].")


# ------------------------------------------------------------
# Save outputs
# ------------------------------------------------------------

audit = pd.DataFrame(audit_rows)

corrected.to_csv(OUTPUT_FILE, index=False)
audit.to_csv(AUDIT_FILE, index=False)

print("\nCorrection completed successfully.")

print(f"Corrected compound file:\n{OUTPUT_FILE}")
print(f"Correction audit file:\n{AUDIT_FILE}")

print("\nSummary:")
print(f"Compound-level rows: {len(corrected)}")
print(f"Residue-frequency features: {len(new_contact_columns)}")
print(f"Compounds with pose records: {len(pose_ids)}")
print(f"Compounds without pose records: {len(missing_pose_ids)}")
print(
    "Total original-value mismatches: "
    f"{int(audit['original_value_mismatches'].sum())}"
)

print("\nMost frequently contacted residues:")
print(
    audit.sort_values(
        "n_compounds_with_nonzero_frequency",
        ascending=False
    )[
        [
            "residue",
            "n_compounds_with_nonzero_frequency",
            "mean_frequency",
        ]
    ].head(15).to_string(index=False)
)

print("\nOriginal compound-level file was not modified.")
