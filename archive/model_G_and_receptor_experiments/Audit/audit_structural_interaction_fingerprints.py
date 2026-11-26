
from pathlib import Path
import numpy as np
import pandas as pd

# ============================================================
# PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"

POSE_FILE = REPORTS / "structural_interaction_fingerprints_pose_level.csv"
COMPOUND_FILE = REPORTS / "structural_interaction_fingerprints_compound_zero_filled.csv"
MODEL_FILE = REPORTS / "model_G_class_weight_predictions.csv"

OUT_SUMMARY = REPORTS / "structural_fingerprint_distribution_audit.csv"
OUT_GROUPS = REPORTS / "structural_fingerprint_active_decoy_audit.csv"
OUT_CORRELATION = REPORTS / "structural_fingerprint_correlation_audit.csv"
OUT_MATCHED = REPORTS / "structural_fingerprint_matched_dataset.csv"
OUT_RESIDUES = REPORTS / "structural_fingerprint_residue_audit.csv"
OUT_FOLD = REPORTS / "structural_fingerprint_fold_audit.csv"

EXPECTED_MATCHED = 1059
EXPECTED_ACTIVE = 97
EXPECTED_DECOY = 962
EXPECTED_FOLDS = {3, 4}


# ============================================================
# HELPERS
# ============================================================

def numeric_feature_columns(df):
    excluded = {
        "compound_id",
        "fold",
        "label",
        "n_poses_analyzed",
    }

    columns = []

    for col in df.columns:
        if col in excluded:
            continue

        if pd.api.types.is_numeric_dtype(df[col]):
            columns.append(col)

    return columns


def safe_float(value):
    try:
        value = float(value)
        return value if np.isfinite(value) else np.nan
    except Exception:
        return np.nan


def summarize_feature(series):
    x = pd.to_numeric(series, errors="coerce").dropna()

    if len(x) == 0:
        return {
            "n": 0,
            "zero_fraction": np.nan,
            "nonzero_fraction": np.nan,
            "unique_values": 0,
            "mean": np.nan,
            "std": np.nan,
            "min": np.nan,
            "q25": np.nan,
            "median": np.nan,
            "q75": np.nan,
            "max": np.nan,
        }

    return {
        "n": len(x),
        "zero_fraction": float((x == 0).mean()),
        "nonzero_fraction": float((x != 0).mean()),
        "unique_values": int(x.nunique()),
        "mean": float(x.mean()),
        "std": float(x.std(ddof=0)),
        "min": float(x.min()),
        "q25": float(x.quantile(0.25)),
        "median": float(x.median()),
        "q75": float(x.quantile(0.75)),
        "max": float(x.max()),
    }


def feature_family(name):
    if name.startswith("contact_freq_"):
        return "residue_contact_frequency"
    if name.startswith("hbond_freq_"):
        return "residue_hbond_frequency"
    if "hydrophobic" in name:
        return "hydrophobic"
    if "hbond" in name or "hbonds" in name:
        return "hydrogen_bond"
    if "aromatic" in name:
        return "aromatic"
    if "salt_bridge" in name:
        return "salt_bridge"
    if "cation_pi" in name:
        return "cation_pi"
    if "contact" in name or "distance" in name:
        return "general_contact"
    return "other"


# ============================================================
# LOAD DATA
# ============================================================

for path in (POSE_FILE, COMPOUND_FILE, MODEL_FILE):
    if not path.exists():
        raise FileNotFoundError(f"Missing required file: {path}")

print("Loading structural fingerprints...")
pose = pd.read_csv(POSE_FILE)
compound = pd.read_csv(COMPOUND_FILE)

print("Loading Model G reference predictions...")
model = pd.read_csv(MODEL_FILE)

for df, name in (
    (pose, "pose-level"),
    (compound, "compound-level"),
    (model, "Model G"),
):
    if "compound_id" not in df.columns:
        raise ValueError(f"{name} file lacks compound_id")

print("\nInput sizes:")
print("Pose-level rows:", len(pose))
print("Pose-level compounds:", pose["compound_id"].nunique())
print("Compound-level rows:", len(compound))
print("Model G prediction rows:", len(model))


# ============================================================
# CHECK DUPLICATES AND MATCHED DATA
# ============================================================

if compound["compound_id"].duplicated().any():
    raise ValueError("Duplicate compound IDs in compound fingerprint file")

if model["compound_id"].duplicated().any():
    raise ValueError("Duplicate compound IDs in Model G prediction file")

if "label" not in model.columns:
    raise ValueError("Model G predictions file has no label column")

if "fold" not in model.columns:
    raise ValueError("Model G predictions file has no fold column")

model["label"] = pd.to_numeric(model["label"], errors="coerce")
model["fold"] = pd.to_numeric(model["fold"], errors="coerce")

model = model[
    model["fold"].isin(EXPECTED_FOLDS)
].copy()


matched = model.merge(
    compound,
    on="compound_id",
    how="inner",
    suffixes=("_model", "_fingerprint"),
    validate="one_to_one",
)

# Always use the fold assignment from Model G predictions.
matched["fold"] = matched["fold_model"]

# Check whether the fingerprint metadata agrees.
if "fold_fingerprint" in matched.columns:
    fold_mismatch = (
        matched["fold_model"].notna()
        & matched["fold_fingerprint"].notna()
        & (
            matched["fold_model"].astype(float)
            != matched["fold_fingerprint"].astype(float)
        )
    )

    print(
        "Fingerprint/model fold disagreements:",
        int(fold_mismatch.sum()),
    )

matched.to_csv(OUT_MATCHED, index=False)


print("\nMatched dataset:")
print("Matched compounds:", len(matched))
print("Active:", int((matched["label"] == 1).sum()))
print("Decoy:", int((matched["label"] == 0).sum()))
print("Fold counts:")
print(matched["fold"].value_counts().sort_index().to_string())

missing_fingerprints = sorted(
    set(model["compound_id"]) - set(compound["compound_id"])
)

extra_fingerprints = sorted(
    set(compound["compound_id"]) - set(model["compound_id"])
)

print("Model compounds missing fingerprints:", len(missing_fingerprints))
print("Fingerprints outside Model G dataset:", len(extra_fingerprints))

if len(matched) != EXPECTED_MATCHED:
    print(
        f"WARNING: Expected {EXPECTED_MATCHED} matched records, "
        f"observed {len(matched)}."
    )

if int((matched["label"] == 1).sum()) != EXPECTED_ACTIVE:
    print("WARNING: Active count differs from expected 97.")

if int((matched["label"] == 0).sum()) != EXPECTED_DECOY:
    print("WARNING: Decoy count differs from expected 962.")


# ============================================================
# FEATURE DISTRIBUTION AUDIT
# ============================================================

features = numeric_feature_columns(compound)

summary_rows = []

for feature in features:
    full_stats = summarize_feature(compound[feature])
    matched_stats = summarize_feature(matched[feature])

    row = {
        "feature": feature,
        "family": feature_family(feature),
    }

    for key, value in full_stats.items():
        row[f"all_{key}"] = value

    for key, value in matched_stats.items():
        row[f"matched_{key}"] = value

    # Simple variability flags
    zero_fraction = matched_stats["zero_fraction"]
    unique_values = matched_stats["unique_values"]
    nonzero_fraction = matched_stats["nonzero_fraction"]

    if not np.isfinite(zero_fraction):
        flag = "no_data"
    elif unique_values <= 1:
        flag = "constant"
    elif zero_fraction >= 0.99:
        flag = "almost_all_zero"
    elif zero_fraction >= 0.90:
        flag = "very_sparse"
    elif nonzero_fraction >= 0.95:
        flag = "nearly_always_present"
    else:
        flag = "variable"

    row["distribution_flag"] = flag

    summary_rows.append(row)

summary = pd.DataFrame(summary_rows)

summary = summary.sort_values(
    ["family", "matched_zero_fraction"],
    ascending=[True, False],
)

summary.to_csv(OUT_SUMMARY, index=False)


# ============================================================
# ACTIVE VS DECOY DESCRIPTIVE AUDIT
# ============================================================

group_rows = []

for feature in features:
    active = pd.to_numeric(
        matched.loc[matched["label"] == 1, feature],
        errors="coerce",
    ).dropna()

    decoy = pd.to_numeric(
        matched.loc[matched["label"] == 0, feature],
        errors="coerce",
    ).dropna()

    row = {
        "feature": feature,
        "family": feature_family(feature),
        "n_active": len(active),
        "n_decoy": len(decoy),
        "active_mean": float(active.mean()) if len(active) else np.nan,
        "decoy_mean": float(decoy.mean()) if len(decoy) else np.nan,
        "active_median": float(active.median()) if len(active) else np.nan,
        "decoy_median": float(decoy.median()) if len(decoy) else np.nan,
        "active_nonzero_fraction": (
            float((active != 0).mean()) if len(active) else np.nan
        ),
        "decoy_nonzero_fraction": (
            float((decoy != 0).mean()) if len(decoy) else np.nan
        ),
    }

    row["mean_difference_active_minus_decoy"] = (
        row["active_mean"] - row["decoy_mean"]
        if np.isfinite(row["active_mean"])
        and np.isfinite(row["decoy_mean"])
        else np.nan
    )

    group_rows.append(row)

groups = pd.DataFrame(group_rows)

groups["absolute_mean_difference"] = (
    groups["mean_difference_active_minus_decoy"].abs()
)

groups = groups.sort_values(
    "absolute_mean_difference",
    ascending=False,
)

groups.to_csv(OUT_GROUPS, index=False)


# ============================================================
# CORRELATION / REDUNDANCY AUDIT
# ============================================================

matched_features = [
    feature for feature in features
    if matched[feature].notna().sum() > 1
]

correlation = matched[matched_features].corr(method="spearman")

correlation_rows = []

for i, feature_a in enumerate(correlation.columns):
    for j in range(i + 1, len(correlation.columns)):
        feature_b = correlation.columns[j]
        value = correlation.iloc[i, j]

        if not np.isfinite(value):
            continue

        if abs(value) >= 0.80:
            correlation_rows.append({
                "feature_a": feature_a,
                "feature_b": feature_b,
                "spearman_rho": float(value),
                "absolute_rho": abs(float(value)),
            })

correlation_audit = pd.DataFrame(correlation_rows)

if not correlation_audit.empty:
    correlation_audit = correlation_audit.sort_values(
        "absolute_rho",
        ascending=False,
    )

correlation_audit.to_csv(OUT_CORRELATION, index=False)


# ============================================================
# RESIDUE FEATURE AUDIT
# ============================================================

residue_features = [
    feature for feature in features
    if feature.startswith("contact_freq_")
    or feature.startswith("hbond_freq_")
]

residue_rows = []

for feature in residue_features:
    values = pd.to_numeric(matched[feature], errors="coerce")
    active = values[matched["label"] == 1]
    decoy = values[matched["label"] == 0]

    residue_rows.append({
        "feature": feature,
        "family": feature_family(feature),
        "active_mean_frequency": float(active.mean()),
        "decoy_mean_frequency": float(decoy.mean()),
        "active_nonzero_fraction": float((active > 0).mean()),
        "decoy_nonzero_fraction": float((decoy > 0).mean()),
        "matched_zero_fraction": float((values == 0).mean()),
        "matched_unique_values": int(values.nunique()),
    })

residue_audit = pd.DataFrame(residue_rows)

if not residue_audit.empty:
    residue_audit["absolute_frequency_difference"] = (
        residue_audit["active_mean_frequency"]
        - residue_audit["decoy_mean_frequency"]
    ).abs()

    residue_audit = residue_audit.sort_values(
        "absolute_frequency_difference",
        ascending=False,
    )

residue_audit.to_csv(OUT_RESIDUES, index=False)


# ============================================================
# FOLD-LEVEL FEATURE COVERAGE
# ============================================================

fold_rows = []

for fold, group in matched.groupby("fold"):
    for feature in features:
        values = pd.to_numeric(group[feature], errors="coerce")

        fold_rows.append({
            "fold": int(fold),
            "feature": feature,
            "n": int(values.notna().sum()),
            "zero_fraction": float((values == 0).mean()),
            "mean": float(values.mean()),
            "std": float(values.std(ddof=0)),
            "unique_values": int(values.nunique()),
        })

fold_audit = pd.DataFrame(fold_rows)
fold_audit.to_csv(OUT_FOLD, index=False)


# ============================================================
# CONSOLE REPORT
# ============================================================

print("\n================ FEATURE DISTRIBUTION ================")

print("Numeric compound features:", len(features))

if not summary.empty:
    print("\nDistribution flags:")
    print(
        summary["distribution_flag"]
        .value_counts()
        .to_string()
    )

    print("\nMost sparse features:")
    display_cols = [
        "feature",
        "family",
        "matched_zero_fraction",
        "matched_unique_values",
        "matched_mean",
        "distribution_flag",
    ]

    print(
        summary.sort_values(
            "matched_zero_fraction",
            ascending=False,
        )[display_cols].head(20).to_string(index=False)
    )

    print("\nFeatures with greatest active/decoy mean differences:")
    print(
        groups[
            [
                "feature",
                "active_mean",
                "decoy_mean",
                "mean_difference_active_minus_decoy",
                "active_nonzero_fraction",
                "decoy_nonzero_fraction",
            ]
        ].head(20).to_string(index=False)
    )

print("\nHighly correlated feature pairs:", len(correlation_audit))

if not correlation_audit.empty:
    print(correlation_audit.head(20).to_string(index=False))

print("\nResidue-level features:", len(residue_features))

print("\n================ OUTPUT FILES ================")
for path in (
    OUT_SUMMARY,
    OUT_GROUPS,
    OUT_CORRELATION,
    OUT_MATCHED,
    OUT_RESIDUES,
    OUT_FOLD,
):
    print(path)

print("\nAudit completed. No model was trained or modified.")
