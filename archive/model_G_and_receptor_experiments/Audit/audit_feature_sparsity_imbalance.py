
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"

INPUT = REPORTS / "model_K_predictions.csv"

OUTPUT_FEATURES = REPORTS / "feature_sparsity_audit.csv"
OUTPUT_FOLDS = REPORTS / "class_imbalance_audit.csv"
OUTPUT_CORRELATIONS = REPORTS / "feature_correlations_audit.csv"
OUTPUT_SCAFFOLDS = REPORTS / "feature_scaffold_support_audit.csv"

# Original Model G features as defined in compare_model_K.py.
G_FEATURES = [
    "similarity",
    "pore_favorable",
    "vsd_favorable",
    "ser303_feature",
    "multipose_fraction",
]

# Original Model K 13-feature matrix.
K_FEATURES = [
    "similarity",
    "pore_favorable",
    "vsd_favorable",
    "multipose_fraction",
    "w236_hb",
    "s303_hb",
    "l299_hb",
    "f305_hb",
    "pharmacophore_count",
    "w236_s303_pair",
    "l299_f305_pair",
    "pore_pharmacophore",
    "multipose_pharmacophore",
]

# These features represent pharmacophore presence/frequency
# or engineered interactions. Their nonzero prevalence is
# particularly relevant to the sparsity question.
PHARM_FEATURES = [
    "w236_hb",
    "s303_hb",
    "l299_hb",
    "f305_hb",
    "pharmacophore_count",
    "w236_s303_pair",
    "l299_f305_pair",
    "pore_pharmacophore",
    "multipose_pharmacophore",
]

ALL_FEATURES = list(dict.fromkeys(G_FEATURES + K_FEATURES))

EXPECTED_N = 1059


# ============================================================
# LOAD AND VALIDATE
# ============================================================

print("=" * 72)
print("MODEL G / MODEL K FEATURE SPARSITY AND IMBALANCE AUDIT")
print("=" * 72)

data = pd.read_csv(INPUT)

required = [
    "compound_id",
    "kind",
    "fold",
    "label",
    "scaffold_group",
] + ALL_FEATURES

missing = [c for c in required if c not in data.columns]

if missing:
    raise ValueError(f"Missing required columns: {missing}")

data = data[data["fold"].isin([3, 4])].copy()

if data["compound_id"].duplicated().any():
    raise ValueError("Duplicate compound IDs found.")

if data["scaffold_group"].isna().any():
    raise ValueError("Missing scaffold_group values found.")

for col in ALL_FEATURES:
    data[col] = pd.to_numeric(data[col], errors="coerce")

if data[ALL_FEATURES].isna().any().any():
    raise ValueError("Missing or nonnumeric feature values found.")

if not np.isfinite(data[ALL_FEATURES].to_numpy(dtype=float)).all():
    raise ValueError("Non-finite feature values found.")

if set(data["label"].unique()) != {0, 1}:
    raise ValueError("Expected binary labels 0 and 1.")

if set(data["fold"].unique()) != {3, 4}:
    raise ValueError("Expected folds 3 and 4.")

print(f"\nCompounds audited: {len(data)}")
print(f"Actives: {(data['label'] == 1).sum()}")
print(f"Decoys: {(data['label'] == 0).sum()}")
print(f"Distinct scaffolds: {data['scaffold_group'].nunique()}")

if len(data) != EXPECTED_N:
    print(
        f"WARNING: expected {EXPECTED_N} compounds, "
        f"but found {len(data)}."
    )

print("\nNo models will be fitted or modified.")


# ============================================================
# CLASS IMBALANCE
# ============================================================

fold_rows = []

for fold in ["all", 3, 4]:

    subset = data if fold == "all" else data[data["fold"] == fold]

    n_active = int((subset["label"] == 1).sum())
    n_decoy = int((subset["label"] == 0).sum())
    n_total = len(subset)

    active_scaffolds = subset.loc[
        subset["label"] == 1, "scaffold_group"
    ].nunique()

    decoy_scaffolds = subset.loc[
        subset["label"] == 0, "scaffold_group"
    ].nunique()

    fold_rows.append({
        "fold": fold,
        "n_total": n_total,
        "n_active": n_active,
        "n_decoy": n_decoy,
        "active_percent": 100 * n_active / n_total,
        "decoy_percent": 100 * n_decoy / n_total,
        "decoys_per_active": n_decoy / n_active,
        "active_scaffolds": active_scaffolds,
        "decoy_scaffolds": decoy_scaffolds,
    })

fold_table = pd.DataFrame(fold_rows)
fold_table.to_csv(OUTPUT_FOLDS, index=False)

print("\nCLASS IMBALANCE")
print(fold_table.to_string(index=False, float_format="%.3f"))


# ============================================================
# FEATURE PREVALENCE AND DISCRIMINATION
# ============================================================

feature_rows = []

for feature in ALL_FEATURES:

    values = data[feature].astype(float)

    is_pharm = feature in PHARM_FEATURES

    # For pharmacophore features, nonzero means the feature
    # is present. For other features, this is only a zero check.
    present = values > 0

    try:
        auc = roc_auc_score(data["label"], values)
    except ValueError:
        auc = np.nan

    # AUC of the feature in its reverse direction.
    # This is descriptive only; no model is being fitted.
    auc_best_direction = (
        max(auc, 1 - auc) if np.isfinite(auc) else np.nan
    )

    active_values = values[data["label"] == 1]
    decoy_values = values[data["label"] == 0]

    for fold in ["all", 3, 4]:

        subset = data if fold == "all" else data[data["fold"] == fold]

        active = subset[subset["label"] == 1]
        decoy = subset[subset["label"] == 0]

        active_present = active[feature] > 0
        decoy_present = decoy[feature] > 0

        active_scaffolds = active.loc[
            active_present, "scaffold_group"
        ].nunique()

        decoy_scaffolds = decoy.loc[
            decoy_present, "scaffold_group"
        ].nunique()

        n_active = len(active)
        n_decoy = len(decoy)

        active_count = int(active_present.sum())
        decoy_count = int(decoy_present.sum())

        feature_rows.append({
            "feature": feature,
            "feature_family": (
                "Model G" if feature in G_FEATURES
                else "Model K additional"
            ),
            "feature_type": (
                "pharmacophore_or_interaction"
                if is_pharm else "other"
            ),
            "fold": fold,
            "n_active": n_active,
            "active_nonzero": active_count,
            "active_nonzero_percent": (
                100 * active_count / n_active if n_active else np.nan
            ),
            "active_scaffolds_nonzero": active_scaffolds,
            "n_decoy": n_decoy,
            "decoy_nonzero": decoy_count,
            "decoy_nonzero_percent": (
                100 * decoy_count / n_decoy if n_decoy else np.nan
            ),
            "decoy_scaffolds_nonzero": decoy_scaffolds,
            "active_mean": active[feature].mean(),
            "decoy_mean": decoy[feature].mean(),
            "active_median": active[feature].median(),
            "decoy_median": decoy[feature].median(),
            "overall_zero_percent": 100 * (values == 0).mean(),
            "overall_unique_values": values.nunique(),
            "overall_std": values.std(),
            "univariate_auc": auc,
            "univariate_auc_best_direction": auc_best_direction,
        })

feature_table = pd.DataFrame(feature_rows)
feature_table.to_csv(OUTPUT_FEATURES, index=False)

print("\nFEATURE SPARSITY AND DISCRIMINATION")
print(
    feature_table[
        (feature_table["fold"] == "all") &
        (feature_table["feature_type"] ==
         "pharmacophore_or_interaction")
    ][[
        "feature",
        "active_nonzero",
        "active_nonzero_percent",
        "active_scaffolds_nonzero",
        "decoy_nonzero",
        "decoy_nonzero_percent",
        "decoy_scaffolds_nonzero",
        "univariate_auc",
    ]].to_string(index=False, float_format="%.3f")
)


# ============================================================
# SCAFFOLD SUPPORT
# ============================================================

scaffold_rows = []

for feature in ALL_FEATURES:

    for label in [1, 0]:

        subset = data[data["label"] == label]

        for scaffold, group in subset.groupby("scaffold_group"):

            values = group[feature].astype(float)
            positive = values > 0

            scaffold_rows.append({
                "feature": feature,
                "label": label,
                "scaffold_group": scaffold,
                "n_compounds": len(group),
                "n_nonzero": int(positive.sum()),
                "nonzero_fraction": positive.mean(),
                "mean_value": values.mean(),
                "max_value": values.max(),
            })

scaffold_table = pd.DataFrame(scaffold_rows)
scaffold_table.to_csv(OUTPUT_SCAFFOLDS, index=False)


# ============================================================
# FEATURE CORRELATIONS
# ============================================================

correlations = data[ALL_FEATURES].corr(method="spearman")

correlations.to_csv(OUTPUT_CORRELATIONS)

print("\nFEATURE CORRELATIONS")
print(
    correlations.round(2).to_string()
)


# ============================================================
# SUMMARY
# ============================================================

print("\n" + "=" * 72)
print("AUDIT COMPLETE")
print("=" * 72)

print("\nFiles created:")

for path in [
    OUTPUT_FEATURES,
    OUTPUT_FOLDS,
    OUTPUT_CORRELATIONS,
    OUTPUT_SCAFFOLDS,
]:
    print(path)

print("\nInterpretation reminders:")
print("- Nonzero prevalence is not the same as predictive value.")
print("- Univariate AUC is descriptive, not a trained model.")
print("- Scaffold support helps identify chemical redundancy.")
print("- Correlation does not establish independent information.")
print("- No synthetic data, resampling, or model fitting was performed.")
