
from pathlib import Path
import warnings

import numpy as np
import pandas as pd

from scipy.stats import mannwhitneyu
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    balanced_accuracy_score,
)

warnings.filterwarnings("ignore")

# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

BENCHMARK_FILE = ROOT / "data/processed/kv7_benchmark_compounds.csv"
DECOY_FILE = ROOT / "data/processed/kv7_decoys.csv"
PREDICTION_FILE = ROOT / "reports/model_G_class_weight_predictions.csv"

OUT = ROOT / "reports"
OUT.mkdir(exist_ok=True)

FEATURES = [
    "mol_weight",
    "logp",
    "tpsa",
    "hbd",
    "hba",
    "rot_bonds",
    "formal_charge",
]

DEVELOPMENT_FOLDS = [3, 4]
RANDOM_STATE = 42
N_SPLITS = 5

# ============================================================
# LOAD DATA
# ============================================================

print("\nLoading datasets...")

benchmark = pd.read_csv(BENCHMARK_FILE)
decoys = pd.read_csv(DECOY_FILE)
predictions = pd.read_csv(PREDICTION_FILE)

benchmark["kind"] = "active"
benchmark["compound_id"] = benchmark["inchikey"]
benchmark["label"] = 1

decoys["kind"] = "decoy"
decoys["compound_id"] = decoys["decoy_id"]
decoys["label"] = 0

# Keep only development folds 3 and 4.
benchmark = benchmark[
    benchmark["fold"].isin(DEVELOPMENT_FOLDS)
].copy()

decoys = decoys[
    decoys["fold"].isin(DEVELOPMENT_FOLDS)
].copy()

# Combine full source dataset.
source = pd.concat(
    [benchmark, decoys],
    ignore_index=True,
    sort=False
)

source["compound_id"] = source["compound_id"].astype(str)

# Parent compound scaffold assignment for decoys.
# Decoys are grouped with their parent active compound
# to reduce leakage between related active/decoy structures.
parent_scaffold = benchmark.set_index("inchikey")[
    "murcko_scaffold"
].to_dict()

source["scaffold_group"] = source.get(
    "murcko_scaffold",
    pd.Series(index=source.index, dtype=object)
)

decoy_mask = source["kind"] == "decoy"

source.loc[decoy_mask, "scaffold_group"] = (
    source.loc[decoy_mask, "decoy_for"].map(parent_scaffold)
)

# Fallback grouping for any decoy whose parent scaffold
# is not available.
source["scaffold_group"] = source["scaffold_group"].fillna(
    source["compound_id"]
).astype(str)

print("\nFULL DEVELOPMENT DATASET")
print(source.groupby(["fold", "kind"]).size())

# ============================================================
# MATCH AGAINST MODEL G PREDICTIONS
# ============================================================

predictions["compound_id"] = predictions[
    "compound_id"
].astype(str)

matched_ids = set(predictions["compound_id"])

source["in_model_G"] = source["compound_id"].isin(matched_ids)

matched = source[source["in_model_G"]].copy()

missing = source[~source["in_model_G"]].copy()

print("\nMATCHING AUDIT")
print("Full source compounds:", len(source))
print("Matched Model G compounds:", len(matched))
print("Not in Model G:", len(missing))

print("\nMissing compounds:")
print(missing[["compound_id", "kind", "fold"]].to_string(index=False))

missing.to_csv(
    OUT / "decoy_bias_missing_from_model_G.csv",
    index=False
)

# ============================================================
# DESCRIPTOR AUDIT
# ============================================================

print("\nCalculating descriptor distributions...")

for col in FEATURES:
    source[col] = pd.to_numeric(source[col], errors="coerce")

distribution_rows = []
effect_rows = []

for feature in FEATURES:
    active = source.loc[
        source["kind"] == "active", feature
    ].dropna()

    decoy = source.loc[
        source["kind"] == "decoy", feature
    ].dropna()

    if len(active) == 0 or len(decoy) == 0:
        continue

    test = mannwhitneyu(
        active,
        decoy,
        alternative="two-sided"
    )

    pooled = np.sqrt(
        (
            active.var(ddof=1) * (len(active) - 1)
            + decoy.var(ddof=1) * (len(decoy) - 1)
        )
        / (len(active) + len(decoy) - 2)
    )

    standardized_difference = (
        active.mean() - decoy.mean()
    ) / pooled if pooled > 0 else np.nan

    distribution_rows.append({
        "feature": feature,
        "active_n": len(active),
        "decoy_n": len(decoy),
        "active_mean": active.mean(),
        "decoy_mean": decoy.mean(),
        "active_median": active.median(),
        "decoy_median": decoy.median(),
        "active_std": active.std(),
        "decoy_std": decoy.std(),
        "mann_whitney_p": test.pvalue,
    })

    effect_rows.append({
        "feature": feature,
        "standardized_mean_difference": standardized_difference,
        "absolute_effect_size": abs(standardized_difference),
    })

distributions = pd.DataFrame(distribution_rows)
effects = pd.DataFrame(effect_rows)

distributions.to_csv(
    OUT / "decoy_bias_descriptor_distributions.csv",
    index=False
)

effects.to_csv(
    OUT / "decoy_bias_effect_sizes.csv",
    index=False
)

print("\nDESCRIPTOR DISTRIBUTIONS")
print(distributions.round(4).to_string(index=False))

print("\nSTANDARDIZED EFFECT SIZES")
print(
    effects.sort_values(
        "absolute_effect_size",
        ascending=False
    ).round(4).to_string(index=False)
)

# ============================================================
# RETIGABINE SIMILARITY AUDIT
# ============================================================

if "sim_to_retigabine" in benchmark.columns:
    sim = benchmark[
        ["inchikey", "sim_to_retigabine"]
    ].copy()

    sim["sim_to_retigabine"] = pd.to_numeric(
        sim["sim_to_retigabine"],
        errors="coerce"
    )

    sim_summary = sim["sim_to_retigabine"].describe()

    sim_summary.to_csv(
        OUT / "decoy_bias_retigabine_similarity_summary.csv"
    )

    print("\nACTIVE RETIGABINE SIMILARITY")
    print(sim_summary)

if "max_sim_to_openers" in decoys.columns:
    decoy_sim = pd.to_numeric(
        decoys["max_sim_to_openers"],
        errors="coerce"
    )

    print("\nDECOY MAX SIMILARITY TO OPENERS")
    print(decoy_sim.describe())

# ============================================================
# SCAFFOLD AUDIT
# ============================================================

scaffold_summary = (
    source.groupby(["kind", "scaffold_group"])
    .agg(
        compound_count=("compound_id", "count"),
        fold_count=("fold", "nunique")
    )
    .reset_index()
)

scaffold_summary.to_csv(
    OUT / "decoy_bias_scaffold_summary.csv",
    index=False
)

print("\nSCAFFOLD COUNTS")
for kind in ["active", "decoy"]:
    subset = source[source["kind"] == kind]
    print(
        kind,
        "compounds:", len(subset),
        "scaffold groups:", subset["scaffold_group"].nunique()
    )

# ============================================================
# SCAFFOLD-AWARE PROPERTY-ONLY MODEL
# ============================================================

print("\nRunning scaffold-aware property-only models...")

model_data = matched.copy()

model_data[FEATURES] = model_data[FEATURES].apply(
    pd.to_numeric,
    errors="coerce"
)

model_data = model_data.dropna(
    subset=["label", "scaffold_group"]
).copy()

X = model_data[FEATURES]
y = model_data["label"].astype(int)
groups = model_data["scaffold_group"].astype(str)

if y.nunique() != 2:
    raise ValueError("Matched dataset must contain active and decoy compounds.")

# Group-aware folds. Stratification is attempted where possible.
cv = StratifiedGroupKFold(
    n_splits=N_SPLITS,
    shuffle=True,
    random_state=RANDOM_STATE
)

models = {
    "LogisticRegression": LogisticRegression(
        max_iter=3000,
        class_weight="balanced",
        random_state=RANDOM_STATE
    ),
    "RandomForest": RandomForestClassifier(
        n_estimators=500,
        min_samples_leaf=3,
        max_features="sqrt",
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1
    ),
    "ExtraTrees": ExtraTreesClassifier(
        n_estimators=500,
        min_samples_leaf=3,
        max_features="sqrt",
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1
    ),
}

results = []
prediction_rows = []

for model_name, estimator in models.items():

    oof = np.full(len(model_data), np.nan)

    for fold_number, (train_idx, test_idx) in enumerate(
        cv.split(X, y, groups)
    ):

        X_train = X.iloc[train_idx]
        X_test = X.iloc[test_idx]

        y_train = y.iloc[train_idx]
        y_test = y.iloc[test_idx]

        # Skip impossible single-class training folds.
        if y_train.nunique() < 2:
            continue

        if model_name == "LogisticRegression":
            model = Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("classifier", estimator),
            ])
        else:
            model = Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("classifier", estimator),
            ])

        model.fit(X_train, y_train)

        probabilities = model.predict_proba(X_test)[:, 1]

        oof[test_idx] = probabilities

        for idx, probability in zip(test_idx, probabilities):
            prediction_rows.append({
                "model": model_name,
                "compound_id": model_data.iloc[idx]["compound_id"],
                "kind": model_data.iloc[idx]["kind"],
                "label": int(y.iloc[idx]),
                "fold": int(model_data.iloc[idx]["fold"]),
                "scaffold_group": groups.iloc[idx],
                "property_only_score": probability,
            })

    valid = np.isfinite(oof)

    if valid.sum() == 0:
        continue

    y_valid = y.iloc[np.where(valid)[0]]
    pred_valid = oof[valid]

    results.append({
        "model": model_name,
        "n_evaluated": int(valid.sum()),
        "roc_auc": roc_auc_score(y_valid, pred_valid),
        "pr_auc": average_precision_score(y_valid, pred_valid),
        "balanced_accuracy_at_0_5": balanced_accuracy_score(
            y_valid,
            pred_valid >= 0.5
        ),
    })

    print(
        model_name,
        "ROC-AUC:", round(results[-1]["roc_auc"], 4),
        "PR-AUC:", round(results[-1]["pr_auc"], 4),
        "n:", int(valid.sum())
    )

model_results = pd.DataFrame(results)
model_predictions = pd.DataFrame(prediction_rows)

model_results.to_csv(
    OUT / "decoy_bias_property_model_metrics.csv",
    index=False
)

model_predictions.to_csv(
    OUT / "decoy_bias_property_model_predictions.csv",
    index=False
)

# ============================================================
# MODEL G COMPARISON ON IDENTICAL COMPOUNDS
# ============================================================

print("\nComparing property-only models with Model G...")

g = predictions[
    predictions["compound_id"].isin(
        model_data["compound_id"]
    )
].copy()

g = g.drop_duplicates("compound_id")

g["label"] = pd.to_numeric(g["label"], errors="coerce")

comparison_rows = []

if len(g) > 0 and g["label"].nunique() == 2:

    comparison_rows.append({
        "model": "Model_G_unweighted",
        "n": len(g),
        "roc_auc": roc_auc_score(
            g["label"],
            g["G_unweighted"]
        ),
        "pr_auc": average_precision_score(
            g["label"],
            g["G_unweighted"]
        ),
    })

    comparison_rows.append({
        "model": "Model_G_balanced",
        "n": len(g),
        "roc_auc": roc_auc_score(
            g["label"],
            g["G_balanced"]
        ),
        "pr_auc": average_precision_score(
            g["label"],
            g["G_balanced"]
        ),
    })

comparison = pd.DataFrame(comparison_rows)

if not model_results.empty:
    property_comparison = model_results[
        ["model", "roc_auc", "pr_auc"]
    ].copy()

    property_comparison["n"] = model_results["n_evaluated"]

    comparison = pd.concat(
        [comparison, property_comparison],
        ignore_index=True
    )

comparison.to_csv(
    OUT / "decoy_bias_model_comparison.csv",
    index=False
)

print("\nMODEL COMPARISON")
print(comparison.round(4).to_string(index=False))

# ============================================================
# TEXT SUMMARY
# ============================================================

summary_file = OUT / "decoy_bias_audit_summary.txt"

with open(summary_file, "w", encoding="utf-8") as f:

    f.write("MODEL G DECOY-BIAS AUDIT\n")
    f.write("=" * 60 + "\n\n")

    f.write(f"Full development dataset: {len(source)}\n")
    f.write(f"Matched Model G compounds: {len(matched)}\n")
    f.write(f"Not in Model G: {len(missing)}\n\n")

    f.write("FULL SOURCE COUNTS\n")
    f.write(source.groupby(["fold", "kind"]).size().to_string())
    f.write("\n\n")

    f.write("MISSING FROM MODEL G\n")
    if len(missing):
        f.write(
            missing[["compound_id", "kind", "fold"]]
            .to_string(index=False)
        )
    else:
        f.write("None")
    f.write("\n\n")

    f.write("DESCRIPTOR DISTRIBUTIONS\n")
    f.write(distributions.round(5).to_string(index=False))
    f.write("\n\n")

    f.write("STANDARDIZED EFFECT SIZES\n")
    f.write(
        effects.sort_values(
            "absolute_effect_size",
            ascending=False
        ).round(5).to_string(index=False)
    )
    f.write("\n\n")

    f.write("PROPERTY-ONLY MODEL METRICS\n")
    f.write(model_results.round(5).to_string(index=False))
    f.write("\n\n")

    f.write("MODEL COMPARISON\n")
    f.write(comparison.round(5).to_string(index=False))
    f.write("\n\n")

    f.write("INTERPRETATION NOTES\n")
    f.write(
        "- Property-only performance is a diagnostic for possible "
        "decoy construction bias.\n"
    )
    f.write(
        "- It is not evidence that the compounds are experimentally inactive.\n"
    )
    f.write(
        "- Scaffold-aware validation groups decoys with their parent "
        "active scaffold where available.\n"
    )
    f.write(
        "- The property-only model uses the matched Model G compound set.\n"
    )
    f.write(
        "- Folds 0, 1 and 2 were excluded from this audit.\n"
    )
    f.write(
        "- Model G was not retrained or modified.\n"
    )

print("\n" + "=" * 60)
print("DECOY-BIAS AUDIT COMPLETE")
print("=" * 60)

print("\nReports saved:")
print("reports/decoy_bias_audit_summary.txt")
print("reports/decoy_bias_descriptor_distributions.csv")
print("reports/decoy_bias_effect_sizes.csv")
print("reports/decoy_bias_scaffold_summary.csv")
print("reports/decoy_bias_property_model_metrics.csv")
print("reports/decoy_bias_property_model_predictions.csv")
print("reports/decoy_bias_model_comparison.csv")
print("reports/decoy_bias_missing_from_model_G.csv")
print("reports/decoy_bias_retigabine_similarity_summary.csv")

print("\nPlease inspect the summary and metrics before interpreting results.")
