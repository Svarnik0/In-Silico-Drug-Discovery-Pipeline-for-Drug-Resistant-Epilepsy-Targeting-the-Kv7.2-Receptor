
from pathlib import Path
import pandas as pd
import numpy as np
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold


# ============================================================
# PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

BENCHMARK_FILE = ROOT / "data" / "processed" / "kv7_benchmark_compounds.csv"
DECOY_FILE = ROOT / "data" / "processed" / "kv7_decoys.csv"
PREDICTION_FILE = ROOT / "reports" / "model_G_class_weight_predictions.csv"

OUT_DIR = ROOT / "reports"
OUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# HELPERS
# ============================================================

def read_csv(path, description):
    if not path.exists():
        raise FileNotFoundError(
            f"{description} not found:\n{path}"
        )

    df = pd.read_csv(path)

    print(f"{description}: {len(df)} rows")
    print(f"  Columns: {list(df.columns)}")

    return df


def clean_string(series):
    return series.astype("string").str.strip()


def make_scaffold(smiles):
    if pd.isna(smiles):
        return pd.NA

    mol = Chem.MolFromSmiles(str(smiles))

    if mol is None:
        return pd.NA

    scaffold = MurckoScaffold.GetScaffoldForMol(mol)

    if scaffold is None or scaffold.GetNumAtoms() == 0:
        return "ACYCLIC"

    return Chem.MolToSmiles(
        scaffold,
        canonical=True
    )


def normalise_inchikey(value):
    if pd.isna(value):
        return pd.NA

    value = str(value).strip()

    if not value or value.lower() in {"nan", "none"}:
        return pd.NA

    return value.upper()


def write_report(lines, filename):
    path = OUT_DIR / filename
    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nSaved report: {path}")


# ============================================================
# LOAD DATA
# ============================================================

print("\n" + "=" * 70)
print("MODEL G COVERAGE AND DECOY MAPPING AUDIT")
print("=" * 70)

benchmark = read_csv(
    BENCHMARK_FILE,
    "Benchmark dataset"
)

decoys = read_csv(
    DECOY_FILE,
    "Decoy dataset"
)

predictions = read_csv(
    PREDICTION_FILE,
    "Model G prediction file"
)


# ============================================================
# CHECK REQUIRED COLUMNS
# ============================================================

required_benchmark = {
    "inchikey",
    "smiles",
    "fold",
    "murcko_scaffold"
}

required_decoys = {
    "smiles",
    "decoy_for",
    "fold"
}

required_predictions = {
    "compound_id",
    "kind",
    "fold",
    "label",
    "G_D_plus_VSD"
}

for name, df, required in [
    ("benchmark", benchmark, required_benchmark),
    ("decoys", decoys, required_decoys),
    ("predictions", predictions, required_predictions),
]:
    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"{name} is missing required columns: {sorted(missing)}"
        )


# ============================================================
# NORMALISE IDENTIFIERS
# ============================================================

benchmark["compound_id"] = benchmark["inchikey"].apply(
    normalise_inchikey
)

benchmark["kind"] = "active"

decoys["compound_id"] = (
    decoys["decoy_id"].astype("string").str.strip()
    if "decoy_id" in decoys.columns
    else pd.NA
)

decoys["kind"] = "decoy"

predictions["compound_id"] = (
    predictions["compound_id"]
    .astype("string")
    .str.strip()
)

predictions["kind"] = (
    predictions["kind"]
    .astype("string")
    .str.strip()
    .str.lower()
)

for df in [benchmark, decoys, predictions]:
    df["fold"] = pd.to_numeric(
        df["fold"],
        errors="coerce"
    )


# ============================================================
# SOURCE DATA: FOLDS 3 AND 4
# ============================================================

benchmark_dev = benchmark[
    benchmark["fold"].isin([3, 4])
].copy()

decoys_dev = decoys[
    decoys["fold"].isin([3, 4])
].copy()

source = pd.concat(
    [
        benchmark_dev,
        decoys_dev
    ],
    ignore_index=True,
    sort=False
)

source["compound_id"] = source["compound_id"].astype("string")

predictions_dev = predictions[
    predictions["fold"].isin([3, 4])
].copy()

print("\n" + "=" * 70)
print("SOURCE DATA COUNTS: FOLDS 3 AND 4")
print("=" * 70)

print(
    source.groupby(["fold", "kind"], dropna=False)
    .size()
    .to_string()
)

print("\nPrediction file counts:")
print(
    predictions_dev.groupby(["fold", "kind"], dropna=False)
    .size()
    .to_string()
)


# ============================================================
# 1. IDENTIFIER QUALITY AUDIT
# ============================================================

print("\n" + "=" * 70)
print("1. IDENTIFIER QUALITY")
print("=" * 70)

identifier_rows = []

for name, df in [
    ("benchmark", benchmark_dev),
    ("decoys", decoys_dev),
    ("predictions", predictions_dev)
]:
    ids = df["compound_id"]

    identifier_rows.append({
        "dataset": name,
        "rows": len(df),
        "missing_ids": int(ids.isna().sum()),
        "blank_ids": int(
            ids.fillna("").astype(str).str.strip().eq("").sum()
        ),
        "unique_nonmissing_ids": int(ids.nunique(dropna=True)),
        "duplicate_nonmissing_rows": int(
            ids.notna().sum() - ids.dropna().nunique()
        )
    })

identifier_audit = pd.DataFrame(identifier_rows)

print(identifier_audit.to_string(index=False))

identifier_audit.to_csv(
    OUT_DIR / "model_G_coverage_identifier_audit.csv",
    index=False
)


# ============================================================
# 2. MATCH SOURCE COMPOUNDS TO MODEL G
# ============================================================

valid_prediction_ids = set(
    predictions_dev["compound_id"]
    .dropna()
    .astype(str)
)

source["in_model_G"] = (
    source["compound_id"]
    .astype("string")
    .isin(valid_prediction_ids)
)

missing = source[
    ~source["in_model_G"]
].copy()

matched = source[
    source["in_model_G"]
].copy()

print("\n" + "=" * 70)
print("2. MODEL G COVERAGE")
print("=" * 70)

print(f"Source compounds: {len(source)}")
print(f"Matched to Model G: {len(matched)}")
print(f"Missing from Model G: {len(missing)}")

print("\nMissing compounds by fold and kind:")
print(
    missing.groupby(["fold", "kind"], dropna=False)
    .size()
    .to_string()
)

print("\nMatched compounds by fold and kind:")
print(
    matched.groupby(["fold", "kind"], dropna=False)
    .size()
    .to_string()
)

missing.to_csv(
    OUT_DIR / "model_G_coverage_missing_compounds.csv",
    index=False
)

matched.to_csv(
    OUT_DIR / "model_G_coverage_matched_source_compounds.csv",
    index=False
)


# ============================================================
# 3. CHECK WHY ACTIVE COMPOUNDS ARE MISSING
# ============================================================

print("\n" + "=" * 70)
print("3. MISSING ACTIVE COMPOUND ANALYSIS")
print("=" * 70)

missing_actives = missing[
    missing["kind"] == "active"
].copy()

benchmark_ids = set(
    benchmark_dev["compound_id"]
    .dropna()
    .astype(str)
)

prediction_active_ids = set(
    predictions_dev.loc[
        predictions_dev["kind"] == "active",
        "compound_id"
    ]
    .dropna()
    .astype(str)
)

print(f"Benchmark active IDs in folds 3/4: {len(benchmark_ids)}")
print(f"Model G active IDs in folds 3/4: {len(prediction_active_ids)}")
print(f"Missing benchmark active IDs: {len(missing_actives)}")

if "class" in missing_actives.columns:
    print("\nMissing active compounds by activity class:")
    print(
        missing_actives["class"]
        .value_counts(dropna=False)
        .to_string()
    )

if "site_hint" in missing_actives.columns:
    print("\nMissing active compounds by site_hint:")
    print(
        missing_actives["site_hint"]
        .value_counts(dropna=False)
        .to_string()
    )

if "smiles" in missing_actives.columns:
    missing_actives["smiles_valid"] = (
        missing_actives["smiles"]
        .apply(lambda x: Chem.MolFromSmiles(str(x)) is not None)
    )

    print("\nMissing active SMILES validity:")
    print(
        missing_actives["smiles_valid"]
        .value_counts(dropna=False)
        .to_string()
    )

missing_actives.to_csv(
    OUT_DIR / "model_G_coverage_missing_actives.csv",
    index=False
)


# ============================================================
# 4. CHECK DECOY IDENTIFIERS AND PARENT MAPPING
# ============================================================

print("\n" + "=" * 70)
print("4. DECOY IDENTIFIER AND PARENT MAPPING")
print("=" * 70)

decoy_id_column = (
    "decoy_id"
    if "decoy_id" in decoys.columns
    else None
)

if decoy_id_column:
    decoys_dev["decoy_id_clean"] = (
        decoys_dev[decoy_id_column]
        .astype("string")
        .str.strip()
    )
else:
    decoys_dev["decoy_id_clean"] = pd.NA

decoys_dev["decoy_id_missing"] = (
    decoys_dev["decoy_id_clean"].isna()
    | decoys_dev["decoy_id_clean"].eq("")
)

print(
    "Decoys with missing IDs:",
    int(decoys_dev["decoy_id_missing"].sum())
)

print("\nExamples of decoys with missing IDs:")

print(
    decoys_dev.loc[
        decoys_dev["decoy_id_missing"],
        ["compound_id", "decoy_for", "fold", "smiles"]
    ]
    .head(20)
    .to_string(index=False)
)

# Parent identifiers should refer to benchmark InChIKeys.
decoys_dev["decoy_for_clean"] = (
    decoys_dev["decoy_for"]
    .apply(normalise_inchikey)
)

decoys_dev["parent_exists_in_benchmark"] = (
    decoys_dev["decoy_for_clean"]
    .isin(benchmark["compound_id"])
)

decoys_dev["parent_exists_in_dev_folds"] = (
    decoys_dev["decoy_for_clean"]
    .isin(benchmark_dev["compound_id"])
)

print("\nDecoy parent mapping:")
print(
    decoys_dev[
        [
            "decoy_for_clean",
            "parent_exists_in_benchmark",
            "parent_exists_in_dev_folds"
        ]
    ]
    .value_counts(dropna=False)
    .to_string()
)

decoys_dev.to_csv(
    OUT_DIR / "model_G_coverage_decoy_parent_audit.csv",
    index=False
)


# ============================================================
# 5. CHECK DECOY PARENT FOLD CONSISTENCY
# ============================================================

print("\n" + "=" * 70)
print("5. DECOY PARENT FOLD CONSISTENCY")
print("=" * 70)

parent_fold_lookup = (
    benchmark[
        ["compound_id", "fold", "murcko_scaffold"]
    ]
    .drop_duplicates("compound_id")
    .rename(columns={
        "compound_id": "parent_id",
        "fold": "parent_fold",
        "murcko_scaffold": "parent_scaffold"
    })
)

decoy_parent_audit = decoys_dev.merge(
    parent_fold_lookup,
    left_on="decoy_for_clean",
    right_on="parent_id",
    how="left"
)

decoy_parent_audit["fold_matches_parent"] = (
    decoy_parent_audit["fold"]
    == decoy_parent_audit["parent_fold"]
)

print("\nParent fold match summary:")
print(
    decoy_parent_audit["fold_matches_parent"]
    .value_counts(dropna=False)
    .to_string()
)

print("\nDecoys whose fold differs from parent fold:")
print(
    decoy_parent_audit.loc[
        decoy_parent_audit["fold_matches_parent"] == False,
        [
            "compound_id",
            "decoy_for_clean",
            "fold",
            "parent_fold",
            "parent_scaffold"
        ]
    ]
    .head(30)
    .to_string(index=False)
)

decoy_parent_audit.to_csv(
    OUT_DIR / "model_G_coverage_decoy_parent_fold_audit.csv",
    index=False
)


# ============================================================
# 6. CHECK SCAFFOLD OVERLAP BETWEEN FOLDS
# ============================================================

print("\n" + "=" * 70)
print("6. ACTIVE SCAFFOLD OVERLAP BETWEEN FOLDS")
print("=" * 70)

active_scaffolds = benchmark_dev[
    ["compound_id", "fold", "murcko_scaffold"]
].copy()

active_scaffolds["murcko_scaffold"] = (
    active_scaffolds["murcko_scaffold"]
    .fillna("MISSING_SCAFFOLD")
)

fold3_scaffolds = set(
    active_scaffolds.loc[
        active_scaffolds["fold"] == 3,
        "murcko_scaffold"
    ]
)

fold4_scaffolds = set(
    active_scaffolds.loc[
        active_scaffolds["fold"] == 4,
        "murcko_scaffold"
    ]
)

shared_scaffolds = fold3_scaffolds.intersection(
    fold4_scaffolds
)

print(f"Fold 3 active scaffolds: {len(fold3_scaffolds)}")
print(f"Fold 4 active scaffolds: {len(fold4_scaffolds)}")
print(f"Shared active scaffolds: {len(shared_scaffolds)}")

if shared_scaffolds:
    print("\nShared scaffolds:")
    for scaffold in sorted(shared_scaffolds):
        print(scaffold)


# ============================================================
# 7. DECOY PARENT SCAFFOLD DISTRIBUTION
# ============================================================

print("\n" + "=" * 70)
print("7. DECOY PARENT SCAFFOLD DISTRIBUTION")
print("=" * 70)

if "parent_scaffold" in decoy_parent_audit.columns:
    scaffold_counts = (
        decoy_parent_audit
        .groupby(
            ["fold", "parent_scaffold"],
            dropna=False
        )
        .size()
        .reset_index(name="n_decoys")
        .sort_values(
            ["fold", "n_decoys"],
            ascending=[True, False]
        )
    )

    print("\nLargest decoy parent scaffold groups:")
    print(scaffold_counts.head(30).to_string(index=False))

    scaffold_counts.to_csv(
        OUT_DIR / "model_G_coverage_decoy_scaffold_counts.csv",
        index=False
    )


# ============================================================
# 8. CHECK WHETHER PREDICTIONS HAVE DUPLICATE IDS
# ============================================================

print("\n" + "=" * 70)
print("8. MODEL G PREDICTION ID DUPLICATES")
print("=" * 70)

prediction_duplicates = predictions_dev[
    predictions_dev["compound_id"].duplicated(keep=False)
].copy()

print(
    "Rows with duplicated compound IDs:",
    len(prediction_duplicates)
)

if not prediction_duplicates.empty:
    print(
        prediction_duplicates[
            ["compound_id", "kind", "fold", "label", "G_D_plus_VSD"]
        ]
        .sort_values("compound_id")
        .head(50)
        .to_string(index=False)
    )

prediction_duplicates.to_csv(
    OUT_DIR / "model_G_coverage_prediction_duplicates.csv",
    index=False
)


# ============================================================
# 9. FAIR COMPARISON DATASET
# ============================================================

print("\n" + "=" * 70)
print("9. FAIR COMPARISON DATASET")
print("=" * 70)

# Only retain source compounds that have a prediction.
# This produces a shared evaluation population for comparing
# Model G against property-only models.

comparison = predictions_dev.merge(
    source,
    on=["compound_id", "kind", "fold"],
    how="inner",
    suffixes=("_prediction", "_source"),
    validate="one_to_one"
)

print(f"Prediction rows in folds 3/4: {len(predictions_dev)}")
print(f"Rows matched to source data: {len(comparison)}")

print("\nMatched comparison set by fold and kind:")
print(
    comparison.groupby(["fold", "kind"], dropna=False)
    .size()
    .to_string()
)

# Check that the prediction label agrees with the source kind.
comparison["expected_label"] = (
    comparison["kind"].map({
        "active": 1,
        "decoy": 0
    })
)

comparison["label_matches_kind"] = (
    pd.to_numeric(
        comparison["label"],
        errors="coerce"
    )
    == comparison["expected_label"]
)

print("\nPrediction label agrees with kind:")
print(
    comparison["label_matches_kind"]
    .value_counts(dropna=False)
    .to_string()
)

comparison.to_csv(
    OUT_DIR / "model_G_coverage_fair_comparison_dataset.csv",
    index=False
)


# ============================================================
# 10. FAIR FOLD-TO-FOLD PROPERTY MODEL DESIGN
# ============================================================

print("\n" + "=" * 70)
print("10. PREDEFINED FOLD DESIGN")
print("=" * 70)

print(
    "The intended cross-fold comparison is:\n"
    "  Train on fold 3, test on fold 4.\n"
    "  Train on fold 4, test on fold 3.\n"
)

for fold in [3, 4]:
    subset = comparison[
        comparison["fold"] == fold
    ]

    n_active = int((subset["kind"] == "active").sum())
    n_decoy = int((subset["kind"] == "decoy").sum())

    print(
        f"Fold {fold}: {len(subset)} compounds; "
        f"{n_active} active; {n_decoy} decoy"
    )

print(
    "\nImportant: the fold-to-fold comparison is only valid "
    "if the feature generation and training procedure also "
    "respect these folds. Do not use predictions trained on "
    "the held-out fold."
)


# ============================================================
# 11. WRITE SUMMARY REPORT
# ============================================================

lines = []

lines.append("MODEL G COVERAGE AND DECOY MAPPING AUDIT")
lines.append("=" * 60)
lines.append("")

lines.append("SOURCE DATA")
lines.append(f"Benchmark rows, folds 3/4: {len(benchmark_dev)}")
lines.append(f"Decoy rows, folds 3/4: {len(decoys_dev)}")
lines.append(f"Combined source rows: {len(source)}")
lines.append("")

lines.append("MODEL G COVERAGE")
lines.append(f"Prediction rows, folds 3/4: {len(predictions_dev)}")
lines.append(f"Matched source rows: {len(matched)}")
lines.append(f"Missing source rows: {len(missing)}")
lines.append("")

lines.append("MISSING BY FOLD AND KIND")
lines.append(
    missing.groupby(["fold", "kind"], dropna=False)
    .size()
    .to_string()
)
lines.append("")

lines.append("IDENTIFIER AUDIT")
lines.append(identifier_audit.to_string(index=False))
lines.append("")

lines.append("DECOY ID AUDIT")
lines.append(
    f"Decoy rows with missing IDs: "
    f"{int(decoys_dev['decoy_id_missing'].sum())}"
)
lines.append("")

lines.append("DECOY PARENT MAPPING")
lines.append(
    decoys_dev["parent_exists_in_benchmark"]
    .value_counts(dropna=False)
    .to_string()
)
lines.append("")

lines.append("DECOY PARENT FOLD MATCH")
lines.append(
    decoy_parent_audit["fold_matches_parent"]
    .value_counts(dropna=False)
    .to_string()
)
lines.append("")

lines.append("ACTIVE SCAFFOLD OVERLAP")
lines.append(f"Fold 3 scaffolds: {len(fold3_scaffolds)}")
lines.append(f"Fold 4 scaffolds: {len(fold4_scaffolds)}")
lines.append(f"Shared scaffolds: {len(shared_scaffolds)}")
lines.append("")

lines.append("PREDICTION DUPLICATES")
lines.append(
    f"Rows with duplicated IDs: {len(prediction_duplicates)}"
)
lines.append("")

lines.append("FAIR COMPARISON DATASET")
lines.append(f"Matched rows: {len(comparison)}")
lines.append(
    comparison.groupby(["fold", "kind"], dropna=False)
    .size()
    .to_string()
)
lines.append("")

lines.append("OUTPUT FILES")
lines.append("model_G_coverage_identifier_audit.csv")
lines.append("model_G_coverage_missing_compounds.csv")
lines.append("model_G_coverage_missing_actives.csv")
lines.append("model_G_coverage_matched_source_compounds.csv")
lines.append("model_G_coverage_decoy_parent_audit.csv")
lines.append("model_G_coverage_decoy_parent_fold_audit.csv")
lines.append("model_G_coverage_decoy_scaffold_counts.csv")
lines.append("model_G_coverage_prediction_duplicates.csv")
lines.append("model_G_coverage_fair_comparison_dataset.csv")

write_report(
    lines,
    "model_G_coverage_audit_summary.txt"
)

print("\n" + "=" * 70)
print("AUDIT COMPLETE")
print("=" * 70)
print("No source datasets or Model G predictions were modified.")
