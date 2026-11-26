
from pathlib import Path
import sys
import pandas as pd

# ============================================================
# CONFIGURATION
# ============================================================

BASELINE_FILE = Path("../reports/baseline_scores_uncapped.csv")
DOCKING_FILE = Path("../docking/results/pore_7CR2_scores_backup.csv")

SER303_FILE = Path("../reports/pose_analysis_pore_7CR2_compounds.csv")
MULTIPOSE_FILE = Path("../reports/pore_7CR2_hbond_compounds_all.csv")

OUTPUT_DIR = Path("../reports/feature_join_audit")

# Audit development folds only. Do not inspect locked folds here.
DEV_FOLDS = [3, 4]

KEYS = ["compound_id", "kind", "fold"]


# ============================================================
# HELPERS
# ============================================================

def load_csv(path, label):
    if not path.exists():
        raise FileNotFoundError(
            f"{label} file not found: {path.resolve()}"
        )

    df = pd.read_csv(path)

    required = ["compound_id", "kind"]
    missing = [c for c in required if c not in df.columns]

    if missing:
        raise ValueError(
            f"{label} is missing required columns: {missing}"
        )

    df["compound_id"] = df["compound_id"].astype(str).str.strip()
    df["kind"] = df["kind"].astype(str).str.strip()

    if "fold" in df.columns:
        df["fold"] = pd.to_numeric(df["fold"], errors="coerce")

    print(f"\nLoaded {label}: {path}")
    print(f"Rows: {len(df):,}")
    print(f"Columns: {list(df.columns)}")

    return df


def report_duplicates(df, label, keys):
    duplicates = df[df.duplicated(keys, keep=False)].copy()

    print(f"\n{label} duplicate check:")
    print(f"Duplicate rows on {keys}: {len(duplicates):,}")

    if not duplicates.empty:
        print(duplicates[keys].head(10).to_string(index=False))

    return duplicates


def compare_key_sets(left, right, keys, left_name, right_name):
    left_keys = set(map(tuple, left[keys].drop_duplicates().values))
    right_keys = set(map(tuple, right[keys].drop_duplicates().values))

    only_left = left_keys - right_keys
    only_right = right_keys - left_keys

    print(f"\nKey comparison: {left_name} vs {right_name}")
    print(f"Keys only in {left_name}: {len(only_left):,}")
    print(f"Keys only in {right_name}: {len(only_right):,}")

    return only_left, only_right


def write_csv(df, filename):
    path = OUTPUT_DIR / filename
    df.to_csv(path, index=False)
    print(f"Saved: {path}")
    return path


# ============================================================
# LOAD DATA
# ============================================================

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

baseline = load_csv(BASELINE_FILE, "Baseline")
docking = load_csv(DOCKING_FILE, "Docking")
ser303 = load_csv(SER303_FILE, "SER303")
multipose = load_csv(MULTIPOSE_FILE, "Multi-pose")

# Require fold information for the primary benchmark.
for label, df in [
    ("Baseline", baseline),
    ("Docking", docking),
    ("SER303", ser303),
    ("Multi-pose", multipose),
]:
    if "fold" not in df.columns:
        raise ValueError(
            f"{label} file has no 'fold' column. "
            "Cannot verify fold consistency."
        )


# ============================================================
# FILTER DEVELOPMENT FOLDS
# ============================================================

baseline = baseline[baseline["fold"].isin(DEV_FOLDS)].copy()
docking = docking[docking["fold"].isin(DEV_FOLDS)].copy()
ser303 = ser303[ser303["fold"].isin(DEV_FOLDS)].copy()
multipose = multipose[multipose["fold"].isin(DEV_FOLDS)].copy()

print("\n" + "=" * 65)
print("DEVELOPMENT FOLD COUNTS")
print("=" * 65)

for label, df in [
    ("Baseline", baseline),
    ("Docking", docking),
    ("SER303", ser303),
    ("Multi-pose", multipose),
]:
    print(f"\n{label}:")
    print(df.groupby(["fold", "kind"]).size().to_string())


# ============================================================
# DUPLICATE CHECKS
# ============================================================

duplicate_tables = {}

for label, df in [
    ("baseline", baseline),
    ("docking", docking),
    ("ser303", ser303),
    ("multipose", multipose),
]:
    duplicate_tables[label] = report_duplicates(
        df, label, KEYS
    )

    if not duplicate_tables[label].empty:
        write_csv(
            duplicate_tables[label],
            f"duplicates_{label}.csv"
        )


# ============================================================
# BASELINE + DOCKING JOIN
# ============================================================

print("\n" + "=" * 65)
print("BASELINE / DOCKING JOIN")
print("=" * 65)

baseline_docking = baseline.merge(
    docking,
    on=KEYS,
    how="outer",
    suffixes=("_baseline", "_docking"),
    indicator=True,
    validate="one_to_one",
)

print("\nJoin status:")
print(baseline_docking["_merge"].value_counts().to_string())

baseline_only = baseline_docking[
    baseline_docking["_merge"] == "left_only"
].copy()

docking_only = baseline_docking[
    baseline_docking["_merge"] == "right_only"
].copy()

matched = baseline_docking[
    baseline_docking["_merge"] == "both"
].copy()

write_csv(baseline_only, "baseline_without_docking.csv")
write_csv(docking_only, "docking_without_baseline.csv")

print(f"\nMatched records: {len(matched):,}")
print(f"Baseline-only records: {len(baseline_only):,}")
print(f"Docking-only records: {len(docking_only):,}")


# ============================================================
# FEATURE JOIN FUNCTION
# ============================================================

def join_feature(
    benchmark,
    feature_df,
    feature_name,
    feature_column,
):
    print("\n" + "=" * 65)
    print(f"{feature_name.upper()} FEATURE JOIN")
    print("=" * 65)

    if feature_column not in feature_df.columns:
        raise ValueError(
            f"{feature_name} feature column '{feature_column}' "
            f"not found. Available columns: {list(feature_df.columns)}"
        )

    # All feature files must be checked on compound_id, kind, and fold.
    # This prevents a feature from another fold being silently assigned.
    feature_keys = ["compound_id", "kind", "fold"]

    feature_subset = feature_df[
        feature_keys + [feature_column]
    ].copy()

    # Rename to avoid collisions.
    feature_subset = feature_subset.rename(
        columns={feature_column: f"{feature_name}_feature"}
    )

    duplicates = feature_subset[
        feature_subset.duplicated(feature_keys, keep=False)
    ]

    if not duplicates.empty:
        raise ValueError(
            f"{feature_name} has duplicate feature records. "
            "Resolve duplicates before merging."
        )

    result = benchmark.merge(
        feature_subset,
        on=feature_keys,
        how="outer",
        indicator=f"_{feature_name}_merge",
        validate="one_to_one",
    )

    print("\nFeature join status:")
    print(result["_merge"].value_counts().to_string())

    merge_col = f"_{feature_name}_merge"

    benchmark_without_feature = result[
        result[merge_col] == "left_only"
        ].copy()

    feature_without_benchmark = result[
        result[merge_col] == "right_only"
        ].copy()

    matched_feature = result[
        result[merge_col] == "both"
        ].copy()

    print(f"\nBenchmark records: {len(benchmark):,}")
    print(f"Feature records: {len(feature_subset):,}")
    print(f"Matched records: {len(matched_feature):,}")
    print(
        f"Benchmark records missing feature: "
        f"{len(benchmark_without_feature):,}"
    )
    print(
        f"Feature records missing benchmark: "
        f"{len(feature_without_benchmark):,}"
    )

    # Check missing feature values even when a matching row exists.
    missing_values = matched_feature[
        matched_feature[f"{feature_name}_feature"].isna()
    ]

    print(
        f"Matched rows with null feature values: "
        f"{len(missing_values):,}"
    )

    write_csv(
        benchmark_without_feature,
        f"{feature_name}_missing_from_benchmark.csv"
    )

    write_csv(
        feature_without_benchmark,
        f"{feature_name}_without_benchmark.csv"
    )

    write_csv(
        missing_values,
        f"{feature_name}_null_values.csv"
    )

    write_csv(
        matched_feature,
        f"{feature_name}_matched_audit.csv"
    )

    return matched_feature


# ============================================================
# SER303 JOIN
# ============================================================

ser303_joined = join_feature(
    benchmark=matched,
    feature_df=ser303,
    feature_name="ser303",
    feature_column="hit_S303",
)


# ============================================================
# MULTI-POSE JOIN
# ============================================================

multipose_joined = join_feature(
    benchmark=matched,
    feature_df=multipose,
    feature_name="multipose",
    feature_column="hbond_pose_fraction",
)


# ============================================================
# COMBINED COMPLETE-CASE AUDIT
# ============================================================

print("\n" + "=" * 65)
print("COMBINED FEATURE AUDIT")
print("=" * 65)

# Keep only benchmark records that matched both feature files.
ser303_keys = set(
    map(tuple, ser303_joined[KEYS].drop_duplicates().values)
)

multipose_keys = set(
    map(tuple, multipose_joined[KEYS].drop_duplicates().values)
)

common_keys = ser303_keys.intersection(multipose_keys)

common_key_df = pd.DataFrame(
    list(common_keys),
    columns=KEYS,
)

combined = matched.merge(
    common_key_df,
    on=KEYS,
    how="inner",
    validate="one_to_one",
)

combined = combined.merge(
    ser303[KEYS + ["hit_S303"]],
    on=KEYS,
    how="left",
    validate="one_to_one",
)

combined = combined.merge(
    multipose[KEYS + ["hbond_pose_fraction"]],
    on=KEYS,
    how="left",
    validate="one_to_one",
)

print(f"Baseline + docking matched: {len(matched):,}")
print(f"Matched all feature files: {len(combined):,}")

print("\nFeature missingness:")
print(
    combined[
        ["hit_S303", "hbond_pose_fraction"]
    ].isna().sum().to_string()
)

print("\nFinal fold counts:")
print(
    combined.groupby(["fold", "kind"])
    .size()
    .to_string()
)

# Verify feature values are present.
complete = combined.dropna(
    subset=["hit_S303", "hbond_pose_fraction"]
).copy()

print("\nComplete-case counts:")
print(f"Rows: {len(complete):,}")
print(
    complete.groupby(["fold", "kind"])
    .size()
    .to_string()
)

write_csv(combined, "combined_feature_join_audit.csv")
write_csv(complete, "combined_complete_case_audit.csv")


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n" + "=" * 65)
print("FINAL AUDIT SUMMARY")
print("=" * 65)

checks = {
    "Baseline unique on compound_id/kind/fold":
        duplicate_tables["baseline"].empty,

    "Docking unique on compound_id/kind/fold":
        duplicate_tables["docking"].empty,

    "SER303 unique on compound_id/kind/fold":
        duplicate_tables["ser303"].empty,

    "Multi-pose unique on compound_id/kind/fold":
        duplicate_tables["multipose"].empty,

    "Baseline and docking matched completely":
        len(baseline_only) == 0 and len(docking_only) == 0,

    "All benchmark records have SER303 feature":
        len(ser303_joined) == len(matched)
        and ser303_joined["_merge"].eq("both").all()
        and ser303_joined["ser303_feature"].notna().all(),

    "All benchmark records have multi-pose feature":
        len(multipose_joined) == len(matched)
        and multipose_joined["_merge"].eq("both").all()
        and multipose_joined["multipose_feature"].notna().all(),

    "All features complete on same benchmark":
        len(complete) == len(matched),
}

for name, passed in checks.items():
    print(f"[{'PASS' if passed else 'FAIL'}] {name}")

all_passed = all(checks.values())

print("\n" + "-" * 65)
if all_passed:
    print("AUDIT PASSED: all checked joins are consistent.")
else:
    print("AUDIT FAILED: inspect the saved CSV reports before proceeding.")

print(f"\nAudit reports saved in: {OUTPUT_DIR.resolve()}")

if not all_passed:
    sys.exit(1)
