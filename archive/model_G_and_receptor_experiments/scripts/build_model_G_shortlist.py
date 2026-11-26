
from pathlib import Path
import math
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
DATA = ROOT / "data" / "processed"

pred = pd.read_csv(REPORTS / "model_G_class_weight_predictions.csv")
benchmark = pd.read_csv(DATA / "kv7_benchmark_compounds.csv")
decoys = pd.read_csv(DATA / "kv7_decoys.csv")

FEATURES = [
    "similarity",
    "pore_favorable",
    "ser303_feature",
    "multipose_fraction",
    "vsd_favorable",
]

required_pred = [
    "compound_id", "kind", "fold", "label",
    "scaffold_group", "G_unweighted",
] + FEATURES

missing = [c for c in required_pred if c not in pred.columns]
if missing:
    raise ValueError(f"Missing prediction columns: {missing}")

# Prepare benchmark metadata: active compound IDs are InChIKeys.
active_meta = benchmark.rename(
    columns={"inchikey": "compound_id", "fold": "metadata_fold"}
).copy()
active_meta["metadata_type"] = "benchmark"

# Prepare decoy metadata: decoy IDs are DECOYxxxxx.
decoy_meta = decoys.rename(
    columns={"decoy_id": "compound_id", "fold": "metadata_fold"}
).copy()
decoy_meta["metadata_type"] = "decoy"

metadata = pd.concat(
    [active_meta, decoy_meta],
    ignore_index=True,
    sort=False,
)

if metadata["compound_id"].duplicated().any():
    raise ValueError("Duplicate compound IDs found in metadata.")

# Join predictions to the correct source metadata.
ranked = pred.merge(
    metadata,
    on="compound_id",
    how="left",
    validate="one_to_one",
    suffixes=("", "_source"),
    indicator=True,
)

unmatched = ranked[ranked["_merge"] != "both"]
if len(unmatched):
    raise ValueError(
        f"{len(unmatched)} prediction rows did not match metadata. "
        f"Examples: {unmatched['compound_id'].head(10).tolist()}"
    )

ranked = ranked.drop(columns="_merge")

# Confirm active/decoy identifiers joined to the expected source.
bad_type = (
    ((ranked["kind"] == "active") & (ranked["metadata_type"] != "benchmark"))
    | ((ranked["kind"] == "decoy") & (ranked["metadata_type"] != "decoy"))
)
if bad_type.any():
    raise ValueError("Some active/decoy predictions joined to the wrong metadata.")

# Confirm fold assignments agree between predictions and source files.
fold_mismatch = ranked[
    ranked["fold"].astype(int) != ranked["metadata_fold"].astype(int)
]
if len(fold_mismatch):
    raise ValueError(
        f"{len(fold_mismatch)} fold mismatches between predictions and metadata."
    )

# Rank compounds within their held-out fold.
# Highest score gets percentile 1.0; lowest gets a value near zero.
ranked["fold_rank"] = (
    ranked.groupby("fold")["G_unweighted"]
    .rank(method="first", ascending=False)
)
ranked["fold_size"] = ranked.groupby("fold")["compound_id"].transform("size")
ranked["fold_percentile"] = (
    1 - (ranked["fold_rank"] - 1) / ranked["fold_size"]
)

# Also retain the pooled raw-score rank for comparison.
ranked["pooled_raw_score_rank"] = (
    ranked["G_unweighted"]
    .rank(method="first", ascending=False)
    .astype(int)
)

# Primary ranking: within-fold percentile, then raw score as tie-breaker.
ranked = ranked.sort_values(
    ["fold_percentile", "G_unweighted", "compound_id"],
    ascending=[False, False, True],
).reset_index(drop=True)

ranked["normalized_rank"] = range(1, len(ranked) + 1)

# Save the full ranked dataset.
ranked.to_csv(
    REPORTS / "model_G_full_ranked_metadata.csv",
    index=False,
)

# Exact pooled shortlist sizes.
n = len(ranked)
cutoffs = {
    "top1": max(1, math.ceil(0.01 * n)),
    "top5": max(1, math.ceil(0.05 * n)),
    "top10": max(1, math.ceil(0.10 * n)),
}

for name, count in cutoffs.items():
    ranked.head(count).to_csv(
        REPORTS / f"model_G_{name}_shortlist.csv",
        index=False,
    )

# Scaffold-family concentration in each shortlist.
scaffold_rows = []
for name, count in cutoffs.items():
    subset = ranked.head(count)
    grouped = (
        subset.groupby("scaffold_group", dropna=False)
        .agg(
            compounds=("compound_id", "size"),
            actives=("label", "sum"),
            mean_score=("G_unweighted", "mean"),
            max_score=("G_unweighted", "max"),
        )
        .reset_index()
        .sort_values(
            ["compounds", "mean_score"],
            ascending=[False, False],
        )
    )
    grouped.insert(0, "shortlist", name)
    grouped.insert(1, "shortlist_size", count)
    scaffold_rows.append(grouped)

scaffold_summary = pd.concat(scaffold_rows, ignore_index=True)
scaffold_summary.to_csv(
    REPORTS / "model_G_shortlist_scaffold_summary.csv",
    index=False,
)

# Separate fold-specific top 5% lists.
fold_top5 = []
for fold, group in ranked.groupby("fold"):
    count = max(1, math.ceil(0.05 * len(group)))
    selected = group.sort_values(
        ["fold_percentile", "G_unweighted"],
        ascending=False,
    ).head(count).copy()
    selected["fold_top5_size"] = count
    fold_top5.append(selected)

pd.concat(fold_top5, ignore_index=True).to_csv(
    REPORTS / "model_G_fold_specific_top5.csv",
    index=False,
)

# Print a concise audit and shortlist summary.
print("\nJOIN AUDIT")
print("Prediction rows:", len(pred))
print("Matched rows:", len(ranked))
print("Active compounds:", int((ranked["kind"] == "active").sum()))
print("Decoys:", int((ranked["kind"] == "decoy").sum()))
print("Folds:", sorted(ranked["fold"].unique().tolist()))
print("Scaffold groups:", ranked["scaffold_group"].nunique())

print("\nSHORTLISTS")
for name, count in cutoffs.items():
    subset = ranked.head(count)
    print(
        f"{name}: n={count}, "
        f"actives={int(subset['label'].sum())}, "
        f"decoys={int((subset['label'] == 0).sum())}, "
        f"scaffolds={subset['scaffold_group'].nunique()}"
    )

print("\nTOP 20 COMPOUNDS")
display_cols = [
    "normalized_rank", "compound_id", "kind", "fold",
    "label", "class", "G_unweighted", "fold_percentile",
    "scaffold_group", "smiles",
]
display_cols = [c for c in display_cols if c in ranked.columns]
print(ranked[display_cols].head(20).to_string(index=False))

print("\nMOST REPRESENTED SCAFFOLDS IN TOP 5%")
top5_scaffolds = scaffold_summary[
    scaffold_summary["shortlist"] == "top5"
]
print(top5_scaffolds.head(15).to_string(index=False))

print("\nFiles written to:", REPORTS)
