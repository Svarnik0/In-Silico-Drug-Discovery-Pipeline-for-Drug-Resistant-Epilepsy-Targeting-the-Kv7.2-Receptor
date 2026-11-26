
from pathlib import Path
import pandas as pd
import ast
import json

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"

pose_file = REPORTS / "structural_interaction_fingerprints_pose_level.csv"
feature_file = REPORTS / "structural_feature_exploration_pose_features.csv"
compound_file = REPORTS / "structural_feature_exploration_compound_features.csv"
metrics_file = REPORTS / "structural_feature_exploration_metrics.csv"

def parse(value):
    if pd.isna(value):
        return None
    for parser in (json.loads, ast.literal_eval):
        try:
            return parser(str(value))
        except Exception:
            pass
    return value

pose = pd.read_csv(pose_file, low_memory=False)
features = pd.read_csv(feature_file)
compounds = pd.read_csv(compound_file)
metrics = pd.read_csv(metrics_file)

print("\n1. RAW HYDROPHOBIC RECORD EXAMPLES")
for value in pose["hydrophobic_interactions"].head(8):
    print("\n", repr(parse(value))[:2500])

print("\n2. HYDROPHOBIC COUNT DISTRIBUTION")
print(features["hydrophobic_count"].describe())
print("\nUnique values:")
print(features["hydrophobic_count"].value_counts().head(25))

print("\n3. COMPOUND-LEVEL HYDROPHOBIC FEATURES")
for col in [
    "hydrophobic_count_mean",
    "hydrophobic_count_max",
    "hydrophobic_count_std",
    "hydrophobic_pose_fraction",
]:
    if col in compounds:
        print("\n", col)
        print(compounds[col].describe())
        print("Unique values:", compounds[col].nunique(dropna=True))

print("\n4. FOLD-SPECIFIC MODEL METRICS")
selected = metrics[
    metrics["model"].isin([
        "G_baseline",
        "G_HYD1_mean_count",
        "G_HYD3_count_and_variability",
        "G_AROMATIC",
    ])
]
print(selected.to_string(index=False))

print("\n5. ACTIVE/DECOY FEATURE DISTRIBUTIONS")
pred = pd.read_csv(
    REPORTS / "structural_feature_exploration_predictions.csv"
)
pred = pred[pred["model"] == "G_baseline"][
    ["compound_id", "label", "fold"]
]
merged = pred.merge(compounds, on="compound_id", validate="one_to_one")

for col in [
    "hydrophobic_count_mean",
    "hydrophobic_count_std",
    "aromatic_count_mean",
    "aromatic_pose_fraction",
]:
    if col in merged:
        print("\n", col)
        print(
            merged.groupby("label")[col]
            .agg(["count", "mean", "std", "median", "min", "max"])
        )

print("\nDiagnostic complete. No source files modified.")
