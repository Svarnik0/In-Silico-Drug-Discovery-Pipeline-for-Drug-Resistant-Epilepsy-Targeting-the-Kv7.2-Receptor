
import json
import numpy as np
import pandas as pd

from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import roc_auc_score, average_precision_score


POSE_FILE = "reports/structural_interaction_fingerprints_pose_level.csv"
PRED_FILE = "reports/model_G_class_weight_predictions.csv"

MATCHED_OUT = "reports/hbond_residue_persistence_matched.csv"
METRICS_OUT = "reports/hbond_residue_discrimination_metrics.csv"
CORRELATIONS_OUT = "reports/hbond_residue_feature_correlations.csv"

MODEL_G_FEATURES = [
    "similarity",
    "pore_favorable",
    "ser303_feature",
    "multipose_fraction",
    "vsd_favorable",
]

RESIDUE_FEATURES = [
    "W236_frequency",
    "S303_frequency",
]


def has_residue_hbond(value, target):
    """Return 1 if any extracted H-bond involves the target residue."""
    try:
        bonds = json.loads(value) if isinstance(value, str) else []
    except (ValueError, TypeError):
        bonds = []

    if not isinstance(bonds, list):
        return 0

    return int(any(
        isinstance(b, dict) and b.get("protein_residue") == target
        for b in bonds
    ))


def find_prediction_score(columns):
    """
    Identify the existing Model G prediction score.
    Prefer known exact names; otherwise use unambiguous score/probability
    column names. Never silently choose vina_score or a model input.
    """
    exact_candidates = [
        "G_unweighted",
        "G_balanced",
        "model_G_score",
        "model_g_score",
        "model_G_probability",
        "model_g_probability",
        "predicted_probability",
        "prediction_probability",
        "prediction_score",
        "oof_probability",
        "oof_score",
        "probability",
        "score",
        "y_score",
        "prediction",
    ]

    for candidate in exact_candidates:
        if candidate in columns:
            return candidate

    excluded = {
        "label", "fold", "vina_score",
        *MODEL_G_FEATURES,
    }

    possible = [
        col for col in columns
        if col not in excluded
        and any(term in col.lower() for term in ["score", "probability"])
    ]

    if len(possible) == 1:
        return possible[0]

    print("\nCould not identify one unambiguous Model G prediction-score column.")
    print("Prediction file columns:")
    print(list(columns))
    print("Possible score columns:", possible)
    return None


def calculate_metrics(frame, residue, subset_name):
    """Calculate ROC-AUC and average precision for one dataset subset."""
    y = frame["label"].astype(int)
    scores = pd.to_numeric(frame[residue], errors="coerce")

    valid = y.notna() & scores.notna()
    y = y[valid]
    scores = scores[valid]

    n = len(y)
    positives = int((y == 1).sum())
    negatives = int((y == 0).sum())
    prevalence = float(y.mean()) if n else np.nan

    if positives == 0 or negatives == 0:
        auc = np.nan
        ap = np.nan
    else:
        auc = roc_auc_score(y, scores)
        ap = average_precision_score(y, scores)

    return {
        "dataset": subset_name,
        "feature": residue,
        "n": n,
        "actives": positives,
        "decoys": negatives,
        "active_prevalence": prevalence,
        "roc_auc": auc,
        "average_precision_pr_auc": ap,
    }


def safe_correlation(x, y, method):
    """Calculate a correlation safely, including constant-column cases."""
    pair = pd.DataFrame({
        "x": pd.to_numeric(x, errors="coerce"),
        "y": pd.to_numeric(y, errors="coerce"),
    }).replace([np.inf, -np.inf], np.nan).dropna()

    n = len(pair)

    if n < 3:
        return n, np.nan, np.nan

    if pair["x"].nunique() < 2 or pair["y"].nunique() < 2:
        return n, np.nan, np.nan

    if method == "pearson":
        result = pearsonr(pair["x"], pair["y"])
    else:
        result = spearmanr(pair["x"], pair["y"])

    return n, float(result.statistic), float(result.pvalue)


# ------------------------------------------------------------
# 1. Load and extract pose-level residue hydrogen bonds
# ------------------------------------------------------------

poses = pd.read_csv(POSE_FILE)
pred = pd.read_csv(PRED_FILE)

required_pose_columns = {
    "compound_id", "pose_index", "hydrogen_bonds"
}
required_prediction_columns = {
    "compound_id", "label", "fold"
}

missing_pose = required_pose_columns - set(poses.columns)
missing_pred = required_prediction_columns - set(pred.columns)

if missing_pose:
    raise ValueError(f"Missing pose-file columns: {sorted(missing_pose)}")

if missing_pred:
    raise ValueError(f"Missing prediction-file columns: {sorted(missing_pred)}")

if pred["compound_id"].duplicated().any():
    raise ValueError("Prediction file has duplicate compound_id values.")

poses["hb_W236"] = poses["hydrogen_bonds"].apply(
    lambda x: has_residue_hbond(x, ["A", "TRP", 236])
)

poses["hb_S303"] = poses["hydrogen_bonds"].apply(
    lambda x: has_residue_hbond(x, ["B", "SER", 303])
)


# ------------------------------------------------------------
# 2. Aggregate poses to compound-level frequencies
# ------------------------------------------------------------

aggregated = poses.groupby("compound_id").agg(
    n_poses=("pose_index", "count"),
    W236_positive_poses=("hb_W236", "sum"),
    S303_positive_poses=("hb_S303", "sum"),
).reset_index()

aggregated["W236_frequency"] = (
    aggregated["W236_positive_poses"] / aggregated["n_poses"]
)

aggregated["S303_frequency"] = (
    aggregated["S303_positive_poses"] / aggregated["n_poses"]
)


# ------------------------------------------------------------
# 3. Match to authoritative Model G labels and folds
# ------------------------------------------------------------

score_column = find_prediction_score(pred.columns)

join_columns = [
    "compound_id", "label", "fold"
] + [
    col for col in MODEL_G_FEATURES if col in pred.columns
]

if score_column is not None and score_column not in join_columns:
    join_columns.append(score_column)

matched = pred[join_columns].merge(
    aggregated,
    on="compound_id",
    how="inner",
    validate="one_to_one"
)

matched["label"] = pd.to_numeric(matched["label"], errors="raise").astype(int)
matched["fold"] = pd.to_numeric(matched["fold"], errors="raise").astype(int)

print("\n" + "=" * 70)
print("MATCHING AND DATASET CHECK")
print("=" * 70)

print("Prediction compounds:", len(pred))
print("Pose compounds:", len(aggregated))
print("Matched compounds:", len(matched))
print("Unmatched prediction compounds:", len(pred) - len(matched))

print("\nLabels:")
print(matched["label"].value_counts().sort_index().to_string())

print("\nFolds:")
print(matched.groupby(["fold", "label"]).size().to_string())

if len(matched) != len(pred):
    print("\nWARNING: Not all prediction compounds have pose records.")

if matched["label"].nunique() != 2:
    raise ValueError("Matched dataset must contain both active and decoy labels.")


# ------------------------------------------------------------
# 4. Retain original persistence summaries
# ------------------------------------------------------------

for residue in ["W236", "S303"]:
    freq = residue + "_frequency"
    positive = residue + "_positive_poses"

    matched[residue + "_persistent_5"] = (
        matched[positive] >= 5
    ).astype(int)

    matched[residue + "_persistent_half"] = (
        matched[positive] >= np.ceil(matched["n_poses"] / 2)
    ).astype(int)

    print("\n" + "=" * 70)
    print(residue, "MATCHED ACTIVE/DECOY PERSISTENCE")
    print("=" * 70)

    summary = matched.groupby("label").agg(
        compounds=("compound_id", "count"),
        mean_pose_frequency=(freq, "mean"),
        median_pose_frequency=(freq, "median"),
        compounds_with_any=(positive, lambda x: int((x > 0).sum())),
        persistent_5_poses=(residue + "_persistent_5", "sum"),
        persistent_half_poses=(residue + "_persistent_half", "sum"),
    )

    print(summary.round(4).to_string())

    active_mean = matched.loc[matched.label == 1, freq].mean()
    decoy_mean = matched.loc[matched.label == 0, freq].mean()

    print("\nActive minus decoy mean frequency:",
          round(active_mean - decoy_mean, 5))

    print("\nBy fold:")
    print(
        matched.groupby(["fold", "label"])[freq]
        .agg(["count", "mean", "median"])
        .round(4)
        .to_string()
    )


# ------------------------------------------------------------
# 5. Standalone discrimination: pooled and fold-specific
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("STANDALONE RESIDUE-FREQUENCY DISCRIMINATION")
print("=" * 70)

metric_rows = []

for residue in RESIDUE_FEATURES:
    metric_rows.append(
        calculate_metrics(matched, residue, "pooled")
    )

    for fold in sorted(matched["fold"].unique()):
        fold_data = matched[matched["fold"] == fold]

        metric_rows.append(
            calculate_metrics(
                fold_data,
                residue,
                f"fold_{fold}"
            )
        )

metrics = pd.DataFrame(metric_rows)

print(
    metrics.round(4).to_string(index=False)
)

print(
    "\nNote: average_precision_pr_auc is average precision, "
    "the non-interpolated PR summary. Its baseline is the active "
    "prevalence in the corresponding subset."
)


# ------------------------------------------------------------
# 6. Correlations with Model G's five features and prediction score
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("CORRELATIONS WITH MODEL G FEATURES AND PREDICTION SCORE")
print("=" * 70)

correlation_targets = [
    col for col in MODEL_G_FEATURES if col in matched.columns
]

if score_column is not None:
    correlation_targets.append(score_column)

missing_features = [
    col for col in MODEL_G_FEATURES if col not in matched.columns
]

if missing_features:
    print("WARNING: Missing Model G features:", missing_features)

if score_column is None:
    print("WARNING: Prediction-score correlations will be omitted.")

correlation_rows = []

for residue in RESIDUE_FEATURES:
    for target in correlation_targets:
        for method in ["pearson", "spearman"]:
            n, coefficient, pvalue = safe_correlation(
                matched[residue],
                matched[target],
                method
            )

            correlation_rows.append({
                "residue_frequency": residue,
                "model_G_variable": target,
                "method": method,
                "n": n,
                "correlation": coefficient,
                "p_value": pvalue,
            })

correlations = pd.DataFrame(correlation_rows)

if not correlations.empty:
    print(
        correlations.round(5).to_string(index=False)
    )


# ------------------------------------------------------------
# 7. Save all outputs
# ------------------------------------------------------------

matched.to_csv(MATCHED_OUT, index=False)
metrics.to_csv(METRICS_OUT, index=False)
correlations.to_csv(CORRELATIONS_OUT, index=False)

print("\n" + "=" * 70)
print("SAVED OUTPUTS")
print("=" * 70)
print(MATCHED_OUT)
print(METRICS_OUT)
print(CORRELATIONS_OUT)

if score_column is not None:
    print("\nPrediction-score column used:", score_column)
else:
    print(
        "\nPrediction-score column was not identified. "
        "The script still completed the other analyses."
    )

print("\nAudit complete.")
