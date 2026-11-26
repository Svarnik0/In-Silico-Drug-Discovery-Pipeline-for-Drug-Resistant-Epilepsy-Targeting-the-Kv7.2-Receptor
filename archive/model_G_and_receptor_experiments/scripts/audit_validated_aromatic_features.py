
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, spearmanr
from sklearn.metrics import roc_auc_score, average_precision_score


ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"

PRED_FILE = REPORTS / "model_G_class_weight_predictions.csv"
NEW_FILE = REPORTS / "aromatic_validated_compound_features.csv"
V4_FILE = REPORTS / "structural_feature_exploration_v4_compound_features.csv"

OUT_METRICS = REPORTS / "validated_aromatic_feature_audit.csv"
OUT_CORR = REPORTS / "validated_aromatic_feature_correlations.csv"
OUT_DATA = REPORTS / "validated_aromatic_matched_dataset.csv"
OUT_SUMMARY = REPORTS / "validated_aromatic_feature_audit.txt"

CANDIDATES = [
    "pose_fraction_parallel_displaced",
    "pose_fraction_edge_to_face",
    "pose_fraction_geometrically_plausible",
    "pose_fraction_with_valid_cycle",
    "n_groups_parallel_displaced_mean",
    "n_groups_edge_to_face_mean",
    "n_groups_geometrically_plausible_mean",
    "mean_best_ring_normal_angle_deg_mean",
    "mean_best_parallel_lateral_offset_A_mean",
    "mean_best_parallel_plane_separation_A_mean",
    "mean_best_cycle_centroid_distance_A_mean",
    "fraction_groups_with_valid_cycle_mean",
]

EXISTING_V4 = [
    "aromatic_count_mean",
    "aromatic_pose_fraction",
    "aromatic_unique_residue_count_mean",
    "hydrophobic_unique_atom_residue_pairs_mean",
]


def main():
    for path in (PRED_FILE, NEW_FILE, V4_FILE):
        if not path.exists():
            raise FileNotFoundError(path)

    pred = pd.read_csv(PRED_FILE)
    new = pd.read_csv(NEW_FILE)
    v4 = pd.read_csv(V4_FILE)

    for df, name in ((pred, "predictions"), (new, "new features"), (v4, "v4 features")):
        if "compound_id" not in df.columns:
            raise ValueError(f"{name} lacks compound_id")
        if df["compound_id"].duplicated().any():
            raise ValueError(f"{name} has duplicate compound_id values")

    score_col = "G_unweighted"
    if score_col not in pred.columns:
        raise ValueError("G_unweighted score column not found")

    required = ["label", "fold", score_col]
    for col in required:
        if col not in pred.columns:
            raise ValueError(f"Prediction file lacks {col}")

    data = pred.merge(
        new,
        on="compound_id",
        how="left",
        validate="one_to_one",
        suffixes=("", "_new"),
    )

    v4_cols = ["compound_id"] + [
        c for c in EXISTING_V4 if c in v4.columns
    ]
    data = data.merge(
        v4[v4_cols],
        on="compound_id",
        how="left",
        validate="one_to_one",
        suffixes=("", "_v4"),
    )

    data["label"] = pd.to_numeric(data["label"], errors="raise").astype(int)
    data[score_col] = pd.to_numeric(data[score_col], errors="coerce")

    print("MATCHED DATASET")
    print("Model G compounds:", len(pred))
    print("Matched compounds:", len(data))
    print("Active:", int(data.label.sum()))
    print("Decoy:", int((data.label == 0).sum()))
    print("Folds:")
    print(data.fold.value_counts().sort_index().to_string())

    if len(data) != len(pred):
        raise RuntimeError("Some Model G compounds failed to match new features.")

    rows = []

    for feature in CANDIDATES:
        if feature not in data.columns:
            print("Skipping absent feature:", feature)
            continue

        x = pd.to_numeric(data[feature], errors="coerce")
        valid = x.notna() & data["label"].notna()

        subset = data.loc[valid]
        values = x.loc[valid]
        y = subset["label"].astype(int)

        if y.nunique() != 2 or values.nunique() < 2:
            auc = np.nan
            ap = np.nan
            pvalue = np.nan
        else:
            auc = roc_auc_score(y, values)
            ap = average_precision_score(y, values)
            pvalue = mannwhitneyu(
                values[y == 1],
                values[y == 0],
                alternative="two-sided",
            ).pvalue

        rho = spearmanr(
            values,
            subset[score_col],
            nan_policy="omit",
        ).statistic if len(values) > 2 else np.nan

        active = values[y.to_numpy() == 1]
        decoy = values[y.to_numpy() == 0]

        rows.append({
            "feature": feature,
            "n": len(values),
            "missing": int((~valid).sum()),
            "active_mean": active.mean() if len(active) else np.nan,
            "decoy_mean": decoy.mean() if len(decoy) else np.nan,
            "active_median": active.median() if len(active) else np.nan,
            "decoy_median": decoy.median() if len(decoy) else np.nan,
            "standalone_auc_raw_direction": auc,
            "standalone_average_precision": ap,
            "mann_whitney_p": pvalue,
            "spearman_with_G_score": rho,
        })

    metrics = pd.DataFrame(rows).sort_values(
        "standalone_auc_raw_direction",
        ascending=False,
        na_position="last",
    )
    metrics.to_csv(OUT_METRICS, index=False)

    # Correlations between new descriptors, existing v4 descriptors and G.
    correlation_columns = (
        [c for c in CANDIDATES if c in data.columns]
        + [c for c in EXISTING_V4 if c in data.columns]
        + [score_col]
    )
    correlation_data = data[correlation_columns].apply(
        pd.to_numeric, errors="coerce"
    )

    corr = correlation_data.corr(method="spearman")
    corr.to_csv(OUT_CORR)

    data.to_csv(OUT_DATA, index=False)

    lines = [
        "VALIDATED AROMATIC FEATURE AUDIT",
        "=" * 60,
        f"Matched compounds: {len(data)}",
        f"Actives: {int(data.label.sum())}",
        f"Decoys: {int((data.label == 0).sum())}",
        "",
        "FEATURE METRICS",
        metrics.to_string(index=False),
        "",
        "FEATURE CORRELATIONS",
        corr.to_string(),
        "",
        "Note: These are exploratory single-feature associations.",
        "They do not establish incremental model performance.",
        "Raw-direction AUC is reported without automatically reversing",
        "features where lower values may indicate stronger interactions.",
        "P-values are descriptive and are not adjusted for multiple tests.",
    ]

    OUT_SUMMARY.write_text("\n".join(lines), encoding="utf-8")

    print("\nFEATURE METRICS")
    print(metrics.to_string(index=False))

    print("\nWrote:")
    print(OUT_METRICS)
    print(OUT_CORR)
    print(OUT_DATA)
    print(OUT_SUMMARY)


if __name__ == "__main__":
    main()
