
from pathlib import Path
import warnings

import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score

warnings.filterwarnings("ignore", category=RuntimeWarning)

# ------------------------------------------------------------
# Paths and fixed validation design
# ------------------------------------------------------------

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "scripts" / "common.py").exists())
REPORTS = ROOT / "reports"

PREDICTIONS_FILE = REPORTS / "model_G_class_weight_predictions.csv"
FEATURES_FILE = REPORTS / "structural_feature_exploration_v4_compound_features.csv"
METADATA_FILE = REPORTS / "model_G_full_ranked_metadata.csv"

OUT_METRICS = REPORTS / "structural_feature_ablation_v4_metrics.csv"
OUT_BOOTSTRAP = REPORTS / "structural_feature_ablation_v4_scaffold_bootstrap.csv"
OUT_PREDICTIONS = REPORTS / "structural_feature_ablation_v4_predictions.csv"
OUT_SUMMARY = REPORTS / "structural_feature_ablation_v4_summary.txt"

FOLDS = [3, 4]
N_BOOTSTRAP = 2000
RANDOM_SEED = 20261113

BASE_FEATURES = [
    "similarity",
    "pore_favorable",
    "ser303_feature",
    "multipose_fraction",
    "vsd_favorable",
]

HYD = "hydrophobic_unique_atom_residue_pairs_mean"
AROM_COUNT = "aromatic_count_mean"
AROM_FRACTION = "aromatic_pose_fraction"
HBOND = "hbond_count_mean"

# Every candidate retains all five original Model G features.
CANDIDATES = {
    "G_COMPACT_all_four": [
        HYD, AROM_COUNT, AROM_FRACTION, HBOND
    ],
    "G_COMPACT_minus_hydrophobic": [
        AROM_COUNT, AROM_FRACTION, HBOND
    ],
    "G_COMPACT_minus_aromatic_count": [
        HYD, AROM_FRACTION, HBOND
    ],
    "G_COMPACT_minus_aromatic_fraction": [
        HYD, AROM_COUNT, HBOND
    ],
    "G_COMPACT_minus_hbond": [
        HYD, AROM_COUNT, AROM_FRACTION
    ],
    "G_HYD_plus_aromatic_count": [
        HYD, AROM_COUNT
    ],
    "G_HYD_plus_aromatic_fraction": [
        HYD, AROM_FRACTION
    ],
    "G_HYD_only": [
        HYD
    ],
    "G_AROMATIC_only": [
        AROM_COUNT, AROM_FRACTION
    ],
    "G_HB_only": [
        HBOND
    ],
}


# ------------------------------------------------------------
# Helpers
# ------------------------------------------------------------

def find_column(df, choices):
    for name in choices:
        if name in df.columns:
            return name
    return None


def make_model(feature_names):
    return (
        StandardScaler(),
        LogisticRegression(
            solver="liblinear",
            max_iter=5000,
            random_state=2026,
        ),
    )


def fit_predict(train_df, test_df, feature_names):
    scaler, model = make_model(feature_names)

    x_train = train_df[feature_names].astype(float)
    x_test = test_df[feature_names].astype(float)

    scaler.fit(x_train)
    model.fit(
        scaler.transform(x_train),
        train_df["label"].astype(int),
    )

    return model.predict_proba(scaler.transform(x_test))[:, 1]


def enrichment_factor(y, scores, fraction):
    y = np.asarray(y, dtype=int)
    scores = np.asarray(scores, dtype=float)

    n_top = max(1, int(np.ceil(len(y) * fraction)))
    order = np.argsort(-scores, kind="mergesort")
    top_labels = y[order[:n_top]]

    prevalence = y.mean()
    if prevalence <= 0:
        return np.nan

    return float(top_labels.mean() / prevalence)


def calculate_metrics(y, scores):
    y = np.asarray(y, dtype=int)
    scores = np.asarray(scores, dtype=float)

    if len(np.unique(y)) != 2:
        return {
            "roc_auc": np.nan,
            "average_precision": np.nan,
            "ef1_percent": np.nan,
            "ef5_percent": np.nan,
        }

    return {
        "roc_auc": roc_auc_score(y, scores),
        "average_precision": average_precision_score(y, scores),
        "ef1_percent": enrichment_factor(y, scores, 0.01),
        "ef5_percent": enrichment_factor(y, scores, 0.05),
    }


def resolve_scaffold_groups(pred):
    """Use existing scaffold metadata; do not invent scaffold groups."""

    candidates = [
        "scaffold_group",
        "murcko_scaffold",
        "scaffold",
        "scaffold_id",
    ]

    col = find_column(pred, candidates)
    if col is not None:
        values = pred[col].astype("string")
        if values.notna().all() and (values.str.len() > 0).all():
            return values.astype(str), col

    if METADATA_FILE.exists():
        meta = pd.read_csv(METADATA_FILE)

        id_col = find_column(meta, ["compound_id", "inchikey", "decoy_id"])
        scaffold_col = find_column(
            meta,
            ["scaffold_group", "murcko_scaffold", "scaffold", "scaffold_id"],
        )

        if id_col and scaffold_col:
            lookup = meta[[id_col, scaffold_col]].copy()
            lookup = lookup.rename(
                columns={id_col: "compound_id", scaffold_col: "_scaffold_meta"}
            )
            lookup["compound_id"] = lookup["compound_id"].astype(str)

            merged = pred[["compound_id"]].merge(
                lookup,
                on="compound_id",
                how="left",
            )
            values = merged["_scaffold_meta"].astype("string")

            if values.notna().all() and (values.str.len() > 0).all():
                return values.astype(str), f"{METADATA_FILE.name}:{scaffold_col}"

    raise ValueError(
        "Could not find a complete scaffold-group column. "
        "The paired scaffold bootstrap cannot be run safely. "
        "Check the scaffold columns in the prediction and metadata CSV files."
    )


def scaffold_bootstrap(y, baseline_scores, candidate_scores, groups):
    rng = np.random.default_rng(RANDOM_SEED)

    y = np.asarray(y, dtype=int)
    baseline_scores = np.asarray(baseline_scores, dtype=float)
    candidate_scores = np.asarray(candidate_scores, dtype=float)
    groups = np.asarray(groups, dtype=str)

    unique_groups = np.unique(groups)
    group_indices = {
        group: np.where(groups == group)[0]
        for group in unique_groups
    }

    auc_deltas = []
    ap_deltas = []

    for _ in range(N_BOOTSTRAP):
        sampled_groups = rng.choice(
            unique_groups,
            size=len(unique_groups),
            replace=True,
        )

        indices = np.concatenate(
            [group_indices[group] for group in sampled_groups]
        )

        y_b = y[indices]
        if len(np.unique(y_b)) != 2:
            continue

        base = calculate_metrics(y_b, baseline_scores[indices])
        cand = calculate_metrics(y_b, candidate_scores[indices])

        auc_deltas.append(cand["roc_auc"] - base["roc_auc"])
        ap_deltas.append(
            cand["average_precision"] - base["average_precision"]
        )

    if not auc_deltas:
        raise RuntimeError("No valid scaffold bootstrap replicates.")

    return {
        "delta_auc": float(np.mean(auc_deltas)),
        "delta_auc_ci95_low": float(np.percentile(auc_deltas, 2.5)),
        "delta_auc_ci95_high": float(np.percentile(auc_deltas, 97.5)),
        "delta_ap": float(np.mean(ap_deltas)),
        "delta_ap_ci95_low": float(np.percentile(ap_deltas, 2.5)),
        "delta_ap_ci95_high": float(np.percentile(ap_deltas, 97.5)),
        "valid_replicates": len(auc_deltas),
    }


# ------------------------------------------------------------
# Load and merge data
# ------------------------------------------------------------

def main():
    print("Loading Model G predictions...")
    pred = pd.read_csv(PREDICTIONS_FILE)
    features = pd.read_csv(FEATURES_FILE)

    if "compound_id" not in pred.columns:
        raise ValueError("Model G predictions lack compound_id.")

    if "compound_id" not in features.columns:
        raise ValueError("Structural feature file lacks compound_id.")

    pred["compound_id"] = pred["compound_id"].astype(str)
    features["compound_id"] = features["compound_id"].astype(str)

    required_pred = [
        "compound_id", "fold", "label", *BASE_FEATURES
    ]
    missing = [c for c in required_pred if c not in pred.columns]
    if missing:
        raise ValueError(f"Missing required prediction columns: {missing}")

    saved_score_col = find_column(
        pred,
        ["G_unweighted", "model_G_score", "score"],
    )
    if saved_score_col is None:
        raise ValueError(
            "Could not identify the saved Model G score column. "
            "Expected G_unweighted."
        )

    feature_cols = sorted(
        set(col for cols in CANDIDATES.values() for col in cols)
    )
    missing_features = [c for c in feature_cols if c not in features.columns]
    if missing_features:
        raise ValueError(
            f"Missing structural feature columns: {missing_features}"
        )

    # Keep only the reciprocal held-out folds.
    pred = pred[pred["fold"].isin(FOLDS)].copy()
    pred["label"] = pred["label"].astype(int)
    pred["fold"] = pred["fold"].astype(int)

    if pred["compound_id"].duplicated().any():
        raise ValueError("Duplicate compound_id values in Model G predictions.")

    # Merge the structural features.
    feature_subset = features[["compound_id", *feature_cols]].copy()
    if feature_subset["compound_id"].duplicated().any():
        raise ValueError("Duplicate compound_id values in structural features.")

    data = pred.merge(
        feature_subset,
        on="compound_id",
        how="left",
        validate="one_to_one",
    )

    print(f"Matched compounds: {len(data)}")
    print(f"Actives: {int(data['label'].sum())}")
    print(f"Decoys: {int((data['label'] == 0).sum())}")
    print("Fold counts:")
    print(data["fold"].value_counts().sort_index().to_string())

    if len(data) != 1059 or int(data["label"].sum()) != 97:
        raise ValueError(
            "Unexpected cohort size or active count. "
            "Expected 1059 compounds and 97 actives."
        )

    groups, scaffold_source = resolve_scaffold_groups(data)
    data["scaffold_group_for_bootstrap"] = groups

    print(f"Scaffold groups: {data['scaffold_group_for_bootstrap'].nunique()}")
    print(f"Scaffold source: {scaffold_source}")

    if data["scaffold_group_for_bootstrap"].nunique() != 43:
        raise ValueError(
            "Expected 43 scaffold groups, matching the previous v3 analysis. "
            "Check the scaffold grouping source before continuing."
        )

    # Verify that all candidate features are present and numeric.
    for col in feature_cols:
        data[col] = pd.to_numeric(data[col], errors="coerce")

    missing_counts = data[feature_cols].isna().sum()
    if missing_counts.any():
        print("\nMissing structural feature values:")
        print(missing_counts[missing_counts > 0].to_string())
        raise ValueError(
            "Missing values found in structural features. "
            "Do not silently impute them; investigate before ablation."
        )

    # --------------------------------------------------------
    # Reconstruct baseline Model G using reciprocal folds.
    # --------------------------------------------------------

    print("\nReconstructing Model G baseline...")
    baseline_scores = np.full(len(data), np.nan)

    for fold in FOLDS:
        train_idx = data["fold"].to_numpy() != fold
        test_idx = data["fold"].to_numpy() == fold

        baseline_scores[test_idx] = fit_predict(
            data.loc[train_idx],
            data.loc[test_idx],
            BASE_FEATURES,
        )

    saved_scores = pd.to_numeric(
        data[saved_score_col], errors="coerce"
    ).to_numpy()

    if not np.isfinite(baseline_scores).all():
        raise ValueError("Reconstructed baseline contains non-finite scores.")

    max_diff = float(np.max(np.abs(baseline_scores - saved_scores)))
    rank_corr = pd.Series(baseline_scores).corr(
        pd.Series(saved_scores), method="spearman"
    )

    print(f"Saved score column: {saved_score_col}")
    print(f"Baseline Spearman correlation: {rank_corr:.12f}")
    print(f"Maximum absolute score difference: {max_diff:.12g}")

    if not np.isclose(rank_corr, 1.0, atol=1e-10):
        raise ValueError("Model G baseline rank reproduction failed.")

    if max_diff > 1e-8:
        raise ValueError(
            "Model G baseline scores do not reproduce the saved scores. "
            "Stopping before candidate comparisons."
        )

    # --------------------------------------------------------
    # Evaluate candidates using reciprocal folds.
    # --------------------------------------------------------

    print("\nEvaluating structural feature ablations...")
    all_predictions = data[
        [
            "compound_id",
            "fold",
            "label",
            "scaffold_group_for_bootstrap",
        ]
    ].copy()

    all_predictions["Model_G_baseline"] = baseline_scores

    metric_rows = []
    candidate_score_vectors = {}

    y_all = data["label"].to_numpy(dtype=int)

    # Baseline metrics.
    for fold_name in ["pooled", 3, 4]:
        mask = (
            np.ones(len(data), dtype=bool)
            if fold_name == "pooled"
            else data["fold"].to_numpy() == fold_name
        )
        metrics = calculate_metrics(y_all[mask], baseline_scores[mask])
        metric_rows.append({
            "candidate": "Model_G_baseline",
            "fold": fold_name,
            "features": ";".join(BASE_FEATURES),
            "n": int(mask.sum()),
            "actives": int(y_all[mask].sum()),
            "prevalence": float(y_all[mask].mean()),
            **metrics,
        })

    for candidate_name, added_features in CANDIDATES.items():
        model_features = BASE_FEATURES + added_features
        scores = np.full(len(data), np.nan)

        for fold in FOLDS:
            train_idx = data["fold"].to_numpy() != fold
            test_idx = data["fold"].to_numpy() == fold

            scores[test_idx] = fit_predict(
                data.loc[train_idx],
                data.loc[test_idx],
                model_features,
            )

        if not np.isfinite(scores).all():
            raise ValueError(
                f"{candidate_name} produced missing or non-finite scores."
            )

        candidate_score_vectors[candidate_name] = scores
        all_predictions[candidate_name] = scores

        for fold_name in ["pooled", 3, 4]:
            mask = (
                np.ones(len(data), dtype=bool)
                if fold_name == "pooled"
                else data["fold"].to_numpy() == fold_name
            )

            metrics = calculate_metrics(y_all[mask], scores[mask])
            metric_rows.append({
                "candidate": candidate_name,
                "fold": fold_name,
                "features": ";".join(model_features),
                "n": int(mask.sum()),
                "actives": int(y_all[mask].sum()),
                "prevalence": float(y_all[mask].mean()),
                **metrics,
            })

    metrics_df = pd.DataFrame(metric_rows)
    metrics_df.to_csv(OUT_METRICS, index=False)
    all_predictions.to_csv(OUT_PREDICTIONS, index=False)

    print(f"Saved: {OUT_METRICS}")
    print(f"Saved: {OUT_PREDICTIONS}")

    # --------------------------------------------------------
    # Paired scaffold bootstrap against Model G.
    # --------------------------------------------------------

    print(f"\nRunning {N_BOOTSTRAP} paired scaffold bootstrap replicates...")
    bootstrap_rows = []

    for candidate_name, scores in candidate_score_vectors.items():
        result = scaffold_bootstrap(
            y_all,
            baseline_scores,
            scores,
            data["scaffold_group_for_bootstrap"].to_numpy(),
        )
        bootstrap_rows.append({
            "candidate": candidate_name,
            **result,
        })
        print(
            f"{candidate_name}: "
            f"delta AUC={result['delta_auc']:+.4f}, "
            f"CI [{result['delta_auc_ci95_low']:+.4f}, "
            f"{result['delta_auc_ci95_high']:+.4f}], "
            f"delta AP={result['delta_ap']:+.4f}, "
            f"CI [{result['delta_ap_ci95_low']:+.4f}, "
            f"{result['delta_ap_ci95_high']:+.4f}]"
        )

    bootstrap_df = pd.DataFrame(bootstrap_rows)
    bootstrap_df.to_csv(OUT_BOOTSTRAP, index=False)

    print(f"\nSaved: {OUT_BOOTSTRAP}")

    # --------------------------------------------------------
    # Write a compact human-readable summary.
    # --------------------------------------------------------

    pooled = metrics_df[metrics_df["fold"] == "pooled"].copy()
    pooled = pooled.sort_values("average_precision", ascending=False)

    summary_lines = [
        "STRUCTURAL FEATURE ABLATION",
        "===========================",
        f"Compounds: {len(data)}",
        f"Actives: {int(y_all.sum())}",
        f"Decoys: {int((y_all == 0).sum())}",
        f"Scaffold groups: {data['scaffold_group_for_bootstrap'].nunique()}",
        f"Scaffold source: {scaffold_source}",
        f"Bootstrap replicates requested: {N_BOOTSTRAP}",
        "",
        "POOLED METRICS (sorted by average precision)",
        "---------------------------------------------",
        pooled[
            [
                "candidate",
                "roc_auc",
                "average_precision",
                "ef1_percent",
                "ef5_percent",
            ]
        ].to_string(index=False),
        "",
        "PAIRED SCAFFOLD BOOTSTRAP VS MODEL G",
        "------------------------------------",
        bootstrap_df.sort_values(
            "delta_ap", ascending=False
        ).to_string(index=False),
        "",
        "Model G source files were not modified.",
        "Only folds 3 and 4 were used.",
        "Folds 0, 1 and 2 were not used for fitting.",
    ]

    OUT_SUMMARY.write_text(
        "\n".join(summary_lines),
        encoding="utf-8",
    )

    print(f"\nSaved: {OUT_SUMMARY}")
    print("\nPOOLED METRICS:")
    print(
        pooled[
            [
                "candidate",
                "roc_auc",
                "average_precision",
                "ef1_percent",
                "ef5_percent",
            ]
        ].to_string(index=False)
    )

    print("\nCompleted successfully.")
    print("Original Model G files were not modified.")


if __name__ == "__main__":
    main()
