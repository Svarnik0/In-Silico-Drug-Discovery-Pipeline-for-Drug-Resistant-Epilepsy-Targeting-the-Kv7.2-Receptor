
from pathlib import Path
import math

import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score


ROOT = next(p for p in Path(__file__).resolve().parents if (p / "scripts" / "common.py").exists())
REPORTS = ROOT / "reports"

PRED_FILE = REPORTS / "model_G_class_weight_predictions.csv"

# Prefer the feature file used in the successful ablation.
# Fall back to the older residue-aware feature file if needed.
FEATURE_FILE_CANDIDATES = [
    REPORTS / "structural_feature_exploration_v4_compound_features.csv",
    REPORTS / "residue_hydrophobic_aromatic_compound_features.csv",
]

META_FILE = REPORTS / "model_G_full_ranked_metadata.csv"
OFFSET_FILE = REPORTS / "aromatic_offset_alternative_compound_features.csv"

OUT_METRICS = REPORTS / "G_structural_model_comparison_v4_metrics.csv"
OUT_BOOT = REPORTS / "G_structural_model_comparison_v4_bootstrap.csv"
OUT_PRED = REPORTS / "G_structural_model_comparison_v4_predictions.csv"
OUT_FEATURES = REPORTS / "G_structural_model_comparison_v4_dataset.csv"

BASE_FEATURES = [
    "similarity",
    "pore_favorable",
    "ser303_feature",
    "multipose_fraction",
    "vsd_favorable",
]

N_BOOT = 2000
RANDOM_SEED = 20261114
FOLDS = (3, 4)


# ------------------------------------------------------------
# Feature column aliases
# ------------------------------------------------------------

FEATURE_ALIASES = {
    "PARALLEL_MEAN_OFFSET": [
        "parallel_mean_lateral_mean",
    ],
    "HYD": [
        "hydrophobic_unique_atom_residue_pairs_mean",
        "hydrophobic_unique_ligand_atom_residue_pairs_mean",
    ],
    "AROM_COUNT": [
        "aromatic_count_mean",
        "aromatic_unique_residue_count_mean",
    ],
    "AROM_FRACTION": [
        "aromatic_pose_fraction",
    ],
    "HBOND": [
        "hbond_count_mean",
    ],
}


def resolve_feature_column(df, feature_key):
    for column in FEATURE_ALIASES[feature_key]:
        if column in df.columns:
            return column

    raise ValueError(
        f"Could not find feature {feature_key}. "
        f"Accepted columns: {FEATURE_ALIASES[feature_key]}"
    )


# ------------------------------------------------------------
# Candidate model definitions
# Every model retains all five Model G features.
# ------------------------------------------------------------

def build_candidates(hyd, arom_count, arom_fraction, hbond, parallel_offset):
    return {
        "G_baseline": [],

        "G_plus_HYD": [
            hyd,
        ],

        "G_plus_AROM_count": [
            arom_count,
        ],

        "G_plus_AROM_fraction": [
            arom_fraction,
        ],

        "G_plus_HYD_AROM_count": [
            hyd, arom_count,
        ],

        "G_plus_HYD_AROM_fraction": [
            hyd, arom_fraction,
        ],

        "G_plus_HYD_AROM_fraction_plus_parallel_offset": [
            hyd, arom_fraction, parallel_offset,
        ],

        "G_AROMATIC_only": [
            arom_count, arom_fraction,
        ],

        "G_HYD_AROMATIC": [
            hyd, arom_count, arom_fraction,
        ],

        "G_COMPACT_all_four": [
            hyd, arom_count, arom_fraction, hbond,
        ],

        "G_COMPACT_minus_HYD": [
            arom_count, arom_fraction, hbond,
        ],

        "G_COMPACT_minus_AROM_count": [
            hyd, arom_fraction, hbond,
        ],

        "G_COMPACT_minus_AROM_fraction": [
            hyd, arom_count, hbond,
        ],

        "G_COMPACT_minus_HB": [
            hyd, arom_count, arom_fraction,
        ],

        "G_HB_only": [
            hbond,
        ],
    }


# ------------------------------------------------------------
# Model fitting and metrics
# ------------------------------------------------------------

def fit_oof(data, features, model_name):
    outputs = []

    for test_fold in FOLDS:
        train = data[data["fold"] != test_fold].copy()
        test = data[data["fold"] == test_fold].copy()

        scaler = StandardScaler()

        x_train = scaler.fit_transform(
            train[features].astype(float)
        )

        x_test = scaler.transform(
            test[features].astype(float)
        )

        model = LogisticRegression(
            solver="liblinear",
            max_iter=5000,
            random_state=2026,
        )

        model.fit(
            x_train,
            train["label"].astype(int),
        )

        scores = model.predict_proba(x_test)[:, 1]

        result = test[
            [
                "compound_id",
                "label",
                "fold",
                "murcko_scaffold",
                "scaffold_group",
            ]
        ].copy()

        result["model"] = model_name
        result["score"] = scores

        outputs.append(result)

    return pd.concat(outputs, ignore_index=True)


def enrichment_factor(y, scores, fraction):
    y = np.asarray(y, dtype=int)
    scores = np.asarray(scores, dtype=float)

    n_top = max(1, int(math.ceil(len(y) * fraction)))
    order = np.argsort(-scores, kind="mergesort")
    top = order[:n_top]

    prevalence = y.mean()

    if prevalence == 0:
        return np.nan

    return y[top].mean() / prevalence


def calculate_metrics(y, scores):
    y = np.asarray(y, dtype=int)
    scores = np.asarray(scores, dtype=float)

    if len(np.unique(y)) < 2:
        return {
            "n": len(y),
            "actives": int(y.sum()),
            "prevalence": float(y.mean()),
            "roc_auc": np.nan,
            "average_precision": np.nan,
            "ef1_percent": np.nan,
            "ef5_percent": np.nan,
        }

    return {
        "n": len(y),
        "actives": int(y.sum()),
        "prevalence": float(y.mean()),
        "roc_auc": roc_auc_score(y, scores),
        "average_precision": average_precision_score(y, scores),
        "ef1_percent": enrichment_factor(y, scores, 0.01),
        "ef5_percent": enrichment_factor(y, scores, 0.05),
    }


# ------------------------------------------------------------
# Paired scaffold bootstrap
# ------------------------------------------------------------

def paired_scaffold_bootstrap(
    reference,
    candidate,
    n_boot=N_BOOT,
):
    merged = reference[
        [
            "compound_id",
            "label",
            "scaffold_group",
            "score",
        ]
    ].merge(
        candidate[
            ["compound_id", "score"]
        ],
        on="compound_id",
        how="inner",
        suffixes=("_reference", "_candidate"),
        validate="one_to_one",
    )

    if len(merged) != len(reference):
        raise ValueError(
            "Bootstrap merge changed the evaluation cohort."
        )

    scaffolds = merged["scaffold_group"].astype(str)
    unique_scaffolds = scaffolds.unique()

    group_indices = {
        scaffold: np.flatnonzero(
            scaffolds.to_numpy() == scaffold
        )
        for scaffold in unique_scaffolds
    }

    rng = np.random.default_rng(RANDOM_SEED)

    delta_auc = []
    delta_ap = []

    y_all = merged["label"].to_numpy(dtype=int)
    ref_all = merged["score_reference"].to_numpy(dtype=float)
    cand_all = merged["score_candidate"].to_numpy(dtype=float)

    point_auc = (
        roc_auc_score(y_all, cand_all)
        - roc_auc_score(y_all, ref_all)
    )

    point_ap = (
        average_precision_score(y_all, cand_all)
        - average_precision_score(y_all, ref_all)
    )

    for _ in range(n_boot):
        sampled = rng.choice(
            unique_scaffolds,
            size=len(unique_scaffolds),
            replace=True,
        )

        indices = np.concatenate([
            group_indices[s] for s in sampled
        ])

        y = y_all[indices]

        if len(np.unique(y)) < 2:
            continue

        reference_scores = ref_all[indices]
        candidate_scores = cand_all[indices]

        delta_auc.append(
            roc_auc_score(y, candidate_scores)
            - roc_auc_score(y, reference_scores)
        )

        delta_ap.append(
            average_precision_score(y, candidate_scores)
            - average_precision_score(y, reference_scores)
        )

    if not delta_auc:
        raise ValueError("No valid bootstrap replicates.")

    return {
        "delta_auc_point": point_auc,
        "delta_ap_point": point_ap,
        "bootstrap_replicates": len(delta_auc),
        "delta_auc_ci_low": np.quantile(delta_auc, 0.025),
        "delta_auc_ci_high": np.quantile(delta_auc, 0.975),
        "delta_ap_ci_low": np.quantile(delta_ap, 0.025),
        "delta_ap_ci_high": np.quantile(delta_ap, 0.975),
    }


def compare_models(
    reference_name,
    reference,
    candidate_name,
    candidate,
):
    boot = paired_scaffold_bootstrap(
        reference,
        candidate,
    )

    return {
        "reference_model": reference_name,
        "candidate_model": candidate_name,
        **boot,
    }


# ------------------------------------------------------------
# Main
# ------------------------------------------------------------

def main():
    for file in (PRED_FILE, META_FILE):
        if not file.exists():
            raise FileNotFoundError(file)

    feature_file = next(
        (
            file for file in FEATURE_FILE_CANDIDATES
            if file.exists()
        ),
        None,
    )

    if feature_file is None:
        raise FileNotFoundError(
            "Neither structural feature file was found:\n"
            + "\n".join(str(p) for p in FEATURE_FILE_CANDIDATES)
        )

    print("Loading files...")
    print(f"Structural feature source: {feature_file.name}")

    predictions = pd.read_csv(PRED_FILE, low_memory=False)
    features = pd.read_csv(feature_file, low_memory=False)
    metadata = pd.read_csv(META_FILE, low_memory=False)
    offset_features = pd.read_csv(OFFSET_FILE, low_memory=False)

    required_predictions = {
        "compound_id",
        "label",
        "fold",
        "G_unweighted",
        *BASE_FEATURES,
    }

    missing = required_predictions - set(predictions.columns)

    if missing:
        raise ValueError(
            f"Missing prediction columns: {sorted(missing)}"
        )

    required_metadata = {
        "compound_id",
        "murcko_scaffold",
    }

    if not required_metadata.issubset(metadata.columns):
        raise ValueError(
            "Metadata lacks compound_id or murcko_scaffold."
        )

    if "compound_id" not in features.columns:
        raise ValueError("Structural features lack compound_id.")

    # Resolve the structural feature column names.
    hyd = resolve_feature_column(features, "HYD")
    arom_count = resolve_feature_column(features, "AROM_COUNT")
    arom_fraction = resolve_feature_column(features, "AROM_FRACTION")
    hbond = resolve_feature_column(features, "HBOND")
    parallel_offset = resolve_feature_column(
        offset_features, "PARALLEL_MEAN_OFFSET"
    )

    print("\nResolved structural features:")
    print(f"Hydrophobic: {hyd}")
    print(f"Aromatic count: {arom_count}")
    print(f"Aromatic pose fraction: {arom_fraction}")
    print(f"Hydrogen-bond count: {hbond}")

    candidates = build_candidates(
        hyd,
        arom_count,
        arom_fraction,
        hbond,
        parallel_offset,
    )

    predictions["compound_id"] = predictions["compound_id"].astype(str)
    features["compound_id"] = features["compound_id"].astype(str)
    metadata["compound_id"] = metadata["compound_id"].astype(str)
    offset_features["compound_id"] = offset_features["compound_id"].astype(str)

    predictions = predictions[
        predictions["fold"].isin(FOLDS)
    ].copy()

    predictions["label"] = predictions["label"].astype(int)
    predictions["fold"] = predictions["fold"].astype(int)

    if predictions["compound_id"].duplicated().any():
        raise ValueError("Duplicate prediction compound IDs.")

    feature_columns = list(dict.fromkeys([
        hyd, arom_count, arom_fraction, hbond
    ]))

    offset_small = offset_features[
        ["compound_id", parallel_offset]
    ].copy()

    if offset_small["compound_id"].duplicated().any():
        raise ValueError("Duplicate compound IDs in offset feature file.")

    feature_small = features[
        ["compound_id", *feature_columns]
    ].copy()

    if feature_small["compound_id"].duplicated().any():
        raise ValueError("Duplicate compound IDs in feature file.")


    # Preserve scaffold_group from Model G predictions.
    # Do not merge a second scaffold_group column from metadata.

    meta_small = metadata[
        ["compound_id", "murcko_scaffold"]
    ].copy()

    if meta_small["compound_id"].duplicated().any():
        raise ValueError("Duplicate compound IDs in metadata.")

    meta_small["murcko_scaffold"] = (
        meta_small["murcko_scaffold"]
        .replace("", np.nan)
    )

    print("\nJoining matched cohort...")

    data = predictions.merge(
        feature_small,
        on="compound_id",
        how="inner",
        validate="one_to_one",
    )

    data = data.merge(
        offset_small,
        on="compound_id",
        how="left",
        validate="one_to_one",
    )

    data = data.merge(
        meta_small,
        on="compound_id",
        how="left",
        validate="one_to_one",
    )

    if len(data) != len(predictions):
        raise ValueError(
            "Feature merge lost prediction compounds."
        )

    if "scaffold_group" not in data.columns:
        raise ValueError(
            "Prediction file does not contain scaffold_group."
        )

    if data["scaffold_group"].isna().any():
        raise ValueError(
            "Missing scaffold group assignments in predictions."
        )

    # Numeric conversion. Do not silently zero-fill missing values.
    for column in feature_columns + [parallel_offset]:
        data[column] = pd.to_numeric(
            data[column], errors="coerce"
        )

    data[feature_columns + [parallel_offset]] = (
        data[feature_columns + [parallel_offset]].replace(
            [np.inf, -np.inf], np.nan
        )
    )

    # Existing structural features must be complete across all 1,059 compounds.
    missing_counts = data[feature_columns].isna().sum()

    if missing_counts.any():
        print("\nMissing existing structural feature values:")
        print(missing_counts[missing_counts > 0].to_string())
        raise ValueError(
            "Missing existing structural feature values. "
            "Investigate before comparing models."
        )

    # Parallel offset is allowed to be missing.
    offset_missing = data[parallel_offset].isna().sum()

    print(
        f"\nCompounds without parallel offset: "
        f"{offset_missing}"
    )
    print(
        f"Compounds with parallel offset: "
        f"{len(data) - offset_missing}"
    )

    data.to_csv(OUT_FEATURES, index=False)

    print(f"\nMatched compounds: {len(data)}")
    print(f"Actives: {int(data['label'].sum())}")
    print(f"Decoys: {int((data['label'] == 0).sum())}")
    print(f"Scaffold groups: {data['scaffold_group'].nunique()}")
    print("Fold counts:")
    print(data["fold"].value_counts().sort_index().to_string())

    if len(data) != 1059 or int(data["label"].sum()) != 97:
        raise ValueError(
            "Unexpected cohort. Expected 1059 compounds and 97 actives."
        )

    if data["scaffold_group"].nunique() != 43:
        raise ValueError(
            "Expected 43 scaffold groups. Check scaffold assignments."
        )

    # --------------------------------------------------------
    # Rebuild and verify Model G.
    # --------------------------------------------------------

    print("\nRebuilding Model G and structural candidates...")

    results = {}

    OFFSET_MODEL = (
        "G_plus_HYD_AROM_fraction_plus_parallel_offset"
    )

    COMMON_BASELINE = (
        "G_plus_HYD_AROM_fraction_common_offset"
    )

    # Create the complete-case cohort for the offset experiment only.
    offset_data = (
        data.dropna(subset=[parallel_offset])
        .copy()
        .reset_index(drop=True)
    )

    print("\nPARALLEL OFFSET EVALUATION COHORT")
    print(f"Compounds: {len(offset_data)}")
    print(f"Actives: {int(offset_data['label'].sum())}")
    print(f"Decoys: {int((offset_data['label'] == 0).sum())}")
    print(
        f"Scaffold groups: "
        f"{offset_data['scaffold_group'].nunique()}"
    )
    print("Fold counts:")
    print(
        offset_data["fold"].value_counts()
        .sort_index()
        .to_string()
    )

    if len(offset_data) != 984:
        raise ValueError(
            "Expected 984 compounds with complete parallel-offset data."
        )

    for name, added_features in candidates.items():

        model_features = BASE_FEATURES + added_features

        print(f"Training {name}...")

        if name == OFFSET_MODEL:

            # Matching baseline trained on exactly the same 984 compounds.
            print(f"Training {COMMON_BASELINE}...")

            results[COMMON_BASELINE] = fit_oof(
                offset_data,
                BASE_FEATURES + [hyd, arom_fraction],
                COMMON_BASELINE,
            )

            # New candidate: existing best feature combination plus offset.
            results[name] = fit_oof(
                offset_data,
                model_features,
                name,
            )

        else:
            # All existing models retain the original 1,059-compound cohort.
            results[name] = fit_oof(
                data,
                model_features,
                name,
            )

    baseline = results["G_baseline"]

    stored = predictions[
        ["compound_id", "G_unweighted"]
    ].copy()

    baseline_check = baseline.merge(
        stored,
        on="compound_id",
        validate="one_to_one",
    )

    max_difference = np.max(
        np.abs(
            baseline_check["score"]
            - baseline_check["G_unweighted"]
        )
    )

    correlation = baseline_check[
        ["score", "G_unweighted"]
    ].corr(method="spearman").iloc[0, 1]

    print("\nBASELINE VALIDATION")
    print(f"Spearman correlation: {correlation:.12f}")
    print(f"Maximum score difference: {max_difference:.12g}")

    if not np.isfinite(max_difference) or max_difference > 1e-6:
        raise ValueError(
            "Model G baseline does not reproduce. "
            "No model comparisons accepted."
        )

    # --------------------------------------------------------
    # Pooled and fold-specific metrics.
    # --------------------------------------------------------

    metric_rows = []

    for name, result in results.items():
        for evaluation, mask in [
            ("pooled_oof_3_4", np.ones(len(result), dtype=bool)),
            ("fold3", result["fold"].to_numpy() == 3),
            ("fold4", result["fold"].to_numpy() == 4),
        ]:
            metrics = calculate_metrics(
                result.loc[mask, "label"],
                result.loc[mask, "score"],
            )

            metric_rows.append({
                "model": name,
                "evaluation": evaluation,
                **metrics,
            })

    metrics_df = pd.DataFrame(metric_rows)
    metrics_df.to_csv(OUT_METRICS, index=False)

    # --------------------------------------------------------
    # Bootstrap comparisons.
    # --------------------------------------------------------

    comparisons = [
        ("G_plus_HYD_AROM_fraction_common_offset",
         "G_plus_HYD_AROM_fraction_plus_parallel_offset"),
        ("G_baseline", "G_plus_HYD"),
        ("G_baseline", "G_plus_AROM_count"),
        ("G_baseline", "G_plus_AROM_fraction"),
        ("G_baseline", "G_plus_HYD_AROM_count"),
        ("G_baseline", "G_plus_HYD_AROM_fraction"),
        ("G_baseline", "G_AROMATIC_only"),
        ("G_baseline", "G_HYD_AROMATIC"),
        ("G_baseline", "G_COMPACT_all_four"),
        ("G_baseline", "G_COMPACT_minus_HYD"),
        ("G_baseline", "G_COMPACT_minus_AROM_count"),
        ("G_baseline", "G_COMPACT_minus_AROM_fraction"),
        ("G_baseline", "G_COMPACT_minus_HB"),
        ("G_baseline", "G_HB_only"),

        # Direct comparisons of the leading candidates.
        ("G_plus_HYD", "G_plus_HYD_AROM_fraction"),
        ("G_plus_AROM_fraction", "G_plus_HYD_AROM_fraction"),
        ("G_plus_HYD_AROM_fraction", "G_COMPACT_all_four"),
        ("G_plus_HYD_AROM_fraction", "G_COMPACT_minus_HB"),
        ("G_COMPACT_minus_HB", "G_COMPACT_all_four"),
    ]

    bootstrap_rows = []

    print("\nRunning paired scaffold bootstrap...")

    for reference_name, candidate_name in comparisons:
        print(
            f"Comparing {candidate_name} against {reference_name}..."
        )

        comparison = compare_models(
            reference_name,
            results[reference_name],
            candidate_name,
            results[candidate_name],
        )

        bootstrap_rows.append(comparison)

    bootstrap_df = pd.DataFrame(bootstrap_rows)
    bootstrap_df.to_csv(OUT_BOOT, index=False)

    # --------------------------------------------------------
    # Save predictions.
    # --------------------------------------------------------

    prediction_output = pd.concat(
        list(results.values()),
        ignore_index=True,
    )

    prediction_output.to_csv(OUT_PRED, index=False)

    # --------------------------------------------------------
    # Print summary.
    # --------------------------------------------------------

    print("\nMODEL METRICS")
    print(
        metrics_df[
            [
                "model",
                "evaluation",
                "roc_auc",
                "average_precision",
                "ef1_percent",
                "ef5_percent",
            ]
        ].to_string(index=False)
    )

    print("\nPAIRED SCAFFOLD BOOTSTRAP")
    print(bootstrap_df.to_string(index=False))

    print("\nOUTPUT FILES")
    for file in (
        OUT_METRICS,
        OUT_BOOT,
        OUT_PRED,
        OUT_FEATURES,
    ):
        print(file.relative_to(ROOT))

    print("\nComparison complete.")
    print("Original Model G files were not modified.")
    print("Only folds 3 and 4 were used for fitting.")
    print("Folds 0, 1 and 2 were not used.")


if __name__ == "__main__":
    main()
