
#!/usr/bin/env python
"""
Compare original Model G against Model G + S303 pose-frequency.

Training procedure deliberately matches compare_models_ABCDG_VSD.py:
- Development folds 3 and 4 only
- Reciprocal out-of-fold evaluation
- StandardScaler
- Unweighted LogisticRegression
- liblinear, max_iter=5000, random_state=2026

The candidate adds only S303_frequency.

A paired scaffold-cluster bootstrap evaluates pooled OOF metric
differences. This is distinct from the compound bootstrap in the
original model comparison script.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"

ABCD_PATH = REPORTS / "model_comparison_ABCD.csv"
VSD_PATH = ROOT / "docking" / "results" / "vsd_7CR1_scores.csv"
HBOND_PATH = REPORTS / "hbond_residue_persistence_matched.csv"
SCAFFOLD_PATH = REPORTS / "model_G_class_weight_predictions.csv"

PRED_OUT = REPORTS / "model_G_plus_S303_predictions.csv"
METRICS_OUT = REPORTS / "model_G_plus_S303_metrics.csv"
BOOTSTRAP_OUT = REPORTS / "model_G_plus_S303_scaffold_bootstrap.csv"

BASE_FEATURES = [
    "similarity",
    "pore_favorable",
    "ser303_feature",
    "multipose_fraction",
    "vsd_favorable",
]

CANDIDATE_FEATURES = BASE_FEATURES + ["S303_frequency"]


def require_columns(df, required, filename):
    missing = sorted(set(required) - set(df.columns))
    if missing:
        raise ValueError(
            f"{filename.name} is missing columns: {missing}\n"
            f"Available columns: {df.columns.tolist()}"
        )


def ef_at_fraction(y, score, fraction):
    n = len(y)
    k = max(1, int(np.ceil(n * fraction)))
    order = np.argsort(-score)[:k]
    prevalence = float(np.mean(y))

    if prevalence == 0:
        return float("nan")

    return float(np.mean(y[order]) / prevalence)


def calculate_metrics(y, score):
    if len(np.unique(y)) != 2:
        return {
            "roc_auc": np.nan,
            "average_precision": np.nan,
            "ef1_percent": np.nan,
            "ef5_percent": np.nan,
        }

    return {
        "roc_auc": float(roc_auc_score(y, score)),
        "average_precision": float(
            average_precision_score(y, score)
        ),
        "ef1_percent": ef_at_fraction(y, score, 0.01),
        "ef5_percent": ef_at_fraction(y, score, 0.05),
    }


def fit_oof(data, features, model_name):
    """Train on one fold and predict the other, then reverse."""
    predictions = pd.Series(index=data.index, dtype=float)

    for test_fold in (3, 4):
        train = data.loc[data["fold"] != test_fold]
        test = data.loc[data["fold"] == test_fold]

        if train.empty or test.empty:
            raise ValueError(
                f"{model_name}: missing training or test data "
                f"for fold {test_fold}"
            )

        if train["label"].nunique() != 2:
            raise ValueError(
                f"{model_name}: training data for test fold "
                f"{test_fold} does not contain both classes"
            )

        x_train = train[features].astype(float)
        x_test = test[features].astype(float)
        y_train = train["label"].astype(int)

        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(
                solver="liblinear",
                max_iter=5000,
                random_state=2026,
            ),
        )

        model.fit(x_train, y_train)
        predictions.loc[test.index] = model.predict_proba(
            x_test
        )[:, 1]

    if predictions.isna().any():
        raise ValueError(
            f"{model_name}: some compounds have no OOF prediction"
        )

    return predictions


def scaffold_cluster_bootstrap(
    data,
    baseline_score,
    candidate_score,
    n_boot=2000,
    seed=2026,
):
    """
    Paired bootstrap resampling whole scaffold groups.

    Every selected scaffold contributes all its compounds.
    Baseline and candidate are evaluated on exactly the same
    resampled compounds in each replicate.
    """
    rng = np.random.default_rng(seed)

    scaffold_values = data["scaffold_group"].unique()
    scaffold_indices = {
        scaffold: np.flatnonzero(
            data["scaffold_group"].to_numpy() == scaffold
        )
        for scaffold in scaffold_values
    }

    y = data["label"].to_numpy(dtype=int)
    base = np.asarray(baseline_score, dtype=float)
    candidate = np.asarray(candidate_score, dtype=float)

    observed_auc = (
        roc_auc_score(y, candidate)
        - roc_auc_score(y, base)
    )
    observed_ap = (
        average_precision_score(y, candidate)
        - average_precision_score(y, base)
    )

    auc_deltas = []
    ap_deltas = []
    invalid = 0

    n_scaffolds = len(scaffold_values)

    for _ in range(n_boot):
        sampled_scaffolds = rng.choice(
            scaffold_values,
            size=n_scaffolds,
            replace=True,
        )

        # Repeated scaffold draws repeat all compounds in that scaffold.
        indices = np.concatenate([
            scaffold_indices[s] for s in sampled_scaffolds
        ])

        y_sample = y[indices]

        if len(np.unique(y_sample)) != 2:
            invalid += 1
            continue

        base_sample = base[indices]
        candidate_sample = candidate[indices]

        auc_deltas.append(
            roc_auc_score(y_sample, candidate_sample)
            - roc_auc_score(y_sample, base_sample)
        )

        ap_deltas.append(
            average_precision_score(y_sample, candidate_sample)
            - average_precision_score(y_sample, base_sample)
        )

    if not auc_deltas:
        raise ValueError(
            "No valid scaffold bootstrap replicates contained both classes."
        )

    auc_ci = np.percentile(auc_deltas, [2.5, 97.5])
    ap_ci = np.percentile(ap_deltas, [2.5, 97.5])

    return [
        {
            "metric": "roc_auc",
            "baseline": roc_auc_score(y, base),
            "candidate": roc_auc_score(y, candidate),
            "delta_candidate_minus_baseline": observed_auc,
            "ci95_low": float(auc_ci[0]),
            "ci95_high": float(auc_ci[1]),
            "valid_replicates": len(auc_deltas),
            "invalid_replicates": invalid,
            "bootstrap_replicates_requested": n_boot,
            "resampling_unit": "scaffold_group",
        },
        {
            "metric": "average_precision",
            "baseline": average_precision_score(y, base),
            "candidate": average_precision_score(y, candidate),
            "delta_candidate_minus_baseline": observed_ap,
            "ci95_low": float(ap_ci[0]),
            "ci95_high": float(ap_ci[1]),
            "valid_replicates": len(ap_deltas),
            "invalid_replicates": invalid,
            "bootstrap_replicates_requested": n_boot,
            "resampling_unit": "scaffold_group",
        },
    ]


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    for path in [
        ABCD_PATH,
        VSD_PATH,
        HBOND_PATH,
        SCAFFOLD_PATH,
    ]:
        if not path.exists():
            raise FileNotFoundError(f"Cannot find {path}")

    # --------------------------------------------------------
    # Load original Model G input sources
    # --------------------------------------------------------

    abcd = pd.read_csv(ABCD_PATH)
    vsd = pd.read_csv(VSD_PATH)
    hbond = pd.read_csv(HBOND_PATH)
    scaffold = pd.read_csv(SCAFFOLD_PATH)

    require_columns(
        abcd,
        {
            "compound_id", "kind", "fold", "label",
            "similarity", "vina_score",
            "ser303_feature", "multipose_fraction",
        },
        ABCD_PATH,
    )

    require_columns(
        vsd,
        {"compound_id", "fold", "vina_score", "status"},
        VSD_PATH,
    )

    require_columns(
        hbond,
        {"compound_id", "S303_frequency"},
        HBOND_PATH,
    )

    require_columns(
        scaffold,
        {"compound_id", "fold", "label", "scaffold_group"},
        SCAFFOLD_PATH,
    )

    # Use only development folds 3 and 4.
    # Use only development folds 3 and 4.
    abcd = abcd.loc[abcd["fold"].isin([3, 4])].copy()
    vsd = vsd.loc[vsd["fold"].isin([3, 4])].copy()

    # Use the exact common complete-case cohort available in:
    # - S303 frequency data
    # - Model G scaffold metadata
    hbond_ids = set(hbond["compound_id"])
    scaffold_ids = set(scaffold["compound_id"])

    eligible_ids = hbond_ids.intersection(scaffold_ids)

    excluded = abcd.loc[
        ~abcd["compound_id"].isin(eligible_ids)
    ].copy()

    print("\nComplete-case cohort filtering:")
    print("Original A-D compounds:", len(abcd))
    print("Eligible compounds:", abcd["compound_id"].isin(eligible_ids).sum())
    print("Excluded compounds:", len(excluded))

    if len(excluded):
        print("Excluded label counts:")
        print(excluded["label"].value_counts().sort_index().to_string())

        if (excluded["label"] != 0).any():
            raise ValueError(
                "Unexpected active compound excluded from complete-case cohort."
            )

    abcd = abcd.loc[
        abcd["compound_id"].isin(eligible_ids)
    ].copy()

    if len(abcd) != 1059:
        raise ValueError(
            f"Expected 1059 complete-case compounds, found {len(abcd)}."
        )

    if int(abcd["label"].sum()) != 97:
        raise ValueError(
            "Expected all 97 active compounds to remain in the cohort."
        )

    if abcd["compound_id"].duplicated().any():
        raise ValueError("Duplicate compound IDs in A-D input.")

    if vsd["compound_id"].duplicated().any():
        raise ValueError("Duplicate compound IDs in VSD input.")

    if hbond["compound_id"].duplicated().any():
        raise ValueError("Duplicate compound IDs in HBond input.")

    if scaffold["compound_id"].duplicated().any():
        raise ValueError("Duplicate compound IDs in scaffold input.")

    # --------------------------------------------------------
    # Reproduce original VSD and pore feature preparation
    # --------------------------------------------------------

    vsd_ok = vsd.loc[
        vsd["status"].astype(str).str.lower().eq("ok")
    ].copy()

    if vsd_ok.empty:
        raise ValueError("No successful VSD docking records.")

    vsd_ok["vsd_favorable"] = -pd.to_numeric(
        vsd_ok["vina_score"], errors="coerce"
    )

    if vsd_ok["vsd_favorable"].isna().any():
        raise ValueError("Invalid VSD docking scores.")

    merged = abcd.merge(
        vsd_ok[["compound_id", "fold", "vsd_favorable"]],
        on="compound_id",
        how="left",
        suffixes=("", "_vsd"),
        validate="one_to_one",
        indicator=True,
    )

    missing_vsd = merged.loc[
        merged["_merge"] != "both", "compound_id"
    ].tolist()

    if missing_vsd:
        raise ValueError(
            f"{len(missing_vsd)} compounds lack successful VSD scores. "
            f"Examples: {missing_vsd[:10]}"
        )

    if (merged["fold"] != merged["fold_vsd"]).any():
        raise ValueError("Pore and VSD fold assignments disagree.")

    merged = merged.drop(columns=["_merge", "fold_vsd"])

    merged["pore_favorable"] = -pd.to_numeric(
        merged["vina_score"], errors="coerce"
    )

    # --------------------------------------------------------
    # Add S303 frequency and scaffold groups
    # --------------------------------------------------------

    merged = merged.merge(
        hbond[["compound_id", "S303_frequency"]],
        on="compound_id",
        how="left",
        validate="one_to_one",
        indicator="hbond_merge",
    )

    missing_hbond = merged.loc[
        merged["hbond_merge"] != "both", "compound_id"
    ].tolist()

    if missing_hbond:
        raise ValueError(
            f"{len(missing_hbond)} compounds lack S303 frequency. "
            f"Examples: {missing_hbond[:10]}"
        )

    merged = merged.drop(columns=["hbond_merge"])

    merged = merged.merge(
        scaffold[["compound_id", "fold", "label", "scaffold_group"]],
        on="compound_id",
        how="left",
        suffixes=("", "_scaffold"),
        validate="one_to_one",
        indicator="scaffold_merge",
    )

    if (merged["scaffold_merge"] != "both").any():
        raise ValueError("Some compounds lack scaffold metadata.")

    if (merged["fold"] != merged["fold_scaffold"]).any():
        raise ValueError("Scaffold metadata fold mismatch.")

    if (merged["label"] != merged["label_scaffold"]).any():
        raise ValueError("Scaffold metadata label mismatch.")

    merged = merged.drop(
        columns=[
            "scaffold_merge",
            "fold_scaffold",
            "label_scaffold",
        ]
    )

    if merged["scaffold_group"].isna().any():
        raise ValueError("Missing scaffold_group values.")

    # --------------------------------------------------------
    # Validate model inputs
    # --------------------------------------------------------

    all_features = CANDIDATE_FEATURES

    for col in ["label"] + all_features:
        merged[col] = pd.to_numeric(
            merged[col], errors="coerce"
        )

    if merged[["label"] + all_features].isna().any().any():
        bad = merged[["label"] + all_features].columns[
            merged[["label"] + all_features].isna().any()
        ].tolist()
        raise ValueError(f"Missing or invalid model inputs: {bad}")

    merged["label"] = merged["label"].astype(int)

    if not set(merged["label"].unique()).issubset({0, 1}):
        raise ValueError("Labels must be binary 0/1.")

    if set(merged["fold"].unique()) != {3, 4}:
        raise ValueError(
            f"Expected folds 3 and 4; found {sorted(merged['fold'].unique())}"
        )

    # --------------------------------------------------------
    # Fit baseline and candidate using identical OOF procedure
    # --------------------------------------------------------

    merged["G_baseline_oof"] = fit_oof(
        merged,
        BASE_FEATURES,
        "G_baseline",
    )

    merged["G_plus_S303_oof"] = fit_oof(
        merged,
        CANDIDATE_FEATURES,
        "G_plus_S303",
    )

    print("\n" + "=" * 70)
    print("DATASET")
    print("=" * 70)
    print("Matched compounds:", len(merged))
    print("Actives:", int(merged["label"].sum()))
    print("Decoys:", int((merged["label"] == 0).sum()))
    print("Scaffold groups:", merged["scaffold_group"].nunique())
    print("Fold counts:")
    print(merged.groupby(["fold", "label"]).size().to_string())

    # --------------------------------------------------------
    # Compare stored G_unweighted score with reproduced baseline
    # --------------------------------------------------------

    stored = scaffold[
        ["compound_id", "G_unweighted"]
    ].copy()

    stored["G_unweighted"] = pd.to_numeric(
        stored["G_unweighted"], errors="coerce"
    )

    comparison = merged[["compound_id", "G_baseline_oof"]].merge(
        stored,
        on="compound_id",
        how="left",
        validate="one_to_one",
    )

    valid = comparison.dropna(
        subset=["G_baseline_oof", "G_unweighted"]
    )

    if len(valid) == len(merged):
        correlation = valid[
            ["G_baseline_oof", "G_unweighted"]
        ].corr(method="spearman").iloc[0, 1]

        max_abs_difference = np.max(
            np.abs(
                valid["G_baseline_oof"].to_numpy()
                - valid["G_unweighted"].to_numpy()
            )
        )

        print("\nStored G_unweighted comparison:")
        print("Spearman correlation:", round(correlation, 6))
        print("Maximum absolute score difference:",
              round(float(max_abs_difference), 8))
    else:
        print(
            "\nWARNING: Could not compare all reproduced baseline "
            "scores with stored G_unweighted scores."
        )

    # --------------------------------------------------------
    # Metrics: pooled OOF and each fold
    # --------------------------------------------------------

    metric_rows = []

    evaluations = [
        ("pooled_oof_3_4", merged),
        ("fold3", merged.loc[merged["fold"] == 3]),
        ("fold4", merged.loc[merged["fold"] == 4]),
    ]

    for evaluation, subset in evaluations:
        y = subset["label"].to_numpy(dtype=int)

        for model_name, score_col in [
            ("G_baseline", "G_baseline_oof"),
            ("G_plus_S303", "G_plus_S303_oof"),
        ]:
            result = calculate_metrics(
                y,
                subset[score_col].to_numpy(dtype=float),
            )

            metric_rows.append({
                "model": model_name,
                "evaluation": evaluation,
                "n": len(subset),
                "actives": int(y.sum()),
                "prevalence": float(y.mean()),
                **result,
            })

    metrics_df = pd.DataFrame(metric_rows)

    print("\n" + "=" * 70)
    print("MODEL PERFORMANCE")
    print("=" * 70)
    print(metrics_df.round(5).to_string(index=False))

    # --------------------------------------------------------
    # Paired scaffold-cluster bootstrap on pooled OOF predictions
    # --------------------------------------------------------

    print("\nRunning paired scaffold-cluster bootstrap...")

    bootstrap_rows = scaffold_cluster_bootstrap(
        merged,
        merged["G_baseline_oof"].to_numpy(dtype=float),
        merged["G_plus_S303_oof"].to_numpy(dtype=float),
        n_boot=args.bootstrap,
        seed=args.seed,
    )

    bootstrap_df = pd.DataFrame(bootstrap_rows)

    print("\n" + "=" * 70)
    print("PAIRED SCAFFOLD-CLUSTER BOOTSTRAP")
    print("=" * 70)
    print(bootstrap_df.round(6).to_string(index=False))

    # --------------------------------------------------------
    # Save outputs
    # --------------------------------------------------------

    prediction_columns = [
        "compound_id",
        "kind",
        "fold",
        "label",
        "scaffold_group",
        *BASE_FEATURES,
        "S303_frequency",
        "G_baseline_oof",
        "G_plus_S303_oof",
    ]

    merged[prediction_columns].to_csv(
        PRED_OUT,
        index=False,
    )

    metrics_df.to_csv(METRICS_OUT, index=False)
    bootstrap_df.to_csv(BOOTSTRAP_OUT, index=False)

    print("\nCreated:")
    print(PRED_OUT)
    print(METRICS_OUT)
    print(BOOTSTRAP_OUT)

    print("\nOriginal Model G files were not modified.")
    print("Folds 0-2 were not loaded or evaluated.")


if __name__ == "__main__":
    try:
        import argparse

        parser = argparse.ArgumentParser()
        parser.add_argument("--bootstrap", type=int, default=2000)
        parser.add_argument("--seed", type=int, default=2026)
        args = parser.parse_args()

        main()

    except Exception as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
