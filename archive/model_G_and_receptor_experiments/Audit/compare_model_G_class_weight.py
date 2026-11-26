from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"

INPUT = REPORTS / "model_K_predictions.csv"

OUT_PREDICTIONS = REPORTS / "model_G_class_weight_predictions.csv"
OUT_METRICS = REPORTS / "model_G_class_weight_metrics.csv"
OUT_BOOTSTRAP = REPORTS / "model_G_class_weight_bootstrap.csv"

SEED = 2026
N_BOOT = 2000

G_FEATURES = [
    "similarity",
    "pore_favorable",
    "ser303_feature",
    "multipose_fraction",
    "vsd_favorable",
]


# ============================================================
# METRICS
# ============================================================

def calculate_metrics(y, scores):

    y = np.asarray(y, dtype=int)
    scores = np.asarray(scores, dtype=float)

    prevalence = float(np.mean(y))

    auc = roc_auc_score(y, scores)
    pr_auc = average_precision_score(y, scores)

    results = {
        "roc_auc": float(auc),
        "pr_auc": float(pr_auc),
        "prevalence": prevalence,
    }

    for fraction in (0.01, 0.05):

        n_top = max(1, int(np.ceil(len(y) * fraction)))

        order = np.argsort(-scores)
        top_indices = order[:n_top]

        hits = int(y[top_indices].sum())

        precision_top = hits / n_top
        recall_top = hits / max(1, int(y.sum()))

        enrichment = (
            precision_top / prevalence
            if prevalence > 0
            else np.nan
        )

        label = int(fraction * 100)

        results[f"ef{label}_percent"] = float(enrichment)
        results[f"active_recall_top_{label}_percent"] = float(
            recall_top
        )

    return results


# ============================================================
# MODEL FITTING
# ============================================================

def fit_oof(data, class_weight):

    predictions = pd.Series(
        index=data.index,
        dtype=float,
    )

    for test_fold in (3, 4):

        train_fold = 7 - test_fold

        train = data.loc[
            data["fold"] == train_fold
        ].copy()

        test = data.loc[
            data["fold"] == test_fold
        ].copy()

        if train.empty or test.empty:
            raise ValueError(
                f"Missing train or test records for fold {test_fold}."
            )

        x_train = train[G_FEATURES].astype(float)
        x_test = test[G_FEATURES].astype(float)

        y_train = train["label"].astype(int)

        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(
                solver="liblinear",
                max_iter=5000,
                random_state=SEED,
                class_weight=class_weight,
            ),
        )

        model.fit(x_train, y_train)

        predictions.loc[test.index] = (
            model.predict_proba(x_test)[:, 1]
        )

        print(
            f"class_weight={class_weight!r}: "
            f"train fold {train_fold} -> "
            f"test fold {test_fold}; "
            f"train n={len(train)}, test n={len(test)}"
        )

    if predictions.isna().any():
        raise ValueError("Some OOF predictions were not generated.")

    return predictions


# ============================================================
# PAIRED SCAFFOLD-CLUSTER BOOTSTRAP
# ============================================================

def scaffold_bootstrap(
    data,
    candidate_col,
    reference_col,
    n_boot=N_BOOT,
):

    rng = np.random.default_rng(SEED)

    groups = data["scaffold_group"].unique()

    y = data["label"].to_numpy(dtype=int)
    candidate = data[candidate_col].to_numpy(dtype=float)
    reference = data[reference_col].to_numpy(dtype=float)

    grouped_indices = {
        group: np.flatnonzero(
            data["scaffold_group"].to_numpy() == group
        )
        for group in groups
    }

    observed_auc = (
        roc_auc_score(y, candidate)
        - roc_auc_score(y, reference)
    )

    observed_pr = (
        average_precision_score(y, candidate)
        - average_precision_score(y, reference)
    )

    auc_deltas = []
    pr_deltas = []

    for _ in range(n_boot):

        sampled_groups = rng.choice(
            groups,
            size=len(groups),
            replace=True,
        )

        indices = np.concatenate([
            grouped_indices[group]
            for group in sampled_groups
        ])

        if len(np.unique(y[indices])) != 2:
            continue

        auc_delta = (
            roc_auc_score(y[indices], candidate[indices])
            - roc_auc_score(y[indices], reference[indices])
        )

        pr_delta = (
            average_precision_score(y[indices], candidate[indices])
            - average_precision_score(y[indices], reference[indices])
        )

        auc_deltas.append(auc_delta)
        pr_deltas.append(pr_delta)

    if len(auc_deltas) < 100:
        raise ValueError(
            "Too few valid scaffold bootstrap replicates."
        )

    auc_low, auc_high = np.percentile(
        auc_deltas,
        [2.5, 97.5],
    )

    pr_low, pr_high = np.percentile(
        pr_deltas,
        [2.5, 97.5],
    )

    return {
        "comparison": f"{candidate_col} minus {reference_col}",
        "delta_roc_auc": float(observed_auc),
        "roc_auc_ci95_low": float(auc_low),
        "roc_auc_ci95_high": float(auc_high),
        "delta_pr_auc": float(observed_pr),
        "pr_auc_ci95_low": float(pr_low),
        "pr_auc_ci95_high": float(pr_high),
        "valid_replicates": len(auc_deltas),
        "n_scaffold_groups": len(groups),
        "resampling_unit": "Murcko scaffold group",
    }


# ============================================================
# MAIN
# ============================================================

def main():

    print("Loading:", INPUT)

    data = pd.read_csv(INPUT)

    required = (
        G_FEATURES
        + ["label", "fold", "scaffold_group"]
    )

    missing = [
        column for column in required
        if column not in data.columns
    ]

    if missing:
        raise ValueError(
            f"Required columns missing from input: {missing}"
        )

    data = data.loc[
        data["fold"].isin([3, 4])
    ].copy()

    # Keep exactly the same complete-case compounds for both models.
    data = data.dropna(
        subset=required
    ).copy()

    data["label"] = data["label"].astype(int)
    data["fold"] = data["fold"].astype(int)

    if set(data["label"].unique()) != {0, 1}:
        raise ValueError("Dataset must contain both classes.")

    # Verify that scaffold groups do not cross folds.
    groups3 = set(
        data.loc[data["fold"] == 3, "scaffold_group"]
    )

    groups4 = set(
        data.loc[data["fold"] == 4, "scaffold_group"]
    )

    shared = groups3.intersection(groups4)

    if shared:
        raise ValueError(
            f"Scaffold groups cross folds: {len(shared)}"
        )

    print("\nDATASET")
    print("Rows:", len(data))
    print("Actives:", int(data["label"].sum()))
    print("Decoys:", int((data["label"] == 0).sum()))
    print("Scaffold groups:", data["scaffold_group"].nunique())
    print("Shared scaffolds between folds:", len(shared))

    for fold in (3, 4):
        subset = data.loc[data["fold"] == fold]

        print(
            f"Fold {fold}: n={len(subset)}, "
            f"actives={int(subset['label'].sum())}, "
            f"decoys={int((subset['label'] == 0).sum())}"
        )

    # Fit both models using identical data and folds.
    data["G_unweighted"] = fit_oof(
        data,
        class_weight=None,
    )

    data["G_balanced"] = fit_oof(
        data,
        class_weight="balanced",
    )

    # Save paired OOF predictions.
    data.to_csv(
        OUT_PREDICTIONS,
        index=False,
    )

    # Calculate fold-specific and pooled metrics.
    metric_rows = []

    for model_name, score_col in [
        ("G_unweighted", "G_unweighted"),
        ("G_balanced", "G_balanced"),
    ]:

        for evaluation, subset in [
            ("fold3", data.loc[data["fold"] == 3]),
            ("fold4", data.loc[data["fold"] == 4]),
            ("pooled_oof_3_4", data),
        ]:

            values = calculate_metrics(
                subset["label"],
                subset[score_col],
            )

            metric_rows.append({
                "model": model_name,
                "evaluation": evaluation,
                "n": len(subset),
                "n_active": int(subset["label"].sum()),
                "n_decoy": int((subset["label"] == 0).sum()),
                **values,
            })

    metrics = pd.DataFrame(metric_rows)

    metrics.to_csv(
        OUT_METRICS,
        index=False,
    )

    # Paired scaffold-cluster bootstrap.
    bootstrap = pd.DataFrame([
        scaffold_bootstrap(
            data,
            "G_balanced",
            "G_unweighted",
        )
    ])

    bootstrap.to_csv(
        OUT_BOOTSTRAP,
        index=False,
    )

    print("\nMETRICS")
    print(metrics.to_string(index=False))

    print("\nPAIRED SCAFFOLD BOOTSTRAP")
    print(bootstrap.to_string(index=False))

    print("\nSAVED FILES")
    print(OUT_PREDICTIONS)
    print(OUT_METRICS)
    print(OUT_BOOTSTRAP)


if __name__ == "__main__":
    main()