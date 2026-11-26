
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"

PRED_FILE = REPORTS / "model_G_class_weight_predictions.csv"
GEOMETRY_FILE = REPORTS / "aromatic_validated_compound_features.csv"
METADATA_FILE = REPORTS / "model_G_full_ranked_metadata.csv"

OUT_METRICS = REPORTS / "G_aromatic_geometry_metrics.csv"
OUT_BOOTSTRAP = REPORTS / "G_aromatic_geometry_bootstrap.csv"
OUT_PREDICTIONS = REPORTS / "G_aromatic_geometry_predictions.csv"
OUT_DATASET = REPORTS / "G_aromatic_geometry_dataset.csv"
OUT_SUMMARY = REPORTS / "G_aromatic_geometry_summary.txt"

BASE_FEATURES = [
    "similarity",
    "pore_favorable",
    "ser303_feature",
    "multipose_fraction",
    "vsd_favorable",
]

CANDIDATES = {
    "G_plus_lateral_offset":
        "mean_best_parallel_lateral_offset_A_mean",
    "G_plus_centroid_distance":
        "mean_best_cycle_centroid_distance_A_mean",
    "G_plus_ring_normal_angle":
        "mean_best_ring_normal_angle_deg_mean",
}

N_BOOTSTRAP = 2000
RANDOM_STATE = 2026


def calculate_metrics(y, scores):
    y = np.asarray(y, dtype=int)
    scores = np.asarray(scores, dtype=float)

    if len(np.unique(y)) != 2:
        return {
            "roc_auc": np.nan,
            "average_precision": np.nan,
            "ef1": np.nan,
            "ef5": np.nan,
        }

    prevalence = y.mean()
    order = np.argsort(-scores)

    n1 = max(1, int(np.ceil(len(y) * 0.01)))
    n5 = max(1, int(np.ceil(len(y) * 0.05)))

    return {
        "roc_auc": roc_auc_score(y, scores),
        "average_precision": average_precision_score(y, scores),
        "ef1": y[order[:n1]].mean() / prevalence,
        "ef5": y[order[:n5]].mean() / prevalence,
    }


def fit_predict(train, test, features):
    scaler = StandardScaler()

    x_train = scaler.fit_transform(train[features])
    x_test = scaler.transform(test[features])

    model = LogisticRegression(
        solver="liblinear",
        max_iter=5000,
        random_state=2026,
    )

    model.fit(x_train, train["label"])

    return model.predict_proba(x_test)[:, 1]


def scaffold_bootstrap(data, baseline_scores, candidate_scores):
    rng = np.random.default_rng(RANDOM_STATE)

    groups = data["bootstrap_group"].astype(str).to_numpy()
    unique_groups = np.unique(groups)

    y_all = data["label"].to_numpy(dtype=int)
    baseline_scores = np.asarray(baseline_scores)
    candidate_scores = np.asarray(candidate_scores)

    rows = []

    for replicate in range(N_BOOTSTRAP):
        sampled = rng.choice(
            unique_groups,
            size=len(unique_groups),
            replace=True,
        )

        indices = np.concatenate([
            np.flatnonzero(groups == group)
            for group in sampled
        ])

        y = y_all[indices]

        if len(np.unique(y)) < 2:
            continue

        base = calculate_metrics(y, baseline_scores[indices])
        cand = calculate_metrics(y, candidate_scores[indices])

        rows.append({
            "replicate": replicate,
            "delta_auc": cand["roc_auc"] - base["roc_auc"],
            "delta_ap": (
                cand["average_precision"] - base["average_precision"]
            ),
            "delta_ef1": cand["ef1"] - base["ef1"],
            "delta_ef5": cand["ef5"] - base["ef5"],
        })

    return pd.DataFrame(rows)


def summarize_bootstrap(bootstrap, model_name):
    result = {"model": model_name}

    for metric in ["delta_auc", "delta_ap", "delta_ef1", "delta_ef5"]:
        values = bootstrap[metric].dropna()

        result[f"{metric}_mean"] = values.mean()
        result[f"{metric}_ci_low"] = values.quantile(0.025)
        result[f"{metric}_ci_high"] = values.quantile(0.975)

    return result


def main():
    pred = pd.read_csv(PRED_FILE)
    geometry = pd.read_csv(GEOMETRY_FILE)
    metadata = pd.read_csv(METADATA_FILE)

    for df, name in [
        (pred, "predictions"),
        (geometry, "geometry"),
        (metadata, "metadata"),
    ]:
        if df["compound_id"].duplicated().any():
            raise ValueError(f"Duplicate compound IDs in {name}")

    for feature in BASE_FEATURES:
        if feature not in pred.columns:
            raise ValueError(f"Missing Model G feature: {feature}")

    for feature in CANDIDATES.values():
        if feature not in geometry.columns:
            raise ValueError(f"Missing geometry feature: {feature}")

    if "scaffold_group" not in pred.columns:
        raise ValueError("Predictions missing scaffold_group")

    data = pred.merge(
        geometry[["compound_id"] + list(CANDIDATES.values())],
        on="compound_id",
        how="left",
        validate="one_to_one",
    )

    required = BASE_FEATURES + list(CANDIDATES.values())

    for col in required:
        data[col] = pd.to_numeric(data[col], errors="coerce")

    data["label"] = pd.to_numeric(
        data["label"], errors="raise"
    ).astype(int)

    data["fold"] = pd.to_numeric(
        data["fold"], errors="raise"
    ).astype(int)

    if data["scaffold_group"].isna().any():
        raise ValueError("Missing scaffold_group; refusing invalid bootstrap")

    data["bootstrap_group"] = data["scaffold_group"].astype(str)

    # Same compounds for baseline and all candidate models.
    complete = data.dropna(subset=required).copy()
    complete = complete[complete["fold"].isin([3, 4])].copy()
    complete = complete.sort_values("compound_id").reset_index(drop=True)

    if complete.empty:
        raise RuntimeError("No complete-case compounds.")

    if complete["fold"].nunique() != 2:
        raise RuntimeError("Both folds 3 and 4 are required.")

    if complete["label"].nunique() != 2:
        raise RuntimeError("Complete-case cohort must contain both labels.")

    print("COMPLETE-CASE COHORT")
    print("Rows:", len(complete))
    print("Active:", int(complete.label.sum()))
    print("Decoy:", int((complete.label == 0).sum()))
    print("Scaffold groups:", complete["scaffold_group"].nunique())
    print("Bootstrap groups:", complete["bootstrap_group"].nunique())
    print("\nFold counts:")
    print(complete.groupby(["fold", "label"]).size().to_string())

    model_features = {
        "G_baseline": BASE_FEATURES,
        **{
            name: BASE_FEATURES + [feature]
            for name, feature in CANDIDATES.items()
        },
    }

    predictions = []
    metric_rows = []
    score_arrays = {}

    for model_name, features in model_features.items():
        fold_results = []

        for test_fold in [3, 4]:
            train = complete[complete["fold"] != test_fold].copy()
            test = complete[complete["fold"] == test_fold].copy()

            scores = fit_predict(train, test, features)

            part = test[
                ["compound_id", "label", "fold", "bootstrap_group"]
            ].copy()

            part["model"] = model_name
            part["predicted_score"] = scores
            fold_results.append(part)

        result = pd.concat(fold_results, ignore_index=True)
        result = result.sort_values("compound_id").reset_index(drop=True)

        score_arrays[model_name] = result["predicted_score"].to_numpy()
        predictions.append(result)

        overall = calculate_metrics(
            result["label"], result["predicted_score"]
        )

        metric_rows.append({
            "model": model_name,
            "cohort": "pooled",
            "n": len(result),
            "active": int(result.label.sum()),
            **overall,
        })

        for fold in [3, 4]:
            subset = result[result["fold"] == fold]
            fold_metrics = calculate_metrics(
                subset["label"], subset["predicted_score"]
            )

            metric_rows.append({
                "model": model_name,
                "cohort": f"fold_{fold}",
                "n": len(subset),
                "active": int(subset.label.sum()),
                **fold_metrics,
            })

    baseline_scores = score_arrays["G_baseline"]
    bootstrap_results = []

    for model_name in CANDIDATES:
        bootstrap = scaffold_bootstrap(
            complete,
            baseline_scores,
            score_arrays[model_name],
        )

        bootstrap["model"] = model_name
        bootstrap_results.append(bootstrap)

        summary = summarize_bootstrap(bootstrap, model_name)

        metric_rows.append({
            "model": model_name,
            "cohort": "bootstrap_delta_vs_G",
            "n": len(complete),
            "active": int(complete.label.sum()),
            "roc_auc": summary["delta_auc_mean"],
            "average_precision": summary["delta_ap_mean"],
            "ef1": summary["delta_ef1_mean"],
            "ef5": summary["delta_ef5_mean"],
        })

    metrics = pd.DataFrame(metric_rows)
    bootstraps = pd.concat(bootstrap_results, ignore_index=True)
    all_predictions = pd.concat(predictions, ignore_index=True)

    metrics.to_csv(OUT_METRICS, index=False)
    bootstraps.to_csv(OUT_BOOTSTRAP, index=False)
    all_predictions.to_csv(OUT_PREDICTIONS, index=False)
    complete.to_csv(OUT_DATASET, index=False)

    summary_lines = [
        "MODEL G + AROMATIC GEOMETRY COMPARISON",
        "=" * 60,
        f"Complete-case compounds: {len(complete)}",
        f"Active: {int(complete.label.sum())}",
        f"Decoys: {int((complete.label == 0).sum())}",
        f"Bootstrap groups: {complete.bootstrap_group.nunique()}",
        f"Bootstrap replicates requested: {N_BOOTSTRAP}",
        "",
        "METRICS",
        metrics.to_string(index=False),
        "",
        "PAIRED SCAFFOLD BOOTSTRAP DELTAS VS REBUILT BASELINE",
    ]

    for model_name in CANDIDATES:
        summary_lines.append(
            str(summarize_bootstrap(
                bootstraps[bootstraps.model == model_name],
                model_name,
            ))
        )

    summary_lines.extend([
        "",
        "All models use identical complete-case compounds.",
        "Folds 3 and 4 are reciprocal train/test folds.",
        "Folds 0-2 were not used.",
        "Matched scaffold_group labels used for paired bootstrap.",
        "These comparisons are exploratory, not independent validation.",
    ])

    OUT_SUMMARY.write_text(
        "\n".join(summary_lines),
        encoding="utf-8",
    )

    print("\nMETRICS")
    print(metrics.to_string(index=False))

    print("\nBOOTSTRAP DELTAS")
    for model_name in CANDIDATES:
        print(summarize_bootstrap(
            bootstraps[bootstraps.model == model_name],
            model_name,
        ))

    print("\nOUTPUT FILES")
    print(OUT_METRICS)
    print(OUT_BOOTSTRAP)
    print(OUT_PREDICTIONS)
    print(OUT_DATASET)
    print(OUT_SUMMARY)


if __name__ == "__main__":
    main()
