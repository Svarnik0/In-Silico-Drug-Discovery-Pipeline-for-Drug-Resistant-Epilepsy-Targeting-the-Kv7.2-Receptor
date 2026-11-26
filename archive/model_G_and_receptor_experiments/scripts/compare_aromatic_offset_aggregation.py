
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"

PRED_FILE = REPORTS / "model_G_class_weight_predictions.csv"
CYCLE_FILE = REPORTS / "aromatic_fused_ring_cycles.csv"
GROUP_FILE = REPORTS / "aromatic_validated_interaction_groups.csv"

OUT_GROUP = REPORTS / "aromatic_offset_alternative_group_features.csv"
OUT_COMPOUND = REPORTS / "aromatic_offset_alternative_compound_features.csv"
OUT_METRICS = REPORTS / "G_aromatic_offset_alternative_metrics.csv"
OUT_BOOTSTRAP = REPORTS / "G_aromatic_offset_alternative_bootstrap.csv"
OUT_SUMMARY = REPORTS / "G_aromatic_offset_alternative_summary.txt"

BASE_FEATURES = [
    "similarity",
    "pore_favorable",
    "ser303_feature",
    "multipose_fraction",
    "vsd_favorable",
]

N_BOOTSTRAP = 2000
RANDOM_STATE = 2026

GROUP_KEYS = [
    "compound_id",
    "pose_index",
    "interaction_number",
    "protein_residue",
]


def calculate_metrics(y, scores):
    y = np.asarray(y, dtype=int)
    scores = np.asarray(scores, dtype=float)

    if len(np.unique(y)) < 2:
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
            "delta_ap": cand["average_precision"] - base["average_precision"],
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


def build_alternative_features():
    cycles = pd.read_csv(CYCLE_FILE)
    groups = pd.read_csv(GROUP_FILE)

    for name, df in [("cycles", cycles), ("groups", groups)]:
        missing = set(GROUP_KEYS) - set(df.columns)
        if missing:
            raise ValueError(f"{name} missing keys: {sorted(missing)}")

    if groups.duplicated(GROUP_KEYS).any():
        raise ValueError("Original interaction-group keys are not unique")

    if cycles.duplicated(GROUP_KEYS + ["cycle_number"]).any():
        raise ValueError("Duplicate cycle rows detected")

    # Restrict cycle geometry to the recorded 5.5 A centroid cutoff.
    # Keep all orientations for the all-cycle alternative.
    valid = cycles.loc[
        cycles["cycle_centroid_distance_A"].notna()
        & cycles["parallel_lateral_offset_A"].notna()
        & cycles["ring_normal_angle_deg"].notna()
    ].copy()

    parallel = valid.loc[
        valid["ring_normal_angle_deg"] <= 30
    ].copy()

    # Aggregate cycles within each original interaction group.
    all_cycle = valid.groupby(GROUP_KEYS).agg(
        all_cycle_min_lateral=("parallel_lateral_offset_A", "min"),
        all_cycle_mean_lateral=("parallel_lateral_offset_A", "mean"),
        all_cycle_n=("parallel_lateral_offset_A", "size"),
    )

    parallel_cycle = parallel.groupby(GROUP_KEYS).agg(
        parallel_min_lateral=("parallel_lateral_offset_A", "min"),
        parallel_mean_lateral=("parallel_lateral_offset_A", "mean"),
        parallel_n=("parallel_lateral_offset_A", "size"),
    )

    # Original interaction groups are the backbone.
    group_features = groups[GROUP_KEYS].drop_duplicates().merge(
        all_cycle,
        left_on=GROUP_KEYS,
        right_index=True,
        how="left",
        validate="one_to_one",
    ).merge(
        parallel_cycle,
        left_on=GROUP_KEYS,
        right_index=True,
        how="left",
        validate="one_to_one",
    )

    group_features["has_any_cycle"] = (
        group_features["all_cycle_n"].fillna(0) > 0
    ).astype(int)

    group_features["has_parallel_cycle"] = (
        group_features["parallel_n"].fillna(0) > 0
    ).astype(int)

    group_features.to_csv(OUT_GROUP, index=False)

    # Equal weight per original interaction group within each compound.
    compound_features = group_features.groupby("compound_id").agg(
        all_cycle_min_lateral_mean=("all_cycle_min_lateral", "mean"),
        all_cycle_mean_lateral_mean=("all_cycle_mean_lateral", "mean"),
        parallel_min_lateral_mean=("parallel_min_lateral", "mean"),
        parallel_mean_lateral_mean=("parallel_mean_lateral", "mean"),
        fraction_groups_with_any_cycle=("has_any_cycle", "mean"),
        fraction_groups_with_parallel_cycle=("has_parallel_cycle", "mean"),
        n_interaction_groups=("has_any_cycle", "size"),
    ).reset_index()

    compound_features.to_csv(OUT_COMPOUND, index=False)

    return compound_features


def main():
    pred = pd.read_csv(PRED_FILE)
    geometry = build_alternative_features()

    if pred["compound_id"].duplicated().any():
        raise ValueError("Duplicate compound IDs in Model G predictions")

    if "scaffold_group" not in pred.columns:
        raise ValueError("Predictions missing scaffold_group")

    for feature in BASE_FEATURES:
        if feature not in pred.columns:
            raise ValueError(f"Missing Model G feature: {feature}")

    candidates = {
        "G_plus_parallel_min_offset": "parallel_min_lateral_mean",
        "G_plus_parallel_mean_offset": "parallel_mean_lateral_mean",
        "G_plus_all_cycle_min_offset": "all_cycle_min_lateral_mean",
    }

    data = pred.merge(
        geometry,
        on="compound_id",
        how="left",
        validate="one_to_one",
    )

    # Match the previous complete-case cohort: all three candidate
    # descriptors must be available, preserving identical comparisons.
    required = BASE_FEATURES + list(candidates.values())
    data = data.dropna(subset=required).copy().reset_index(drop=True)

    data["bootstrap_group"] = data["scaffold_group"].astype(str)

    if data["bootstrap_group"].nunique() != 43:
        print("WARNING: scaffold group count differs from 43:",
              data["bootstrap_group"].nunique())

    print("\nALTERNATIVE OFFSET AUDIT")
    print("=" * 60)
    print("Rows:", len(data))
    print("Active:", int(data["label"].sum()))
    print("Decoy:", int((data["label"] == 0).sum()))
    print("Scaffold groups:", data["bootstrap_group"].nunique())
    print("Fold counts:")
    print(data.groupby(["fold", "label"]).size().to_string())

    metric_rows = []
    prediction_rows = []
    bootstrap_rows = []

    for name, candidate in candidates.items():
        features = BASE_FEATURES + [candidate]
        fold_scores = {}

        for test_fold, train_fold in [(3, 4), (4, 3)]:
            train = data.loc[data["fold"] == train_fold].copy()
            test = data.loc[data["fold"] == test_fold].copy()

            scores = fit_predict(train, test, features)
            fold_scores[test_fold] = scores

            prediction_rows.append(pd.DataFrame({
                "compound_id": test["compound_id"].to_numpy(),
                "label": test["label"].to_numpy(),
                "fold": test_fold,
                "model": name,
                "score": scores,
            }))

        candidate_scores = np.empty(len(data), dtype=float)
        for fold in [3, 4]:
            mask = data["fold"].to_numpy() == fold
            candidate_scores[mask] = fold_scores[fold]

        baseline_scores = pd.Series(index=data.index, dtype=float)

        for test_fold, train_fold in [(3, 4), (4, 3)]:
            train = data.loc[data["fold"] == train_fold].copy()
            test = data.loc[data["fold"] == test_fold].copy()
            baseline_scores.loc[test.index] = fit_predict(
                train, test, BASE_FEATURES
            )

        baseline_scores = baseline_scores.to_numpy()

        for cohort, subset in [
            ("pooled", data),
            ("fold_3", data.loc[data["fold"] == 3]),
            ("fold_4", data.loc[data["fold"] == 4]),
        ]:
            indices = subset.index.to_numpy()
            baseline_metric = calculate_metrics(
                subset["label"], baseline_scores[indices]
            )
            candidate_metric = calculate_metrics(
                subset["label"], candidate_scores[indices]
            )

            metric_rows.append({
                "model": name,
                "cohort": cohort,
                "n": len(subset),
                "active": int(subset["label"].sum()),
                **candidate_metric,
                "baseline_auc": baseline_metric["roc_auc"],
                "baseline_ap": baseline_metric["average_precision"],
            })

        bootstrap = scaffold_bootstrap(
            data,
            baseline_scores,
            candidate_scores,
        )
        bootstrap["model"] = name
        bootstrap_rows.append(bootstrap)

        print(
            name,
            "pooled AUC:",
            round(calculate_metrics(data["label"], candidate_scores)["roc_auc"], 6),
            "AP:",
            round(calculate_metrics(data["label"], candidate_scores)["average_precision"], 6),
        )

    metrics = pd.DataFrame(metric_rows)
    bootstraps = pd.concat(bootstrap_rows, ignore_index=True)

    summaries = [
        summarize_bootstrap(bootstraps.loc[
            bootstraps["model"] == name
        ], name)
        for name in candidates
    ]

    metrics.to_csv(OUT_METRICS, index=False)
    bootstraps.to_csv(OUT_BOOTSTRAP, index=False)
    pd.concat(prediction_rows, ignore_index=True).to_csv(
        REPORTS / "G_aromatic_offset_alternative_predictions.csv",
        index=False,
    )

    summary_lines = [
        "ALTERNATIVE AROMATIC OFFSET AGGREGATION AUDIT",
        "=" * 60,
        f"Rows: {len(data)}",
        f"Active: {int(data['label'].sum())}",
        f"Decoy: {int((data['label'] == 0).sum())}",
        f"Scaffold groups: {data['bootstrap_group'].nunique()}",
        "",
        "METRICS",
        metrics.to_string(index=False),
        "",
        "PAIRED SCAFFOLD BOOTSTRAP DELTAS VS REBUILT MODEL G",
        pd.DataFrame(summaries).to_string(index=False),
        "",
        "All results are exploratory and restricted to the common complete-case cohort.",
        "Cycle descriptors are aggregated within interaction groups, then compounds.",
        "No folds 0-2 were used.",
    ]

    OUT_SUMMARY.write_text("\n".join(summary_lines), encoding="utf-8")
    print("\nWrote:")
    print(OUT_GROUP)
    print(OUT_COMPOUND)
    print(OUT_METRICS)
    print(OUT_BOOTSTRAP)
    print(OUT_SUMMARY)


if __name__ == "__main__":
    main()
