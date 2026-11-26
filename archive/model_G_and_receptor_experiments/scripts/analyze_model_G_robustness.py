
from pathlib import Path

import numpy as np
import pandas as pd

from scipy.optimize import minimize
from scipy.special import expit

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    log_loss,
)


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"

INPUT = REPORTS / "model_G_class_weight_predictions.csv"

SEED = 2026
N_BOOT = 2000

SCORE = "G_unweighted"

OUT_BOOT = REPORTS / "G_scaffold_bootstrap_stability.csv"
OUT_LOSO = REPORTS / "G_leave_one_scaffold_out.csv"
OUT_CAL = REPORTS / "G_calibration_metrics.csv"
OUT_RELIABILITY = REPORTS / "G_calibration_reliability.csv"
OUT_CONCENTRATION = REPORTS / "G_top_rank_scaffold_concentration.csv"
OUT_TOP_SCAFFOLDS = REPORTS / "G_top_rank_scaffold_details.csv"


# ============================================================
# GENERAL METRICS
# ============================================================

def ranking_metrics(y, scores):

    y = np.asarray(y, dtype=int)
    scores = np.asarray(scores, dtype=float)

    if len(np.unique(y)) != 2:
        return {
            "roc_auc": np.nan,
            "pr_auc": np.nan,
        }

    return {
        "roc_auc": float(roc_auc_score(y, scores)),
        "pr_auc": float(average_precision_score(y, scores)),
    }


# ============================================================
# 1. SCAFFOLD-LEVEL RANKING STABILITY
# ============================================================

def scaffold_bootstrap(data):

    rng = np.random.default_rng(SEED)

    groups = data["scaffold_group"].unique()

    y = data["label"].to_numpy(dtype=int)
    scores = data[SCORE].to_numpy(dtype=float)

    grouped_indices = {
        group: np.flatnonzero(
            data["scaffold_group"].to_numpy() == group
        )
        for group in groups
    }

    auc_values = []
    pr_values = []

    for _ in range(N_BOOT):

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

        metrics = ranking_metrics(
            y[indices],
            scores[indices],
        )

        auc_values.append(metrics["roc_auc"])
        pr_values.append(metrics["pr_auc"])

    if len(auc_values) < 100:
        raise ValueError("Too few valid scaffold bootstrap replicates.")

    full = ranking_metrics(y, scores)

    auc_low, auc_high = np.percentile(
        auc_values, [2.5, 97.5]
    )

    pr_low, pr_high = np.percentile(
        pr_values, [2.5, 97.5]
    )

    return {
        "evaluation": "pooled_oof_3_4",
        "n_compounds": len(data),
        "n_scaffold_groups": len(groups),
        "roc_auc": full["roc_auc"],
        "roc_auc_ci95_low": float(auc_low),
        "roc_auc_ci95_high": float(auc_high),
        "pr_auc": full["pr_auc"],
        "pr_auc_ci95_low": float(pr_low),
        "pr_auc_ci95_high": float(pr_high),
        "valid_replicates": len(auc_values),
        "resampling_unit": "Murcko scaffold group",
    }


def leave_one_scaffold_out(data):

    y = data["label"].to_numpy(dtype=int)
    scores = data[SCORE].to_numpy(dtype=float)

    baseline = ranking_metrics(y, scores)

    rows = []

    for group in sorted(data["scaffold_group"].unique()):

        subset = data.loc[
            data["scaffold_group"] != group
        ]

        metrics = ranking_metrics(
            subset["label"],
            subset[SCORE],
        )

        rows.append({
            "removed_scaffold": group,
            "removed_compounds": int(
                (data["scaffold_group"] == group).sum()
            ),
            "removed_actives": int(
                data.loc[
                    data["scaffold_group"] == group,
                    "label"
                ].sum()
            ),
            "roc_auc_without_scaffold": metrics["roc_auc"],
            "delta_roc_auc_vs_full": (
                metrics["roc_auc"] - baseline["roc_auc"]
            ),
            "pr_auc_without_scaffold": metrics["pr_auc"],
            "delta_pr_auc_vs_full": (
                metrics["pr_auc"] - baseline["pr_auc"]
            ),
        })

    return pd.DataFrame(rows).sort_values(
        "delta_roc_auc_vs_full"
    )


# ============================================================
# 2. PROBABILITY CALIBRATION
# ============================================================

def calibration_intercept_slope(y, probabilities):

    y = np.asarray(y, dtype=float)
    p = np.asarray(probabilities, dtype=float)

    eps = 1e-8
    p = np.clip(p, eps, 1 - eps)

    logits = np.log(p / (1 - p))

    # Logistic calibration:
    # logit(observed probability) = intercept + slope * logit(prediction)

    def objective(params):

        intercept, slope = params
        z = intercept + slope * logits

        loss = np.sum(
            np.logaddexp(0, z) - y * z
        )

        return loss

    result = minimize(
        objective,
        x0=np.array([0.0, 1.0]),
        method="BFGS",
    )

    if not result.success and not np.isfinite(result.fun):
        return np.nan, np.nan

    return (
        float(result.x[0]),
        float(result.x[1]),
    )


def calibration_metrics(data, evaluation):

    y = data["label"].to_numpy(dtype=int)
    p = data[SCORE].to_numpy(dtype=float)

    intercept, slope = calibration_intercept_slope(y, p)

    prevalence = float(np.mean(y))
    mean_prediction = float(np.mean(p))

    return {
        "evaluation": evaluation,
        "n": len(data),
        "n_active": int(y.sum()),
        "observed_prevalence": prevalence,
        "mean_predicted_probability": mean_prediction,
        "brier_score": float(brier_score_loss(y, p)),
        "log_loss": float(log_loss(y, p, labels=[0, 1])),
        "calibration_intercept": intercept,
        "calibration_slope": slope,
    }


def reliability_table(data, evaluation, n_bins=10):

    temp = data[["label", SCORE]].copy()

    temp["probability_bin"] = pd.qcut(
        temp[SCORE],
        q=n_bins,
        duplicates="drop",
    )

    result = (
        temp.groupby(
            "probability_bin",
            observed=True,
        )
        .agg(
            n=("label", "size"),
            active_count=("label", "sum"),
            mean_predicted_probability=(SCORE, "mean"),
            observed_active_fraction=("label", "mean"),
            minimum_score=(SCORE, "min"),
            maximum_score=(SCORE, "max"),
        )
        .reset_index()
    )

    result["evaluation"] = evaluation

    return result


# ============================================================
# 3. TOP-RANKED SCAFFOLD CONCENTRATION
# ============================================================

def scaffold_concentration(data):

    ranked = data.sort_values(
        [SCORE, "compound_id"],
        ascending=[False, True],
        kind="mergesort",
    ).copy()

    total_scaffolds = ranked["scaffold_group"].nunique()
    total_compounds = len(ranked)

    concentration_rows = []
    detail_rows = []

    for fraction in (0.01, 0.05, 0.10):

        n_top = max(
            1,
            int(np.ceil(total_compounds * fraction)),
        )

        top = ranked.head(n_top)

        counts = (
            top["scaffold_group"]
            .value_counts()
        )

        shares = counts / n_top

        hhi = float(np.sum(shares ** 2))
        effective_scaffolds = (
            1.0 / hhi if hhi > 0 else np.nan
        )

        top3_share = float(
            shares.head(3).sum()
        )

        top1_share = float(
            shares.iloc[0]
        )

        concentration_rows.append({
            "top_fraction": fraction,
            "top_compound_count": n_top,
            "active_count": int(top["label"].sum()),
            "distinct_scaffolds": int(counts.size),
            "total_dataset_scaffolds": total_scaffolds,
            "largest_scaffold_compound_count": int(counts.iloc[0]),
            "largest_scaffold_share": top1_share,
            "top3_scaffold_share": top3_share,
            "scaffold_hhi": hhi,
            "effective_scaffold_count": effective_scaffolds,
        })

        for rank, (group, count) in enumerate(
            counts.items(),
            start=1,
        ):

            group_top = top.loc[
                top["scaffold_group"] == group
            ]

            detail_rows.append({
                "top_fraction": fraction,
                "scaffold_rank": rank,
                "scaffold_group": group,
                "compound_count": int(count),
                "share_of_top_list": float(count / n_top),
                "active_count": int(group_top["label"].sum()),
                "mean_model_score": float(
                    group_top[SCORE].mean()
                ),
                "highest_model_score": float(
                    group_top[SCORE].max()
                ),
            })

    return (
        pd.DataFrame(concentration_rows),
        pd.DataFrame(detail_rows),
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("Loading:", INPUT)

    data = pd.read_csv(INPUT)

    required = [
        "compound_id",
        "label",
        "fold",
        "scaffold_group",
        SCORE,
    ]

    missing = [
        col for col in required
        if col not in data.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    data = data.loc[
        data["fold"].isin([3, 4])
    ].copy()

    data = data.dropna(
        subset=required
    ).copy()

    data["label"] = data["label"].astype(int)
    data["fold"] = data["fold"].astype(int)

    if data["compound_id"].duplicated().any():
        raise ValueError("Duplicate compound_id values found.")

    if data["scaffold_group"].nunique() != 43:
        print(
            "WARNING: scaffold count differs from expected 43:",
            data["scaffold_group"].nunique(),
        )

    print("\nDATASET")
    print("Compounds:", len(data))
    print("Actives:", int(data["label"].sum()))
    print("Decoys:", int((data["label"] == 0).sum()))
    print("Scaffolds:", data["scaffold_group"].nunique())

    # Verify fold/scaffold separation.
    groups3 = set(
        data.loc[data["fold"] == 3, "scaffold_group"]
    )

    groups4 = set(
        data.loc[data["fold"] == 4, "scaffold_group"]
    )

    shared = groups3.intersection(groups4)

    if shared:
        raise ValueError(
            f"Scaffold leakage between folds: {len(shared)} groups."
        )

    # 1. Scaffold bootstrap.
    print("\n1. SCAFFOLD BOOTSTRAP")

    bootstrap = pd.DataFrame([
        scaffold_bootstrap(data)
    ])

    bootstrap.to_csv(OUT_BOOT, index=False)
    print(bootstrap.to_string(index=False))

    # Leave-one-scaffold-out influence.
    print("\nLEAVE-ONE-SCAFFOLD-OUT")

    loso = leave_one_scaffold_out(data)
    loso.to_csv(OUT_LOSO, index=False)

    print("Largest negative AUC influence:")
    print(loso.head(5).to_string(index=False))

    print("\nLargest positive AUC influence:")
    print(loso.tail(5).to_string(index=False))

    # 2. Calibration.
    print("\n2. CALIBRATION")

    calibration_rows = []
    reliability_frames = []

    for evaluation, subset in [
        ("pooled_oof_3_4", data),
        ("fold3", data.loc[data["fold"] == 3]),
        ("fold4", data.loc[data["fold"] == 4]),
    ]:

        calibration_rows.append(
            calibration_metrics(subset, evaluation)
        )

        reliability_frames.append(
            reliability_table(subset, evaluation)
        )

    calibration = pd.DataFrame(calibration_rows)
    calibration.to_csv(OUT_CAL, index=False)

    reliability = pd.concat(
        reliability_frames,
        ignore_index=True,
    )

    reliability.to_csv(
        OUT_RELIABILITY,
        index=False,
    )

    print(calibration.to_string(index=False))

    print("\nPOOLED RELIABILITY TABLE")
    print(
        reliability.loc[
            reliability["evaluation"] == "pooled_oof_3_4"
        ].to_string(index=False)
    )

    # 3. Top-ranked scaffold concentration.
    print("\n3. TOP-RANKED SCAFFOLD CONCENTRATION")

    concentration, details = scaffold_concentration(data)

    concentration.to_csv(
        OUT_CONCENTRATION,
        index=False,
    )

    details.to_csv(
        OUT_TOP_SCAFFOLDS,
        index=False,
    )

    print(concentration.to_string(index=False))

    print("\nTOP SCAFFOLDS IN TOP 5%")
    print(
        details.loc[
            details["top_fraction"] == 0.05
        ].head(10).to_string(index=False)
    )

    print("\nSAVED REPORTS")
    for path in [
        OUT_BOOT,
        OUT_LOSO,
        OUT_CAL,
        OUT_RELIABILITY,
        OUT_CONCENTRATION,
        OUT_TOP_SCAFFOLDS,
    ]:
        print(path)


if __name__ == "__main__":
    main()
