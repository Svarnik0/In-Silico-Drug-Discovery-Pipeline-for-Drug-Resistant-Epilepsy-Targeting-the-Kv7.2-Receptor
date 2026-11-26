#!/usr/bin/env python
"""
Compare the existing pore models A-D with VSD-augmented models E-G.

Expected inputs (run from the project root):
  reports/model_comparison_ABCD.csv
  docking/results/vsd_7CR1_scores.csv

Models A-D are retained exactly as stored in the existing report.
Models E-G are generated as out-of-fold logistic-regression predictions:
  E = similarity + VSD docking
  F = similarity + pore docking + VSD docking
  G = similarity + pore docking + SER303 + multi-pose + VSD docking

Only development folds 3 and 4 are used. Each fold is predicted by a model
trained on the other development fold. Folds 0-2 are never loaded or used.

Important:
- This script expects the VSD benchmark to have completed for the same
  compounds in folds 3 and 4.
- Docking scores are converted to favorable-score features as -vina_score,
  so more favorable (more negative) Vina energies correspond to larger values.
- A-D scores are not refit. New E-G models use standardized features and
  unweighted logistic regression. This makes the new model definitions
  explicit, but is not guaranteed to reproduce the original A-D fitting code.
- Bootstrap intervals below resample compounds stratified by label, not
  scaffolds. They are exploratory and should not be described as
  scaffold-bootstrap confidence intervals.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


ROOT = next(p for p in Path(__file__).resolve().parents if (p / "scripts" / "common.py").exists())
ABCD_PATH = ROOT / "reports" / "model_comparison_ABCD.csv"
VSD_PATH = ROOT / "docking" / "results" / "vsd_7CR1_scores.csv"
OUT_DIR = ROOT / "reports"

BASE_REQUIRED = {
    "compound_id", "kind", "fold", "label", "similarity",
    "vina_score", "ser303_feature", "multipose_fraction",
    "A_similarity", "B_similarity_vina",
    "C_similarity_vina_SER303", "D_similarity_vina_multipose",
}
VSD_REQUIRED = {"compound_id", "fold", "vina_score", "status"}

MODEL_COLS = {
    "A_similarity": "A_similarity",
    "B_similarity_vina": "B_similarity_vina",
    "C_similarity_vina_SER303": "C_similarity_vina_SER303",
    "D_similarity_vina_multipose": "D_similarity_vina_multipose",
}
NEW_FEATURES = {
    "E_similarity_VSD": ["similarity", "vsd_favorable"],
    "F_similarity_pore_VSD": [
        "similarity", "pore_favorable", "vsd_favorable"
    ],
    "G_D_plus_VSD": [
        "similarity", "pore_favorable", "ser303_feature",
        "multipose_fraction", "vsd_favorable"
    ],
}


def require_columns(df: pd.DataFrame, required: set[str], filename: Path) -> None:
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(
            f"{filename} is missing required columns: {missing}\n"
            f"Available columns: {df.columns.tolist()}"
        )


def ef_at_fraction(y: np.ndarray, score: np.ndarray, fraction: float) -> float:
    """Enrichment factor among the highest-scoring fraction of compounds."""
    n = len(y)
    k = max(1, int(np.ceil(n * fraction)))
    order = np.argsort(-score)[:k]
    prevalence = float(np.mean(y))
    if prevalence == 0:
        return float("nan")
    hit_rate = float(np.mean(y[order]))
    return hit_rate / prevalence


def metrics(y: np.ndarray, score: np.ndarray) -> dict[str, float]:
    if len(np.unique(y)) != 2:
        return {
            "roc_auc": float("nan"),
            "pr_auc": float("nan"),
            "ef1_percent": float("nan"),
            "ef5_percent": float("nan"),
        }
    return {
        "roc_auc": float(roc_auc_score(y, score)),
        "pr_auc": float(average_precision_score(y, score)),
        "ef1_percent": ef_at_fraction(y, score, 0.01),
        "ef5_percent": ef_at_fraction(y, score, 0.05),
    }


def fit_oof_for_two_folds(
    data: pd.DataFrame, model_name: str, features: list[str]
) -> pd.Series:
    """Train on one development fold and predict the other, then reverse."""
    predictions = pd.Series(index=data.index, dtype=float)
    for test_fold in (3, 4):
        train = data.loc[data["fold"] != test_fold]
        test = data.loc[data["fold"] == test_fold]

        if train.empty or test.empty:
            raise ValueError(
                f"{model_name}: cannot create OOF predictions for fold "
                f"{test_fold}; both folds 3 and 4 must be present."
            )
        if train["label"].nunique() != 2:
            raise ValueError(
                f"{model_name}: training fold(s) for test fold {test_fold} "
                "do not contain both classes."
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
        predictions.loc[test.index] = model.predict_proba(x_test)[:, 1]

    return predictions


def stratified_auc_bootstrap(
    y: np.ndarray,
    score_a: np.ndarray,
    score_b: np.ndarray,
    n_boot: int,
    seed: int,
) -> tuple[float, float, float]:
    """
    Paired, label-stratified compound bootstrap for AUC(score_b)-AUC(score_a).
    This is NOT scaffold-cluster bootstrap.
    """
    rng = np.random.default_rng(seed)
    pos = np.flatnonzero(y == 1)
    neg = np.flatnonzero(y == 0)
    if len(pos) == 0 or len(neg) == 0:
        return float("nan"), float("nan"), float("nan")

    observed = roc_auc_score(y, score_b) - roc_auc_score(y, score_a)
    deltas = []
    for _ in range(n_boot):
        sample = np.concatenate([
            rng.choice(pos, size=len(pos), replace=True),
            rng.choice(neg, size=len(neg), replace=True),
        ])
        deltas.append(
            roc_auc_score(y[sample], score_b[sample])
            - roc_auc_score(y[sample], score_a[sample])
        )
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    return float(observed), float(lo), float(hi)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Compare pore models A-D with VSD-augmented models E-G."
    )
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    if not ABCD_PATH.exists():
        raise FileNotFoundError(f"Cannot find {ABCD_PATH}")
    if not VSD_PATH.exists():
        raise FileNotFoundError(
            f"Cannot find {VSD_PATH}\n"
            "Run the VSD benchmark first:\n"
            "python scripts\\dock_benchmark.py --site vsd_7CR1 "
            "--folds 3 4 --kinds active decoy --exhaustiveness 8"
        )

    abcd = pd.read_csv(ABCD_PATH)
    vsd = pd.read_csv(VSD_PATH)
    require_columns(abcd, BASE_REQUIRED, ABCD_PATH)
    require_columns(vsd, VSD_REQUIRED, VSD_PATH)

    # Keep only the development folds. Test folds 0-2 are not accessed.
    abcd = abcd.loc[abcd["fold"].isin([3, 4])].copy()
    vsd = vsd.loc[vsd["fold"].isin([3, 4])].copy()

    if abcd.empty:
        raise ValueError("No rows for folds 3 and 4 in the A-D report.")
    if abcd["compound_id"].duplicated().any():
        dupes = abcd.loc[abcd["compound_id"].duplicated(), "compound_id"].head()
        raise ValueError(f"Duplicate compound_id values in A-D report: {dupes.tolist()}")
    if vsd["compound_id"].duplicated().any():
        dupes = vsd.loc[vsd["compound_id"].duplicated(), "compound_id"].head()
        raise ValueError(f"Duplicate compound_id values in VSD scores: {dupes.tolist()}")

    # Use successful VSD docking records only; reject missing or failed rows.
    vsd_ok = vsd.loc[vsd["status"].astype(str).str.lower().eq("ok")].copy()
    if vsd_ok.empty:
        raise ValueError("The VSD score file has no rows with status='ok'.")
    vsd_ok["vsd_favorable"] = -pd.to_numeric(
        vsd_ok["vina_score"], errors="coerce"
    )
    if vsd_ok["vsd_favorable"].isna().any():
        raise ValueError("VSD file contains non-numeric vina_score values.")

    # Exact compound and fold match is required; no silent partial evaluation.
    merged = abcd.merge(
        vsd_ok[["compound_id", "fold", "vsd_favorable"]],
        on="compound_id",
        how="left",
        suffixes=("", "_vsd"),
        validate="one_to_one",
        indicator=True,
    )
    missing = merged.loc[merged["_merge"] != "both", "compound_id"].tolist()
    if missing:
        raise ValueError(
            f"{len(missing)} A-D compounds have no successful VSD score. "
            f"Examples: {missing[:10]}. Complete/resume the VSD benchmark; "
            "do not evaluate models on a smaller, biased subset."
        )
    if (merged["fold"] != merged["fold_vsd"]).any():
        bad = merged.loc[
            merged["fold"] != merged["fold_vsd"], "compound_id"
        ].head(10).tolist()
        raise ValueError(f"Fold mismatch between pore and VSD data: {bad}")

    merged = merged.drop(columns=["_merge", "fold_vsd"])
    merged["pore_favorable"] = -pd.to_numeric(
        merged["vina_score"], errors="coerce"
    )
    numeric_cols = [
        "label", "similarity", "pore_favorable", "ser303_feature",
        "multipose_fraction", "vsd_favorable",
    ]
    for col in numeric_cols:
        merged[col] = pd.to_numeric(merged[col], errors="coerce")
    if merged[numeric_cols].isna().any().any():
        bad_cols = merged[numeric_cols].columns[
            merged[numeric_cols].isna().any()
        ].tolist()
        raise ValueError(f"Missing/non-numeric model inputs in columns: {bad_cols}")

    merged["label"] = merged["label"].astype(int)
    if not set(merged["label"].unique()).issubset({0, 1}):
        raise ValueError("Labels must be binary 0/1.")
    if set(merged["fold"].unique()) != {3, 4}:
        raise ValueError(
            f"Expected both folds 3 and 4; found {sorted(merged['fold'].unique())}"
        )

    # New models are strictly out-of-fold between folds 3 and 4.
    for model_name, features in NEW_FEATURES.items():
        merged[model_name] = fit_oof_for_two_folds(
            merged, model_name, features
        )

    score_columns = dict(MODEL_COLS)
    score_columns.update({name: name for name in NEW_FEATURES})

    # Compound-level predictions, with all A-D scores preserved as-is.
    prediction_cols = [
        "compound_id", "kind", "fold", "label",
        "similarity", "vina_score", "vsd_favorable",
        "ser303_feature", "multipose_fraction",
    ] + list(score_columns.values())
    predictions_path = OUT_DIR / "model_comparison_ABCDG_VSD_predictions.csv"
    merged[prediction_cols].to_csv(predictions_path, index=False)

    metric_rows = []
    for model_name, score_col in score_columns.items():
        for fold_label, subset in [
            ("fold3", merged.loc[merged["fold"] == 3]),
            ("fold4", merged.loc[merged["fold"] == 4]),
            ("pooled_oof_3_4", merged),
        ]:
            m = metrics(
                subset["label"].to_numpy(dtype=int),
                subset[score_col].to_numpy(dtype=float),
            )
            metric_rows.append({
                "model": model_name,
                "evaluation": fold_label,
                "n": len(subset),
                "n_active": int(subset["label"].sum()),
                **m,
            })

    metrics_df = pd.DataFrame(metric_rows)
    metrics_path = OUT_DIR / "model_comparison_ABCDG_VSD_metrics.csv"
    metrics_df.to_csv(metrics_path, index=False)

    # Paired bootstrap comparisons against existing model D on pooled OOF rows.
    y = merged["label"].to_numpy(dtype=int)
    d_score = merged["D_similarity_vina_multipose"].to_numpy(dtype=float)
    boot_rows = []
    for model_name in NEW_FEATURES:
        candidate = merged[model_name].to_numpy(dtype=float)
        delta, lo, hi = stratified_auc_bootstrap(
            y, d_score, candidate, args.bootstrap, args.seed
        )
        boot_rows.append({
            "comparison": f"{model_name} minus D_similarity_vina_multipose",
            "delta_roc_auc": delta,
            "ci95_low_compound_bootstrap": lo,
            "ci95_high_compound_bootstrap": hi,
            "bootstrap_replicates": args.bootstrap,
            "resampling_unit": "compound (label-stratified; not scaffold-clustered)",
        })
    bootstrap_df = pd.DataFrame(boot_rows)
    bootstrap_path = OUT_DIR / "model_comparison_ABCDG_VSD_bootstrap.csv"
    bootstrap_df.to_csv(bootstrap_path, index=False)

    print("\nVSD model comparison complete.")
    print(f"Matched compounds: {len(merged)}")
    print(f"Actives: {int(merged['label'].sum())}")
    print(f"Decoys: {int((merged['label'] == 0).sum())}")
    print("Folds evaluated: 3 and 4 only")
    print("\nMetrics:")
    print(metrics_df.to_string(index=False))
    print("\nPaired bootstrap deltas versus model D:")
    print(bootstrap_df.to_string(index=False))
    print("\nCreated:")
    print(predictions_path)
    print(metrics_path)
    print(bootstrap_path)
    print("\nExisting A-D report files were not modified.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
