
#!/usr/bin/env python
"""
Systematic pharmacophore combination experiment for KCNQ2 opener ranking.

BASELINE
--------
Model G:
similarity
vina_score
pore_favorable
vsd_favorable
ser303_feature
multipose_fraction

PHARMACOPHORE FEATURES
---------------------
S303 = s303_hb
L299 = l299_hb
W236 = w236_hb
F305 = f305_hb

EXPERIMENTS
-----------
Test every non-empty combination of the four pharmacophore features:

1. Four individual features
2. Six pairs
3. Four triples
4. All four features

Total: 15 candidate models.

VALIDATION
----------
- Use folds 3 and 4 only.
- Train fold 4 -> test fold 3.
- Train fold 3 -> test fold 4.
- Scaffold-grouped inner cross-validation.
- Identical complete-case compounds for every model.
- Compare against existing G and J predictions.
- Scaffold-cluster paired bootstrap comparisons.

The G/J prediction scores are comparison baselines only.
They are never used as model input features.
"""

from pathlib import Path
from itertools import combinations
import warnings

import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
)
from sklearn.model_selection import (
    StratifiedGroupKFold,
    GridSearchCV,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


# ============================================================
# PATHS AND SETTINGS
# ============================================================

ROOT = Path(__file__).resolve().parent

DATA = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"

PREDICTIONS = (
    REPORTS / "pharmacophore_IJ_complete_case_predictions.csv"
)

BENCHMARK = DATA / "kv7_benchmark_compounds.csv"
DECOYS = DATA / "kv7_decoys.csv"

SEED = 2026
N_BOOT = 1000

C_VALUES = [
    0.01,
    0.03,
    0.1,
    0.3,
    1.0,
    3.0,
    10.0,
]


# ============================================================
# MODEL G BASELINE FEATURES
# ============================================================

G_FEATURES = [
    "similarity",
    "vina_score",
    "pore_favorable",
    "vsd_favorable",
    "ser303_feature",
    "multipose_fraction",
]


# ============================================================
# PHARMACOPHORE FEATURE DEFINITIONS
# ============================================================

PHARMACOPHORE_FEATURES = {
    "S303": "s303_hb",
    "L299": "l299_hb",
    "W236": "w236_hb",
    "F305": "f305_hb",
}


# ============================================================
# GENERATE ALL NON-EMPTY COMBINATIONS
# ============================================================

def generate_model_definitions():

    definitions = {}

    names = list(PHARMACOPHORE_FEATURES.keys())

    for n_features in range(1, len(names) + 1):

        for combo in combinations(names, n_features):

            model_name = "G_plus_" + "_".join(combo)

            pharmacophore_columns = [
                PHARMACOPHORE_FEATURES[name]
                for name in combo
            ]

            definitions[model_name] = (
                G_FEATURES + pharmacophore_columns
            )

    return definitions


MODEL_DEFINITIONS = generate_model_definitions()


# ============================================================
# OUTPUT FILES
# ============================================================

OUT_PREDICTIONS = (
    REPORTS / "pharmacophore_combinations_predictions.csv"
)

OUT_METRICS = (
    REPORTS / "pharmacophore_combinations_metrics.csv"
)

OUT_BOOTSTRAP = (
    REPORTS / "pharmacophore_combinations_scaffold_bootstrap.csv"
)

OUT_FEATURES = (
    REPORTS / "pharmacophore_combinations_feature_sets.csv"
)


# ============================================================
# METRICS
# ============================================================

def ef_at_fraction(y, score, fraction):

    y = np.asarray(y)
    score = np.asarray(score)

    n = len(y)
    k = max(1, int(np.ceil(n * fraction)))

    order = np.argsort(-score)[:k]

    prevalence = np.mean(y)

    if prevalence == 0:
        return np.nan

    hit_rate = np.mean(y[order])

    return float(hit_rate / prevalence)


def calculate_metrics(y, score):

    return {
        "roc_auc": roc_auc_score(y, score),
        "pr_auc": average_precision_score(y, score),
        "ef1_percent": ef_at_fraction(y, score, 0.01),
        "ef5_percent": ef_at_fraction(y, score, 0.05),
    }


# ============================================================
# LOAD DATA AND BUILD SCAFFOLD GROUPS
# ============================================================

def load_data():

    for path in [PREDICTIONS, BENCHMARK, DECOYS]:

        if not path.exists():
            raise FileNotFoundError(path)

    pred = pd.read_csv(PREDICTIONS)
    bench = pd.read_csv(BENCHMARK)
    decoys = pd.read_csv(DECOYS)

    required_pred = {
        "compound_id",
        "kind",
        "fold",
        "label",
        *G_FEATURES,
        *PHARMACOPHORE_FEATURES.values(),
        "G_D_plus_VSD",
        "J_G_plus_four_HB_frequencies",
    }

    missing = required_pred - set(pred.columns)

    if missing:
        raise ValueError(
            f"Prediction file missing columns: {sorted(missing)}"
        )

    required_bench = {
        "inchikey",
        "fold",
        "murcko_scaffold",
    }

    missing = required_bench - set(bench.columns)

    if missing:
        raise ValueError(
            f"Benchmark file missing columns: {sorted(missing)}"
        )

    required_decoys = {
        "decoy_id",
        "decoy_for",
        "fold",
    }

    missing = required_decoys - set(decoys.columns)

    if missing:
        raise ValueError(
            f"Decoy file missing columns: {sorted(missing)}"
        )

    if pred["compound_id"].duplicated().any():
        raise ValueError("Duplicate compound IDs in predictions.")

    if bench["inchikey"].duplicated().any():
        raise ValueError("Duplicate benchmark InChIKeys.")

    if decoys["decoy_id"].duplicated().any():
        raise ValueError("Duplicate decoy IDs.")

    scaffold_map = (
        bench.set_index("inchikey")["murcko_scaffold"].to_dict()
    )

    parent_map = (
        decoys.set_index("decoy_id")["decoy_for"].to_dict()
    )

    decoy_fold_map = (
        decoys.set_index("decoy_id")["fold"].to_dict()
    )

    benchmark_fold_map = (
        bench.set_index("inchikey")["fold"].to_dict()
    )

    groups = []
    metadata_folds = []

    for row in pred.itertuples():

        compound_id = str(row.compound_id)
        kind = str(row.kind).lower()

        if kind == "active":

            parent = compound_id

            if parent not in scaffold_map:
                raise ValueError(
                    f"Active compound not found in benchmark: {parent}"
                )

            metadata_fold = benchmark_fold_map[parent]

        elif kind == "decoy":

            if compound_id not in parent_map:
                raise ValueError(
                    f"Decoy has no parent mapping: {compound_id}"
                )

            parent = parent_map[compound_id]

            if parent not in scaffold_map:
                raise ValueError(
                    f"Decoy parent not found in benchmark: {parent}"
                )

            metadata_fold = decoy_fold_map[compound_id]

        else:

            raise ValueError(
                f"Unexpected compound kind: {kind}"
            )

        scaffold = scaffold_map[parent]

        if pd.isna(scaffold) or not str(scaffold).strip():

            group = f"ACYCLIC:{parent}"

        else:

            group = f"SCAFFOLD:{str(scaffold)}"

        groups.append(group)
        metadata_folds.append(int(metadata_fold))

    pred = pred.copy()

    pred["scaffold_group"] = groups
    pred["metadata_fold"] = metadata_folds

    if not np.array_equal(
        pred["fold"].astype(int).to_numpy(),
        pred["metadata_fold"].to_numpy(),
    ):

        raise ValueError(
            "Prediction folds do not match benchmark/decoy folds."
        )

    # Restrict evaluation to folds 3 and 4.
    pred = pred.loc[
        pred["fold"].isin([3, 4])
    ].copy()

    pred["label"] = pd.to_numeric(
        pred["label"],
        errors="raise",
    ).astype(int)

    if not set(pred["label"].unique()).issubset({0, 1}):
        raise ValueError("Labels must be binary 0/1.")

    if pred["label"].nunique() != 2:
        raise ValueError("Both label classes must be present.")

    groups3 = set(
        pred.loc[pred["fold"] == 3, "scaffold_group"]
    )

    groups4 = set(
        pred.loc[pred["fold"] == 4, "scaffold_group"]
    )

    shared = groups3 & groups4

    if shared:
        raise ValueError(
            f"Scaffolds shared between folds 3 and 4: {len(shared)}"
        )

    print("\nDATA AUDIT")
    print("Compounds:", len(pred))
    print("Active compounds:", int(pred["label"].sum()))
    print("Decoys:", int((pred["label"] == 0).sum()))
    print("Fold 3:", int((pred["fold"] == 3).sum()))
    print("Fold 4:", int((pred["fold"] == 4).sum()))
    print("Scaffold groups:", pred["scaffold_group"].nunique())
    print("Shared scaffolds between folds:", len(shared))

    return pred


# ============================================================
# FEATURE PREPARATION
# ============================================================

def prepare_features(data):

    data = data.copy()

    numeric_columns = list(dict.fromkeys(
        G_FEATURES
        + list(PHARMACOPHORE_FEATURES.values())
        + [
            "G_D_plus_VSD",
            "J_G_plus_four_HB_frequencies",
        ]
    ))

    for col in numeric_columns:

        data[col] = pd.to_numeric(
            data[col],
            errors="coerce",
        )

        if data[col].isna().any():

            raise ValueError(
                f"Missing or non-numeric values in {col}"
            )

    if not np.isfinite(
        data[numeric_columns].to_numpy(dtype=float)
    ).all():

        raise ValueError(
            "Non-finite values found in model features."
        )

    # Check that pharmacophore frequencies are fractions.
    for col in PHARMACOPHORE_FEATURES.values():

        if (
            (data[col] < 0).any()
            or (data[col] > 1).any()
        ):

            raise ValueError(
                f"{col} contains values outside the 0-1 range."
            )

    return data


# ============================================================
# SCAFFOLD-GROUPED MODEL FITTING
# ============================================================

def fit_model_with_features(train, test, features):

    splitter = StratifiedGroupKFold(
        n_splits=4,
        shuffle=True,
        random_state=SEED,
    )

    splits = []

    for train_idx, valid_idx in splitter.split(
        train[features],
        train["label"],
        groups=train["scaffold_group"],
    ):

        y_train = train.iloc[train_idx]["label"]
        y_valid = train.iloc[valid_idx]["label"]

        if (
            y_train.nunique() == 2
            and y_valid.nunique() == 2
        ):

            splits.append((train_idx, valid_idx))

    if len(splits) < 2:

        raise ValueError(
            "Insufficient valid scaffold-grouped inner splits."
        )

    pipeline = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            solver="liblinear",
            max_iter=5000,
            random_state=SEED,
        ),
    )

    search = GridSearchCV(
        estimator=pipeline,
        param_grid={
            "logisticregression__C": C_VALUES,
        },
        scoring="roc_auc",
        cv=splits,
        refit=True,
        n_jobs=-1,
    )

    search.fit(
        train[features],
        train["label"].astype(int),
    )

    prediction = search.best_estimator_.predict_proba(
        test[features]
    )[:, 1]

    return (
        prediction,
        search.best_params_,
        search.best_score_,
    )


# ============================================================
# RUN ALL 15 MODELS
# ============================================================

def run_all_models(data):

    all_predictions = []

    model_names = list(MODEL_DEFINITIONS.keys())

    for model_number, model_name in enumerate(
        model_names,
        start=1,
    ):

        features = MODEL_DEFINITIONS[model_name]

        print("\n" + "=" * 70)
        print(
            f"MODEL {model_number}/{len(model_names)}: {model_name}"
        )
        print("=" * 70)

        print("Features:", features)

        fold_predictions = []

        for test_fold in (3, 4):

            train_fold = 7 - test_fold

            train = data.loc[
                data["fold"] == train_fold
            ].copy()

            test = data.loc[
                data["fold"] == test_fold
            ].copy()

            print(
                f"\nTRAIN fold {train_fold} -> TEST fold {test_fold}"
            )

            score, params, inner_auc = fit_model_with_features(
                train,
                test,
                features,
            )

            test = test[
                [
                    "compound_id",
                    "kind",
                    "fold",
                    "label",
                    "scaffold_group",
                ]
            ].copy()

            test[model_name] = score

            fold_predictions.append(test)

            print("Selected parameters:", params)
            print(
                "Inner grouped CV ROC-AUC:",
                round(inner_auc, 4),
            )

        model_result = pd.concat(
            fold_predictions,
            ignore_index=True,
        )

        all_predictions.append(model_result)

    # Build one wide prediction table.
    result = all_predictions[0][
        [
            "compound_id",
            "kind",
            "fold",
            "label",
            "scaffold_group",
        ]
    ].copy()

    for model_result, model_name in zip(
        all_predictions,
        model_names,
    ):

        result[model_name] = (
            model_result[model_name].to_numpy()
        )

    # Attach existing G and J predictions for comparison.
    reference = data[
        [
            "compound_id",
            "fold",
            "G_D_plus_VSD",
            "J_G_plus_four_HB_frequencies",
        ]
    ].copy()

    result = result.merge(
        reference,
        on=["compound_id", "fold"],
        how="left",
        validate="one_to_one",
    )

    if result[
        [
            "G_D_plus_VSD",
            "J_G_plus_four_HB_frequencies",
        ]
    ].isna().any().any():

        raise ValueError(
            "Missing G or J reference predictions."
        )

    result.to_csv(
        OUT_PREDICTIONS,
        index=False,
    )

    return result


# ============================================================
# METRIC EVALUATION
# ============================================================

def evaluate_all_models(result):

    score_columns = {
        "G_D_plus_VSD": "G_D_plus_VSD",
        "J_G_plus_four_HB_frequencies":
            "J_G_plus_four_HB_frequencies",
    }

    for model_name in MODEL_DEFINITIONS:

        score_columns[model_name] = model_name

    rows = []

    for model_name, score_col in score_columns.items():

        for evaluation, subset in [
            ("fold3", result.loc[result["fold"] == 3]),
            ("fold4", result.loc[result["fold"] == 4]),
            ("pooled_oof_3_4", result),
        ]:

            metrics = calculate_metrics(
                subset["label"].to_numpy(),
                subset[score_col].to_numpy(dtype=float),
            )

            rows.append({
                "model": model_name,
                "evaluation": evaluation,
                "n": len(subset),
                "n_active": int(subset["label"].sum()),
                **metrics,
            })

    metrics_df = pd.DataFrame(rows)

    metrics_df.to_csv(
        OUT_METRICS,
        index=False,
    )

    # Print pooled results ranked by ROC-AUC.
    pooled = metrics_df.loc[
        metrics_df["evaluation"] == "pooled_oof_3_4"
    ].copy()

    pooled = pooled.sort_values(
        ["roc_auc", "pr_auc"],
        ascending=False,
    )

    print("\n" + "=" * 70)
    print("POOLED OOF RESULTS -- RANKED BY ROC-AUC")
    print("=" * 70)

    print(
        pooled.to_string(index=False)
    )

    return metrics_df


# ============================================================
# SCAFFOLD-CLUSTER PAIRED BOOTSTRAP
# ============================================================

def scaffold_bootstrap(
    data,
    candidate_col,
    reference_col,
    n_boot=N_BOOT,
):

    rng = np.random.default_rng(SEED)

    groups = data["scaffold_group"].unique()

    y = data["label"].to_numpy()
    candidate = data[candidate_col].to_numpy()
    reference = data[reference_col].to_numpy()

    observed = (
        roc_auc_score(y, candidate)
        -
        roc_auc_score(y, reference)
    )

    grouped_indices = {
        group: np.flatnonzero(
            data["scaffold_group"].to_numpy() == group
        )
        for group in groups
    }

    deltas = []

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

        delta = (
            roc_auc_score(
                y[indices],
                candidate[indices],
            )
            -
            roc_auc_score(
                y[indices],
                reference[indices],
            )
        )

        deltas.append(delta)

    if len(deltas) < 100:

        raise ValueError(
            "Too few valid scaffold bootstrap replicates."
        )

    low, high = np.percentile(
        deltas,
        [2.5, 97.5],
    )

    return {
        "comparison": (
            f"{candidate_col} minus {reference_col}"
        ),
        "delta_roc_auc": float(observed),
        "ci95_low_scaffold_bootstrap": float(low),
        "ci95_high_scaffold_bootstrap": float(high),
        "valid_replicates": len(deltas),
        "resampling_unit": "Murcko scaffold group",
    }


# ============================================================
# BOOTSTRAP ALL CANDIDATES AGAINST G AND J
# ============================================================

def evaluate_bootstrap(result):

    rows = []

    reference_models = [
        "G_D_plus_VSD",
        "J_G_plus_four_HB_frequencies",
    ]

    for candidate in MODEL_DEFINITIONS:

        for reference in reference_models:

            print(
                f"Bootstrap: {candidate} versus {reference}"
            )

            rows.append(
                scaffold_bootstrap(
                    result,
                    candidate,
                    reference,
                )
            )

    bootstrap_df = pd.DataFrame(rows)

    bootstrap_df.to_csv(
        OUT_BOOTSTRAP,
        index=False,
    )

    print("\nSCAFFOLD BOOTSTRAP RESULTS")
    print(
        bootstrap_df.to_string(index=False)
    )

    return bootstrap_df


# ============================================================
# SAVE FEATURE SET MANIFEST
# ============================================================

def save_feature_manifest():

    rows = []

    for model_name, features in MODEL_DEFINITIONS.items():

        pharmacophores = [
            name
            for name, column in PHARMACOPHORE_FEATURES.items()
            if column in features
        ]

        rows.append({
            "model": model_name,
            "number_of_pharmacophores": len(pharmacophores),
            "pharmacophores": "+".join(pharmacophores),
            "features": ";".join(features),
        })

    manifest = pd.DataFrame(rows)

    manifest.to_csv(
        OUT_FEATURES,
        index=False,
    )

    print("\nFEATURE SETS TESTED")
    print(manifest.to_string(index=False))


# ============================================================
# MAIN
# ============================================================

def main():

    REPORTS.mkdir(
        parents=True,
        exist_ok=True,
    )

    warnings.filterwarnings(
        "ignore",
        category=FutureWarning,
        module="sklearn",
    )

    print("=" * 70)
    print("KCNQ2 PHARMACOPHORE COMBINATION EXPERIMENT")
    print("=" * 70)

    print(
        "\nNumber of candidate pharmacophore models:",
        len(MODEL_DEFINITIONS),
    )

    data = prepare_features(
        load_data()
    )

    save_feature_manifest()

    predictions = run_all_models(data)

    metrics = evaluate_all_models(
        predictions
    )

    bootstrap = evaluate_bootstrap(
        predictions
    )

    print("\n" + "=" * 70)
    print("EXPERIMENT COMPLETED")
    print("=" * 70)

    print("\nOutput files:")
    print(OUT_PREDICTIONS)
    print(OUT_METRICS)
    print(OUT_BOOTSTRAP)
    print(OUT_FEATURES)

    print(
        "\nInterpretation:"
        "\n- Compare individual pharmacophores against G."
        "\n- Compare pairs against their individual components."
        "\n- Compare triples against the best pairs."
        "\n- Compare all four against the best smaller combination."
        "\n- Use scaffold-bootstrap intervals to assess uncertainty."
    )

    print(
        "\nThese results remain development validation "
        "on folds 3 and 4, not independent external validation."
    )


if __name__ == "__main__":
    main()
