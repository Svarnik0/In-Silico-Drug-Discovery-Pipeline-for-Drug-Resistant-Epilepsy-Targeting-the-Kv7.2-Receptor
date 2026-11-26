
#!/usr/bin/env python
"""
Model K + Model L: Scaffold-aware, structure-informed KCNQ2 opener ranking.

MODEL K
-------
Original 13-feature interaction-augmented logistic regression.
Preserved from the existing Model K implementation.

MODEL L
-------
Three pharmacophore-guided extensions of the original Model G
architecture:

L1: G + S303 + L299
L2: G + S303 + L299 + W236
L3: G + S303 + L299 + W236 + F305

All models:
- Use folds 3 and 4 only.
- Train fold 4 -> test fold 3.
- Train fold 3 -> test fold 4.
- Use scaffold-grouped inner cross-validation.
- Use identical complete-case compounds.
- Compare against existing G and J predictions.
- Use scaffold-cluster paired bootstrap comparisons.

K and L do not use G/J predicted probabilities as model inputs.
"""

from pathlib import Path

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
# MODEL K FEATURES -- PRESERVED
# ============================================================

BASE_FEATURES = [
    "similarity",
    "pore_favorable",
    "vsd_favorable",
    "multipose_fraction",
    "w236_hb",
    "s303_hb",
    "l299_hb",
    "f305_hb",
]

INTERACTION_FEATURES = [
    "pharmacophore_count",
    "w236_s303_pair",
    "l299_f305_pair",
    "pore_pharmacophore",
    "multipose_pharmacophore",
]

FEATURES_K = BASE_FEATURES + INTERACTION_FEATURES


# ============================================================
# MODEL L FEATURES
# ============================================================

# Original Model G architecture.
G_FEATURES = [
    "similarity",
    "vina_score",
    "pore_favorable",
    "vsd_favorable",
    "ser303_feature",
    "multipose_fraction",
]

# Pharmacophore-guided Model L variants.
L_FEATURES = {
    "L1_G_plus_S303_L299": G_FEATURES + [
        "s303_hb",
        "l299_hb",
    ],

    "L2_G_plus_S303_L299_W236": G_FEATURES + [
        "s303_hb",
        "l299_hb",
        "w236_hb",
    ],

    "L3_G_plus_all_four_HB": G_FEATURES + [
        "s303_hb",
        "l299_hb",
        "w236_hb",
        "f305_hb",
    ],
}


# ============================================================
# OUTPUT FILES
# ============================================================

OUT_K_PRED = REPORTS / "model_K_predictions.csv"
OUT_K_METRICS = REPORTS / "model_K_metrics.csv"
OUT_K_BOOT = REPORTS / "model_K_scaffold_bootstrap.csv"

OUT_L_PRED = REPORTS / "model_L_predictions.csv"
OUT_L_METRICS = REPORTS / "model_L_metrics.csv"
OUT_L_BOOT = REPORTS / "model_L_scaffold_bootstrap.csv"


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

    if not PREDICTIONS.exists():
        raise FileNotFoundError(PREDICTIONS)

    if not BENCHMARK.exists():
        raise FileNotFoundError(BENCHMARK)

    if not DECOYS.exists():
        raise FileNotFoundError(DECOYS)

    pred = pd.read_csv(PREDICTIONS)
    bench = pd.read_csv(BENCHMARK)
    decoys = pd.read_csv(DECOYS)

    required_pred = {
        "compound_id",
        "kind",
        "fold",
        "label",
        "similarity",
        "vina_score",
        "pore_favorable",
        "vsd_favorable",
        "ser303_feature",
        "multipose_fraction",
        "w236_hb",
        "s303_hb",
        "l299_hb",
        "f305_hb",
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

    # Map benchmark compounds to scaffolds.
    scaffold_map = (
        bench.set_index("inchikey")["murcko_scaffold"].to_dict()
    )

    # Map decoys to their parent compounds.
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

    # Only development folds 3 and 4.
    pred = pred.loc[pred["fold"].isin([3, 4])].copy()

    pred["label"] = pd.to_numeric(
        pred["label"],
        errors="raise",
    ).astype(int)

    if not set(pred["label"].unique()).issubset({0, 1}):
        raise ValueError("Labels must be binary 0/1.")

    if pred["label"].nunique() != 2:
        raise ValueError("Both label classes must be present.")

    # Verify scaffold separation.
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

def add_features(data):

    data = data.copy()

    numeric_columns = set(
        BASE_FEATURES
        + [
            "vina_score",
            "ser303_feature",
            "G_D_plus_VSD",
            "J_G_plus_four_HB_frequencies",
        ]
    )

    for col in numeric_columns:

        data[col] = pd.to_numeric(
            data[col],
            errors="coerce",
        )

        if data[col].isna().any():
            raise ValueError(
                f"Missing or non-numeric values in {col}"
            )

    # Model K pharmacophore count.
    data["pharmacophore_count"] = data[
        ["w236_hb", "s303_hb", "l299_hb", "f305_hb"]
    ].sum(axis=1)

    # Model K interaction terms.
    data["w236_s303_pair"] = (
        data["w236_hb"] * data["s303_hb"]
    )

    data["l299_f305_pair"] = (
        data["l299_hb"] * data["f305_hb"]
    )

    data["pore_pharmacophore"] = (
        data["pore_favorable"] * data["pharmacophore_count"]
    )

    data["multipose_pharmacophore"] = (
        data["multipose_fraction"] * data["pharmacophore_count"]
    )

    # Check feature integrity.
    all_features = (
        FEATURES_K
        + G_FEATURES
        + [
            "w236_hb",
            "s303_hb",
            "l299_hb",
            "f305_hb",
        ]
    )

    all_features = list(dict.fromkeys(all_features))

    if not np.isfinite(
        data[all_features].to_numpy(dtype=float)
    ).all():

        raise ValueError(
            "Non-finite values found in model features."
        )

    return data


# ============================================================
# GENERAL SCAFFOLD-GROUPED MODEL FITTING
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
            "Insufficient valid scaffold-grouped inner splits. "
            "Do not fall back to random compound splitting."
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
# MODEL K
# ============================================================

def run_model_k(data):

    print("\n" + "=" * 65)
    print("MODEL K: STRUCTURE CONSENSUS")
    print("=" * 65)

    predictions = []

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
            FEATURES_K,
        )

        test["K_structure_consensus"] = score

        print("Selected parameters:", params)
        print("Inner grouped CV ROC-AUC:", round(inner_auc, 4))

        predictions.append(test)

    result = pd.concat(
        predictions,
        ignore_index=True,
    )

    result.to_csv(OUT_K_PRED, index=False)

    metric_rows = []

    score_columns = {
        "K_structure_consensus": "K_structure_consensus",
        "G_D_plus_VSD": "G_D_plus_VSD",
        "J_G_plus_four_HB_frequencies":
            "J_G_plus_four_HB_frequencies",
    }

    for model_name, score_col in score_columns.items():

        for evaluation, subset in [
            ("fold3", result.loc[result["fold"] == 3]),
            ("fold4", result.loc[result["fold"] == 4]),
            ("pooled_oof_3_4", result),
        ]:

            values = calculate_metrics(
                subset["label"].to_numpy(),
                subset[score_col].to_numpy(dtype=float),
            )

            metric_rows.append({
                "model": model_name,
                "evaluation": evaluation,
                "n": len(subset),
                "n_active": int(subset["label"].sum()),
                **values,
            })

    metrics_df = pd.DataFrame(metric_rows)
    metrics_df.to_csv(OUT_K_METRICS, index=False)

    boot_rows = []

    for reference in [
        "G_D_plus_VSD",
        "J_G_plus_four_HB_frequencies",
    ]:

        boot_rows.append(
            scaffold_bootstrap(
                result,
                "K_structure_consensus",
                reference,
            )
        )

    bootstrap_df = pd.DataFrame(boot_rows)
    bootstrap_df.to_csv(OUT_K_BOOT, index=False)

    print("\nMODEL K METRICS")
    print(metrics_df.to_string(index=False))

    print("\nMODEL K SCAFFOLD BOOTSTRAP")
    print(bootstrap_df.to_string(index=False))

    print("\nMODEL K FILES")
    print(OUT_K_PRED)
    print(OUT_K_METRICS)
    print(OUT_K_BOOT)

    return result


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

    observed = (
        roc_auc_score(data["label"], data[candidate_col])
        -
        roc_auc_score(data["label"], data[reference_col])
    )

    deltas = []

    grouped_indices = {
        group: np.flatnonzero(
            data["scaffold_group"].to_numpy() == group
        )
        for group in groups
    }

    y = data["label"].to_numpy()
    candidate = data[candidate_col].to_numpy()
    reference = data[reference_col].to_numpy()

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
            roc_auc_score(y[indices], candidate[indices])
            -
            roc_auc_score(y[indices], reference[indices])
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
# MODEL L: PHARMACOPHORE-GUIDED MODELS
# ============================================================

def run_model_l(data):

    print("\n" + "=" * 65)
    print("MODEL L: PHARMACOPHORE-GUIDED MODELS")
    print("=" * 65)

    l_predictions = []

    for model_name, features in L_FEATURES.items():

        print(f"\nRUNNING {model_name}")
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

        l_predictions.append(model_result)

    # Build a shared prediction table.
    l_result = l_predictions[0][
        [
            "compound_id",
            "kind",
            "fold",
            "label",
            "scaffold_group",
        ]
    ].copy()

    for model_result, model_name in zip(
        l_predictions,
        L_FEATURES.keys(),
    ):

        l_result[model_name] = (
            model_result[model_name].to_numpy()
        )

    # Attach G and J comparison predictions.
    reference = data[
        [
            "compound_id",
            "fold",
            "G_D_plus_VSD",
            "J_G_plus_four_HB_frequencies",
        ]
    ].copy()

    l_result = l_result.merge(
        reference,
        on=["compound_id", "fold"],
        how="left",
        validate="one_to_one",
    )

    if l_result[
        [
            "G_D_plus_VSD",
            "J_G_plus_four_HB_frequencies",
        ]
    ].isna().any().any():

        raise ValueError(
            "Missing G or J comparison predictions."
        )

    # --------------------------------------------------------
    # Model L metrics
    # --------------------------------------------------------

    l_score_columns = {
        "G_D_plus_VSD": "G_D_plus_VSD",
        "J_G_plus_four_HB_frequencies":
            "J_G_plus_four_HB_frequencies",
        **{
            name: name
            for name in L_FEATURES
        },
    }

    metric_rows = []

    for model_name, score_col in l_score_columns.items():

        for evaluation, subset in [
            ("fold3", l_result.loc[l_result["fold"] == 3]),
            ("fold4", l_result.loc[l_result["fold"] == 4]),
            ("pooled_oof_3_4", l_result),
        ]:

            values = calculate_metrics(
                subset["label"].to_numpy(),
                subset[score_col].to_numpy(dtype=float),
            )

            metric_rows.append({
                "model": model_name,
                "evaluation": evaluation,
                "n": len(subset),
                "n_active": int(subset["label"].sum()),
                **values,
            })

    l_metrics_df = pd.DataFrame(metric_rows)

    # --------------------------------------------------------
    # Scaffold bootstrap
    # --------------------------------------------------------

    boot_rows = []

    for candidate in L_FEATURES:

        for reference_col in [
            "G_D_plus_VSD",
            "J_G_plus_four_HB_frequencies",
        ]:

            boot_rows.append(
                scaffold_bootstrap(
                    l_result,
                    candidate,
                    reference_col,
                )
            )

    l_boot_df = pd.DataFrame(boot_rows)

    # --------------------------------------------------------
    # Save files
    # --------------------------------------------------------

    l_result.to_csv(OUT_L_PRED, index=False)
    l_metrics_df.to_csv(OUT_L_METRICS, index=False)
    l_boot_df.to_csv(OUT_L_BOOT, index=False)

    print("\nMODEL L METRICS")
    print(l_metrics_df.to_string(index=False))

    print("\nMODEL L SCAFFOLD BOOTSTRAP")
    print(l_boot_df.to_string(index=False))

    print("\nMODEL L FILES")
    print(OUT_L_PRED)
    print(OUT_L_METRICS)
    print(OUT_L_BOOT)

    return l_result


# ============================================================
# MAIN
# ============================================================

def main():

    REPORTS.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Avoid flooding the console with known sklearn warnings.
    warnings.filterwarnings(
        "ignore",
        category=FutureWarning,
        module="sklearn",
    )

    data = add_features(
        load_data()
    )

    # Run original Model K.
    run_model_k(data)

    # Run new pharmacophore-guided Models L1-L3.
    run_model_l(data)

    print("\n" + "=" * 65)
    print("ALL MODEL RUNS COMPLETED")
    print("=" * 65)

    print(
        "\nModel K is preserved as the original "
        "structure-consensus experiment."
    )

    print(
        "Models L1-L3 extend Model G with selected "
        "continuous pharmacophore interaction frequencies."
    )

    print(
        "\nAll evaluations use folds 3 and 4. "
        "This is development validation, not final five-fold "
        "or external validation."
    )


if __name__ == "__main__":
    main()
