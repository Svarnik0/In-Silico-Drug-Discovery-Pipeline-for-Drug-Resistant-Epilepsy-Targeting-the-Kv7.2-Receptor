
from pathlib import Path
from itertools import combinations
import warnings

import numpy as np
import pandas as pd

from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score, average_precision_score


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "processed"
REPORT_DIR = ROOT / "reports"

INPUT_FILE = REPORT_DIR / "pharmacophore_IJ_complete_case_predictions.csv"
BENCHMARK_FILE = DATA_DIR / "kv7_benchmark_compounds.csv"
DECOYS_FILE = DATA_DIR / "kv7_decoys.csv"

OUTPUT_PREDICTIONS = REPORT_DIR / "pharmacophore_vina_predictions.csv"
OUTPUT_METRICS = REPORT_DIR / "pharmacophore_vina_metrics.csv"
OUTPUT_BOOTSTRAP = REPORT_DIR / "pharmacophore_vina_scaffold_bootstrap.csv"
OUTPUT_FEATURE_SETS = REPORT_DIR / "pharmacophore_vina_feature_sets.csv"

RANDOM_STATE = 42
INNER_SPLITS = 4
BOOTSTRAP_REPLICATES = 1000

C_GRID = [0.01, 0.03, 0.1, 0.3, 1, 3, 10]

OUTER_FOLDS = [3, 4]

BASELINE_MODELS = {
    "G_D_plus_VSD": "G_D_plus_VSD",
    "J_G_plus_four_HB_frequencies":
        "J_G_plus_four_HB_frequencies"
}

PHARMACOPHORE_FEATURES = {
    "S303": "s303_hb",
    "L299": "l299_hb",
    "W236": "w236_hb",
    "F305": "f305_hb",
}


# ============================================================
# GENERAL HELPERS
# ============================================================

def find_column(df, candidates, description):
    for col in candidates:
        if col in df.columns:
            return col

    raise ValueError(
        f"Could not find {description}.\n"
        f"Tried: {candidates}\n"
        f"Available columns: {list(df.columns)}"
    )


def canonical_scaffold(smiles, fallback_id):
    """
    Generate a canonical Murcko scaffold.

    Acyclic compounds receive a unique fallback identifier
    so unrelated acyclic compounds are not grouped together.
    """

    mol = Chem.MolFromSmiles(str(smiles))

    if mol is None:
        raise ValueError(
            f"Invalid SMILES for compound {fallback_id}: {smiles}"
        )

    scaffold = MurckoScaffold.MurckoScaffoldSmiles(
        mol=mol,
        includeChirality=False
    )

    if not scaffold:
        return f"ACYCLIC:{fallback_id}"

    return scaffold


def build_scaffold_mapping(benchmark, decoys):
    """
    Map benchmark InChIKeys to Murcko scaffolds.

    Decoys inherit the scaffold of their parent benchmark
    compound through the decoy_for column.
    """

    benchmark_smiles_col = find_column(
        benchmark,
        ["smiles", "canonical_smiles"],
        "benchmark SMILES"
    )

    inchikey_col = find_column(
        benchmark,
        ["inchikey", "InChIKey", "inchi_key"],
        "benchmark InChIKey"
    )

    decoy_id_col = find_column(
        decoys,
        ["decoy_id", "compound_id", "id"],
        "decoy ID"
    )

    decoy_parent_col = find_column(
        decoys,
        ["decoy_for", "parent_id", "parent_inchikey"],
        "decoy parent ID"
    )

    benchmark_id_to_scaffold = {}
    parent_to_scaffold = {}

    for _, row in benchmark.iterrows():

        inchikey = str(row[inchikey_col]).strip()

        scaffold = canonical_scaffold(
            row[benchmark_smiles_col],
            inchikey
        )

        benchmark_id_to_scaffold[inchikey] = scaffold
        parent_to_scaffold[inchikey] = scaffold

    decoy_id_to_scaffold = {}
    missing_parents = []

    for _, row in decoys.iterrows():

        decoy_id = str(row[decoy_id_col]).strip()
        parent_id = str(row[decoy_parent_col]).strip()

        scaffold = parent_to_scaffold.get(parent_id)

        if scaffold is None:
            missing_parents.append(parent_id)
            continue

        decoy_id_to_scaffold[decoy_id] = scaffold

    if missing_parents:
        raise ValueError(
            f"{len(missing_parents)} decoy parent IDs "
            f"could not be matched to benchmark InChIKeys.\n"
            f"Examples: {missing_parents[:10]}"
        )

    return benchmark_id_to_scaffold, decoy_id_to_scaffold


# ============================================================
# FEATURE SET GENERATION
# ============================================================

def generate_feature_sets():

    feature_sets = []

    # Vina-only baseline
    feature_sets.append({
        "model": "PV_only_Vina",
        "number_of_pharmacophores": 0,
        "pharmacophores": "None",
        "features": ["vina_score"]
    })

    names = list(PHARMACOPHORE_FEATURES.keys())

    # Vina + all non-empty combinations of pharmacophores
    for r in range(1, len(names) + 1):

        for combo in combinations(names, r):

            features = ["vina_score"] + [
                PHARMACOPHORE_FEATURES[name]
                for name in combo
            ]

            feature_sets.append({
                "model": "PV_Vina_" + "_".join(combo),
                "number_of_pharmacophores": len(combo),
                "pharmacophores": "+".join(combo),
                "features": features
            })

    return feature_sets


# ============================================================
# MODEL TRAINING
# ============================================================

def make_pipeline(C):

    return Pipeline([
        ("scaler", StandardScaler()),
        ("logistic", LogisticRegression(
            C=C,
            solver="liblinear",
            max_iter=5000,
            random_state=RANDOM_STATE
        ))
    ])


def grouped_inner_cv_score(
    X,
    y,
    groups,
    C
):
    """
    Manually evaluate one C value using scaffold-grouped CV.
    """

    cv = StratifiedGroupKFold(
        n_splits=INNER_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    scores = []

    for train_idx, valid_idx in cv.split(X, y, groups):

        X_train = X.iloc[train_idx]
        X_valid = X.iloc[valid_idx]

        y_train = y.iloc[train_idx]
        y_valid = y.iloc[valid_idx]

        if y_train.nunique() < 2 or y_valid.nunique() < 2:
            continue

        model = make_pipeline(C)

        model.fit(X_train, y_train)

        probabilities = model.predict_proba(X_valid)[:, 1]

        scores.append(
            roc_auc_score(y_valid, probabilities)
        )

    if not scores:
        return np.nan

    return float(np.mean(scores))


def select_best_C(X, y, groups):

    results = []

    for C in C_GRID:

        score = grouped_inner_cv_score(
            X=X,
            y=y,
            groups=groups,
            C=C
        )

        results.append((C, score))

    valid_results = [
        item for item in results
        if np.isfinite(item[1])
    ]

    if not valid_results:
        raise ValueError(
            "No valid inner CV ROC-AUC scores were produced."
        )

    # Select the C with the highest mean grouped CV AUC.
    # In a tie, choose the smaller C.
    best_C, best_score = max(
        valid_results,
        key=lambda item: (item[1], -item[0])
    )

    return best_C, best_score


def train_and_predict(
    train_df,
    test_df,
    features,
    model_name
):

    X_train = train_df[features].astype(float)
    X_test = test_df[features].astype(float)

    y_train = train_df["label"].astype(int)

    groups_train = train_df["scaffold"].astype(str)

    # Check for missing or infinite values.
    if not np.isfinite(X_train.to_numpy()).all():
        raise ValueError(
            f"Non-finite training features in {model_name}"
        )

    if not np.isfinite(X_test.to_numpy()).all():
        raise ValueError(
            f"Non-finite test features in {model_name}"
        )

    best_C, best_inner_auc = select_best_C(
        X_train,
        y_train,
        groups_train
    )

    model = make_pipeline(best_C)

    model.fit(X_train, y_train)

    probabilities = model.predict_proba(X_test)[:, 1]

    return probabilities, best_C, best_inner_auc


# ============================================================
# METRICS
# ============================================================

def calculate_metrics(y_true, scores, evaluation, model_name):

    y_true = np.asarray(y_true, dtype=int)
    scores = np.asarray(scores, dtype=float)

    n = len(y_true)
    n_active = int(np.sum(y_true))

    if len(np.unique(y_true)) < 2:
        roc_auc = np.nan
        pr_auc = np.nan
    else:
        roc_auc = roc_auc_score(y_true, scores)
        pr_auc = average_precision_score(y_true, scores)

    order = np.argsort(-scores)

    ef_values = {}

    for percentage in [1, 5]:

        top_n = max(1, int(np.ceil(n * percentage / 100)))

        top_indices = order[:top_n]

        recovered_actives = int(
            np.sum(y_true[top_indices])
        )

        # Percentage of all actives recovered in the top
        # 1% or 5% of ranked compounds.
        recall_percent = (
            100.0 * recovered_actives / n_active
            if n_active > 0 else np.nan
        )

        ef_values[f"ef{percentage}_percent"] = recall_percent

    return {
        "model": model_name,
        "evaluation": evaluation,
        "n": n,
        "n_active": n_active,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "ef1_percent": ef_values["ef1_percent"],
        "ef5_percent": ef_values["ef5_percent"]
    }


# ============================================================
# SCAFFOLD BOOTSTRAP
# ============================================================

def scaffold_bootstrap_delta(
    df,
    score_a,
    score_b,
    n_bootstrap=BOOTSTRAP_REPLICATES
):
    """
    Paired scaffold-group bootstrap.

    Each sampled scaffold contributes all its compounds.
    Repeated sampled scaffolds are repeated in the bootstrap
    dataset, preserving paired comparisons.
    """

    rng = np.random.default_rng(RANDOM_STATE)

    scaffold_groups = (
        df.groupby("scaffold", sort=False)
        .indices
    )

    scaffold_names = list(scaffold_groups.keys())

    if len(scaffold_names) < 2:
        raise ValueError(
            "Not enough scaffold groups for bootstrap."
        )

    y_all = df["label"].to_numpy(dtype=int)
    a_all = df[score_a].to_numpy(dtype=float)
    b_all = df[score_b].to_numpy(dtype=float)

    differences = []

    for _ in range(n_bootstrap):

        sampled_scaffolds = rng.choice(
            scaffold_names,
            size=len(scaffold_names),
            replace=True
        )

        sampled_indices = []

        for scaffold in sampled_scaffolds:
            sampled_indices.extend(
                scaffold_groups[scaffold].tolist()
            )

        sampled_indices = np.asarray(sampled_indices)

        y = y_all[sampled_indices]
        a = a_all[sampled_indices]
        b = b_all[sampled_indices]

        if len(np.unique(y)) < 2:
            continue

        auc_a = roc_auc_score(y, a)
        auc_b = roc_auc_score(y, b)

        differences.append(auc_a - auc_b)

    if len(differences) == 0:
        return {
            "delta_roc_auc": np.nan,
            "ci95_low_scaffold_bootstrap": np.nan,
            "ci95_high_scaffold_bootstrap": np.nan,
            "valid_replicates": 0,
            "resampling_unit": "Murcko scaffold group"
        }

    differences = np.asarray(differences)

    return {
        "delta_roc_auc": (
            roc_auc_score(y_all, a_all)
            - roc_auc_score(y_all, b_all)
        ),
        "ci95_low_scaffold_bootstrap": float(
            np.percentile(differences, 2.5)
        ),
        "ci95_high_scaffold_bootstrap": float(
            np.percentile(differences, 97.5)
        ),
        "valid_replicates": len(differences),
        "resampling_unit": "Murcko scaffold group"
    }


# ============================================================
# MAIN
# ============================================================

def main():

    warnings.filterwarnings(
        "ignore",
        category=FutureWarning
    )

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 70)
    print("KCNQ2 VINA + PHARMACOPHORE MODEL EXPERIMENT")
    print("=" * 70)

    # --------------------------------------------------------
    # Load data
    # --------------------------------------------------------

    predictions = pd.read_csv(INPUT_FILE)
    benchmark = pd.read_csv(BENCHMARK_FILE)
    decoys = pd.read_csv(DECOYS_FILE)

    print("\nInput data loaded.")

    required_columns = [
        "compound_id",
        "kind",
        "fold",
        "label",
        "vina_score",
        "s303_hb",
        "l299_hb",
        "w236_hb",
        "f305_hb",
        "G_D_plus_VSD",
        "J_G_plus_four_HB_frequencies"
    ]

    missing = [
        col for col in required_columns
        if col not in predictions.columns
    ]

    if missing:
        raise ValueError(
            f"Missing columns in prediction file: {missing}"
        )

    # --------------------------------------------------------
    # Build scaffold mapping
    # --------------------------------------------------------

    benchmark_map, decoy_map = build_scaffold_mapping(
        benchmark,
        decoys
    )

    predictions["compound_id"] = (
        predictions["compound_id"].astype(str).str.strip()
    )

    predictions["kind"] = (
        predictions["kind"].astype(str).str.lower().str.strip()
    )

    predictions["fold"] = predictions["fold"].astype(int)
    predictions["label"] = predictions["label"].astype(int)

    def assign_scaffold(row):

        compound_id = row["compound_id"]
        kind = row["kind"]

        if kind == "active":
            scaffold = benchmark_map.get(compound_id)

        elif kind == "decoy":
            scaffold = decoy_map.get(compound_id)

        else:
            scaffold = (
                benchmark_map.get(compound_id)
                or decoy_map.get(compound_id)
            )

        if scaffold is None:
            raise ValueError(
                f"Could not assign scaffold to compound "
                f"{compound_id}, kind={kind}"
            )

        return scaffold

    predictions["scaffold"] = predictions.apply(
        assign_scaffold,
        axis=1
    )

    # --------------------------------------------------------
    # Data audit
    # --------------------------------------------------------

    print("\nDATA AUDIT")
    print("-" * 70)

    print(f"Compounds: {len(predictions)}")
    print(
        f"Active compounds: "
        f"{int(predictions['label'].sum())}"
    )
    print(
        f"Decoys: "
        f"{int((predictions['label'] == 0).sum())}"
    )

    for fold in OUTER_FOLDS:
        print(
            f"Fold {fold}: "
            f"{int((predictions['fold'] == fold).sum())}"
        )

    print(
        f"Scaffold groups: "
        f"{predictions['scaffold'].nunique()}"
    )

    fold3_scaffolds = set(
        predictions.loc[
            predictions["fold"] == 3,
            "scaffold"
        ]
    )

    fold4_scaffolds = set(
        predictions.loc[
            predictions["fold"] == 4,
            "scaffold"
        ]
    )

    shared_scaffolds = (
        fold3_scaffolds & fold4_scaffolds
    )

    print(
        f"Shared scaffolds between folds: "
        f"{len(shared_scaffolds)}"
    )

    if shared_scaffolds:
        raise ValueError(
            "Scaffolds overlap between outer folds. "
            "Check scaffold assignment before proceeding."
        )

    if predictions["compound_id"].duplicated().any():
        raise ValueError(
            "Duplicate compound IDs found in prediction data."
        )

    # --------------------------------------------------------
    # Validate feature data
    # --------------------------------------------------------

    feature_sets = generate_feature_sets()

    all_features = sorted({
        feature
        for item in feature_sets
        for feature in item["features"]
    })

    for feature in all_features:
        predictions[feature] = pd.to_numeric(
            predictions[feature],
            errors="coerce"
        )

    missing_features = predictions[
        all_features
    ].isna().sum()

    if missing_features.sum() > 0:
        raise ValueError(
            "Missing values found in model features:\n"
            f"{missing_features[missing_features > 0]}"
        )

    print("\nFEATURE SETS TESTED")
    print("-" * 70)

    feature_set_table = pd.DataFrame([
        {
            "model": item["model"],
            "number_of_pharmacophores":
                item["number_of_pharmacophores"],
            "pharmacophores": item["pharmacophores"],
            "features": ";".join(item["features"])
        }
        for item in feature_sets
    ])

    print(feature_set_table.to_string(index=False))

    # --------------------------------------------------------
    # Outer fold evaluation
    # --------------------------------------------------------

    prediction_results = []

    model_names = [
        item["model"]
        for item in feature_sets
    ]

    for model_number, item in enumerate(
        feature_sets,
        start=1
    ):

        model_name = item["model"]
        features = item["features"]

        print("\n" + "=" * 70)
        print(
            f"MODEL {model_number}/{len(feature_sets)}: "
            f"{model_name}"
        )
        print("=" * 70)

        print(f"Features: {features}")

        for train_fold, test_fold in [(4, 3), (3, 4)]:

            print(
                f"\nTRAIN fold {train_fold} "
                f"-> TEST fold {test_fold}"
            )

            train_df = predictions[
                predictions["fold"] == train_fold
            ].copy()

            test_df = predictions[
                predictions["fold"] == test_fold
            ].copy()

            probabilities, best_C, inner_auc = (
                train_and_predict(
                    train_df=train_df,
                    test_df=test_df,
                    features=features,
                    model_name=model_name
                )
            )

            print(f"Selected C: {best_C}")
            print(
                f"Inner grouped CV ROC-AUC: "
                f"{inner_auc:.4f}"
            )

            for position, (_, row) in enumerate(
                test_df.iterrows()
            ):

                prediction_results.append({
                    "compound_id": row["compound_id"],
                    "kind": row["kind"],
                    "fold": int(row["fold"]),
                    "label": int(row["label"]),
                    "scaffold": row["scaffold"],
                    "model": model_name,
                    "prediction": float(probabilities[position]),
                    "selected_C": best_C,
                    "inner_cv_auc": inner_auc
                })

    model_predictions = pd.DataFrame(
        prediction_results
    )

    # --------------------------------------------------------
    # Add G and J reference predictions
    # --------------------------------------------------------

    baseline_rows = []

    for _, row in predictions.iterrows():

        for baseline_name, source_column in (
            BASELINE_MODELS.items()
        ):

            baseline_rows.append({
                "compound_id": row["compound_id"],
                "kind": row["kind"],
                "fold": int(row["fold"]),
                "label": int(row["label"]),
                "scaffold": row["scaffold"],
                "model": baseline_name,
                "prediction": float(row[source_column]),
                "selected_C": np.nan,
                "inner_cv_auc": np.nan
            })

    baseline_predictions = pd.DataFrame(
        baseline_rows
    )

    all_predictions = pd.concat(
        [model_predictions, baseline_predictions],
        ignore_index=True
    )

    # --------------------------------------------------------
    # Metrics
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("POOLED OOF RESULTS -- RANKED BY ROC-AUC")
    print("=" * 70)

    metric_rows = []

    for model_name, model_df in all_predictions.groupby(
        "model",
        sort=False
    ):

        # Pooled OOF
        metric_rows.append(
            calculate_metrics(
                model_df["label"],
                model_df["prediction"],
                "pooled_oof_3_4",
                model_name
            )
        )

        # Fold-specific evaluation
        for fold in OUTER_FOLDS:

            fold_df = model_df[
                model_df["fold"] == fold
            ]

            metric_rows.append(
                calculate_metrics(
                    fold_df["label"],
                    fold_df["prediction"],
                    f"fold{fold}",
                    model_name
                )
            )

    metrics = pd.DataFrame(metric_rows)

    pooled = metrics[
        metrics["evaluation"] == "pooled_oof_3_4"
    ].sort_values(
        "roc_auc",
        ascending=False
    )

    print(
        pooled.to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}"
        )
    )

    # --------------------------------------------------------
    # Scaffold bootstrap comparisons
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("SCAFFOLD BOOTSTRAP COMPARISONS")
    print("=" * 70)

    pooled_predictions = {}

    for model_name, model_df in all_predictions.groupby(
        "model",
        sort=False
    ):

        pooled_predictions[model_name] = (
            model_df.sort_values("compound_id")
            .reset_index(drop=True)
        )

    bootstrap_rows = []

    for item in feature_sets:

        model_name = item["model"]

        model_df = pooled_predictions[model_name]

        for baseline_name in BASELINE_MODELS:

            print(
                f"Bootstrap: {model_name} "
                f"versus {baseline_name}"
            )

            baseline_df = pooled_predictions[
                baseline_name
            ]

            # Confirm that the paired datasets have identical
            # compound order and labels.
            if not np.array_equal(
                model_df["compound_id"].to_numpy(),
                baseline_df["compound_id"].to_numpy()
            ):
                raise ValueError(
                    "Compound ordering differs between "
                    f"{model_name} and {baseline_name}"
                )

            if not np.array_equal(
                model_df["label"].to_numpy(),
                baseline_df["label"].to_numpy()
            ):
                raise ValueError(
                    "Labels differ between paired models."
                )

            # Use the model prediction as score_a and the
            # baseline prediction as score_b.
            paired = model_df[
                [
                    "compound_id",
                    "label",
                    "scaffold",
                    "prediction"
                ]
            ].copy()

            paired["baseline_prediction"] = (
                baseline_df["prediction"].to_numpy()
            )

            result = scaffold_bootstrap_delta(
                paired,
                score_a="prediction",
                score_b="baseline_prediction"
            )

            bootstrap_rows.append({
                "comparison": (
                    f"{model_name} minus {baseline_name}"
                ),
                **result
            })

    bootstrap_results = pd.DataFrame(
        bootstrap_rows
    )

    print("\nSCAFFOLD BOOTSTRAP RESULTS")
    print("-" * 70)

    print(
        bootstrap_results.to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}"
        )
    )

    # --------------------------------------------------------
    # Save outputs
    # --------------------------------------------------------

    all_predictions.to_csv(
        OUTPUT_PREDICTIONS,
        index=False
    )

    metrics.to_csv(
        OUTPUT_METRICS,
        index=False
    )

    bootstrap_results.to_csv(
        OUTPUT_BOOTSTRAP,
        index=False
    )

    feature_set_table.to_csv(
        OUTPUT_FEATURE_SETS,
        index=False
    )

    print("\n" + "=" * 70)
    print("EXPERIMENT COMPLETED")
    print("=" * 70)

    print("\nOutput files:")

    print(OUTPUT_PREDICTIONS)
    print(OUTPUT_METRICS)
    print(OUTPUT_BOOTSTRAP)
    print(OUTPUT_FEATURE_SETS)

    print("\nInterpretation guidance:")
    print("- Models use Vina score plus pharmacophore frequencies.")
    print("- No similarity, pore, VSD, or multipose features are used.")
    print("- G and J are reference models, not model inputs.")
    print("- Bootstrap intervals compare each model against G and J.")
    print("- These are development results on folds 3 and 4.")
    print("- They are not independent external validation.")


if __name__ == "__main__":
    main()
