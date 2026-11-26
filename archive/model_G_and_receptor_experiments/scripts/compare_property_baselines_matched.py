
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.metrics import roc_auc_score, average_precision_score


ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
PROCESSED = ROOT / "data" / "processed"

PREDICTIONS = REPORTS / "model_G_class_weight_predictions.csv"
BENCHMARK = PROCESSED / "kv7_benchmark_compounds.csv"

# Model G docking used the uncapped decoy set.
DECOYS = PROCESSED / "kv7_decoys_uncapped.csv"

FEATURES = [
    "mol_weight",
    "logp",
    "tpsa",
    "hbd",
    "hba",
    "rot_bonds",
    "formal_charge",
]

SEED = 2026


def metrics(y, score):
    y = np.asarray(y, dtype=int)
    score = np.asarray(score, dtype=float)

    order = np.argsort(-score)
    prevalence = y.mean()

    def enrichment(fraction):
        k = max(1, int(np.ceil(len(y) * fraction)))
        return float(y[order[:k]].mean() / prevalence)

    return {
        "n": len(y),
        "actives": int(y.sum()),
        "decoys": int((y == 0).sum()),
        "roc_auc": roc_auc_score(y, score),
        "pr_auc": average_precision_score(y, score),
        "ef1_percent": enrichment(0.01),
        "ef5_percent": enrichment(0.05),
    }


def build_dataset():
    pred = pd.read_csv(PREDICTIONS)
    bench = pd.read_csv(BENCHMARK)
    decoys = pd.read_csv(DECOYS)

    if pred["compound_id"].duplicated().any():
        raise ValueError("Duplicate IDs in Model G predictions.")

    active_meta = bench.loc[
        bench["class"] == "opener_potent",
        ["inchikey"] + FEATURES,
    ].rename(columns={"inchikey": "compound_id"})

    decoy_meta = decoys[
        ["decoy_id"] + FEATURES
    ].rename(columns={"decoy_id": "compound_id"})

    metadata = pd.concat(
        [active_meta, decoy_meta],
        ignore_index=True,
    )

    if metadata["compound_id"].duplicated().any():
        raise ValueError("Duplicate IDs in descriptor metadata.")

    data = pred.merge(
        metadata,
        on="compound_id",
        how="left",
        validate="one_to_one",
        indicator=True,
    )

    missing = data.loc[
        data["_merge"] != "both", "compound_id"
    ].tolist()

    if missing:
        raise ValueError(
            f"{len(missing)} prediction IDs lack descriptor metadata. "
            f"Examples: {missing[:5]}"
        )

    data = data.drop(columns="_merge")

    data["label"] = pd.to_numeric(
        data["label"], errors="raise"
    ).astype(int)

    data["fold"] = pd.to_numeric(
        data["fold"], errors="raise"
    ).astype(int)

    if set(data["fold"].unique()) != {3, 4}:
        raise ValueError("Expected exactly folds 3 and 4.")

    if set(data["label"].unique()) != {0, 1}:
        raise ValueError("Expected binary labels 0 and 1.")

    if not (
        ((data["kind"] == "active") & (data["label"] == 1))
        | ((data["kind"] == "decoy") & (data["label"] == 0))
    ).all():
        raise ValueError("Kind/label mismatch detected.")

    if data[FEATURES].isna().any().any():
        raise ValueError("Missing molecular descriptors detected.")

    if data["G_unweighted"].isna().any():
        raise ValueError("Missing Model G predictions.")

    print("\nMATCHED DATASET")
    print("Rows:", len(data))
    print("Actives:", int(data["label"].sum()))
    print("Decoys:", int((data["label"] == 0).sum()))

    for fold in (3, 4):
        part = data[data["fold"] == fold]
        print(
            f"Fold {fold}: n={len(part)}, "
            f"actives={int(part['label'].sum())}, "
            f"decoys={int((part['label'] == 0).sum())}"
        )

    return data


def make_models():
    return {
        "Property_Logistic": make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            LogisticRegression(
                solver="liblinear",
                max_iter=5000,
                random_state=SEED,
                class_weight=None,
            ),
        ),

        "Property_RandomForest": make_pipeline(
            SimpleImputer(strategy="median"),
            RandomForestClassifier(
                n_estimators=500,
                min_samples_leaf=3,
                max_features="sqrt",
                class_weight="balanced",
                random_state=SEED,
                n_jobs=-1,
            ),
        ),

        "Property_ExtraTrees": make_pipeline(
            SimpleImputer(strategy="median"),
            ExtraTreesClassifier(
                n_estimators=500,
                min_samples_leaf=3,
                max_features="sqrt",
                class_weight="balanced",
                random_state=SEED,
                n_jobs=-1,
            ),
        ),
    }


def fit_reciprocal_oof(data, estimator):
    predictions = pd.Series(
        index=data.index,
        dtype=float,
    )

    for test_fold in (3, 4):
        train_fold = 7 - test_fold

        train = data[data["fold"] == train_fold]
        test = data[data["fold"] == test_fold]

        if train["label"].nunique() != 2:
            raise ValueError("Training fold lacks one class.")

        model = estimator
        model.fit(
            train[FEATURES],
            train["label"],
        )

        predictions.loc[test.index] = (
            model.predict_proba(test[FEATURES])[:, 1]
        )

        print(
            f"Train fold {train_fold} -> test fold {test_fold}: "
            f"{len(train)} -> {len(test)} compounds"
        )

    if predictions.isna().any():
        raise ValueError("Some compounds lack OOF predictions.")

    return predictions


def main():
    data = build_dataset()

    score_columns = {
        "Model_G_unweighted": data["G_unweighted"].astype(float)
    }

    for name, estimator in make_models().items():
        print(f"\nFitting {name}")
        score_columns[name] = fit_reciprocal_oof(
            data, estimator
        )

    prediction_output = data[
        ["compound_id", "kind", "label", "fold", "scaffold_group"]
    ].copy()

    for name, scores in score_columns.items():
        prediction_output[name] = scores

    prediction_output.to_csv(
        REPORTS / "property_baselines_matched_predictions.csv",
        index=False,
    )

    rows = []

    for name, scores in score_columns.items():
        for evaluation, mask in [
            ("fold3", data["fold"] == 3),
            ("fold4", data["fold"] == 4),
            ("pooled_oof", np.ones(len(data), dtype=bool)),
        ]:
            result = metrics(
                data.loc[mask, "label"],
                scores.loc[mask],
            )

            rows.append({
                "model": name,
                "evaluation": evaluation,
                **result,
            })

    results = pd.DataFrame(rows)

    # Paired metric differences relative to unchanged Model G.
    g = results[
        results["model"] == "Model_G_unweighted"
    ].set_index("evaluation")

    results["delta_auc_vs_G"] = results.apply(
        lambda r: r["roc_auc"] - g.loc[r["evaluation"], "roc_auc"],
        axis=1,
    )

    results["delta_pr_auc_vs_G"] = results.apply(
        lambda r: r["pr_auc"] - g.loc[r["evaluation"], "pr_auc"],
        axis=1,
    )

    results.to_csv(
        REPORTS / "property_baselines_matched_metrics.csv",
        index=False,
    )

    print("\nMATCHED MODEL COMPARISON")
    print(
        results.round(4).to_string(index=False)
    )

    print("\nSaved:")
    print("reports/property_baselines_matched_predictions.csv")
    print("reports/property_baselines_matched_metrics.csv")


if __name__ == "__main__":
    main()
