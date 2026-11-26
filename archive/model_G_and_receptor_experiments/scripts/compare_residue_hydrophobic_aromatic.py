
from pathlib import Path
import ast
import json
import math
import re
import warnings

import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"

PRED_FILE = REPORTS / "model_G_class_weight_predictions.csv"
POSE_FILE = REPORTS / "structural_interaction_fingerprints_pose_level.csv"
META_FILE = REPORTS / "model_G_full_ranked_metadata.csv"

OUT_POSE = REPORTS / "residue_hydrophobic_aromatic_pose_features.csv"
OUT_COMPOUND = REPORTS / "residue_hydrophobic_aromatic_compound_features.csv"
OUT_AUDIT = REPORTS / "residue_hydrophobic_aromatic_parse_audit.csv"
OUT_METRICS = REPORTS / "residue_hydrophobic_aromatic_metrics.csv"
OUT_PRED = REPORTS / "residue_hydrophobic_aromatic_predictions.csv"
OUT_BOOT = REPORTS / "residue_hydrophobic_aromatic_scaffold_bootstrap.csv"

BASE_FEATURES = [
    "similarity",
    "pore_favorable",
    "ser303_feature",
    "multipose_fraction",
    "vsd_favorable",
]

NATIVE_RESIDUES = [
    "A:GLY239",
    "A:LEU243",
    "A:LEU312",
    "A:PHE240",
    "A:PHE305",
    "A:PRO308",
    "A:TRP236",
    "B:ILE300",
    "B:LEU299",
    "B:PHE304",
    "B:SER303",
    "D:PHE104",
    "A:LEU272",
]

PRIORITY_RESIDUES = [
    "A:TRP236",
    "B:LEU299",
    "B:SER303",
    "B:PHE304",
    "A:PHE305",
    "A:LEU312",
]

N_BOOT = 2000
RANDOM_SEED = 20261113


# ---------------------------------------------------------
# Parsing helpers
# ---------------------------------------------------------

def parse_nested(value):
    if value is None:
        return None

    if isinstance(value, float) and np.isnan(value):
        return None

    if isinstance(value, (list, dict)):
        return value

    s = str(value).strip()

    if not s or s.lower() in {"nan", "none", "null"}:
        return None

    for parser in (json.loads, ast.literal_eval):
        try:
            return parser(s)
        except Exception:
            pass

    return None


def residue_token(value):
    """
    Convert a residue representation such as:
        ['A', 'PHE', 240]
    into:
        A:PHE240
    """

    if isinstance(value, (list, tuple)) and len(value) >= 3:
        try:
            return (
                f"{str(value[0]).strip()}:"
                f"{str(value[1]).strip()}"
                f"{int(value[2])}"
            )
        except Exception:
            return None

    if isinstance(value, dict):
        chain = value.get(
            "chain",
            value.get("chain_id", value.get("chainID"))
        )

        name = value.get(
            "resname",
            value.get("residue_name", value.get("name"))
        )

        number = value.get(
            "resid",
            value.get("resnum", value.get("residue_number"))
        )

        if chain is not None and name is not None and number is not None:
            try:
                return f"{chain}:{name}{int(number)}"
            except Exception:
                return None

    if isinstance(value, str):
        s = value.strip().replace(" ", "")

        match = re.search(
            r"([A-Za-z0-9]):([A-Z]{3})(-?\d+)",
            s
        )

        if match:
            return (
                f"{match.group(1)}:"
                f"{match.group(2)}"
                f"{int(match.group(3))}"
            )

    return None


def get_records(value):
    obj = parse_nested(value)

    if obj is None:
        return []

    if isinstance(obj, list):
        return obj

    if isinstance(obj, dict):
        for key in ("interactions", "records", "items", "contacts"):
            if isinstance(obj.get(key), list):
                return obj[key]

        return [obj]

    return []


def collect_residues(obj):
    """
    Recursively identify protein residue IDs in interaction records.
    """

    found = set()

    if isinstance(obj, dict):

        for key, value in obj.items():

            key_lower = str(key).lower()

            if key_lower in {
                "protein_residue",
                "protein_res",
                "residue",
                "protein_residue_id",
                "protein_residue_identifier",
            }:

                token = residue_token(value)

                if token:
                    found.add(token)

            found.update(collect_residues(value))

    elif isinstance(obj, (list, tuple)):

        token = residue_token(obj)

        if token:
            found.add(token)

        else:
            for value in obj:
                found.update(collect_residues(value))

    return found


def residue_column_name(residue):
    return (
        residue
        .replace(":", "_")
        .replace("-", "m")
    )


# ---------------------------------------------------------
# Pose-level hydrophobic features
# ---------------------------------------------------------

def hydrophobic_features(value):

    records = get_records(value)

    ligand_residue_pairs = set()
    ligand_atoms = set()
    residues = set()

    for record in records:

        if not isinstance(record, dict):
            continue

        ligand_index = record.get("ligand_atom_index")

        residue = residue_token(
            record.get("protein_residue")
        )

        if residue:

            residues.add(residue)

            if ligand_index is not None:
                ligand_residue_pairs.add(
                    (str(ligand_index), residue)
                )

        if ligand_index is not None:
            ligand_atoms.add(str(ligand_index))

    native = residues.intersection(NATIVE_RESIDUES)
    priority = residues.intersection(PRIORITY_RESIDUES)

    result = {
        "hydrophobic_raw_pair_count": len(records),

        "hydrophobic_unique_ligand_atom_residue_pairs":
            len(ligand_residue_pairs),

        "hydrophobic_unique_ligand_atoms":
            len(ligand_atoms),

        "hydrophobic_unique_residue_count":
            len(residues),

        "hydrophobic_native_residue_count":
            len(native),

        "hydrophobic_priority_residue_count":
            len(priority),

        "hydrophobic_residues":
            ";".join(sorted(residues)),

        "hydrophobic_native_residues":
            ";".join(sorted(native)),

        "hydrophobic_priority_residues":
            ";".join(sorted(priority)),
    }

    for residue in NATIVE_RESIDUES:

        col = "hydrophobic_contact_" + residue_column_name(residue)

        result[col] = int(residue in residues)

    return result


# ---------------------------------------------------------
# Pose-level aromatic features
# ---------------------------------------------------------

def aromatic_features(value):

    records = get_records(value)

    residues = set()

    for record in records:
        residues.update(collect_residues(record))

    return {
        "aromatic_raw_interaction_count": len(records),

        "aromatic_unique_residue_count":
            len(residues),

        "aromatic_residues":
            ";".join(sorted(residues)),
    }


# ---------------------------------------------------------
# Compound-level aggregation
# ---------------------------------------------------------

def aggregate_compounds(pose_features):

    numeric_cols = [
        col
        for col in pose_features.columns
        if (
            col.startswith("hydrophobic_")
            or col.startswith("aromatic_")
        )
        and pd.api.types.is_numeric_dtype(pose_features[col])
    ]

    rows = []

    for compound_id, group in pose_features.groupby(
        "compound_id",
        sort=False
    ):

        row = {
            "compound_id": compound_id,
            "n_pose_records": len(group),
        }

        for col in numeric_cols:

            values = pd.to_numeric(
                group[col],
                errors="coerce"
            )

            row[col + "_mean"] = values.mean()
            row[col + "_std"] = values.std(ddof=0)
            row[col + "_max"] = values.max()

            row[col + "_pose_fraction"] = (
                values > 0
            ).mean()

        rows.append(row)

    return pd.DataFrame(rows)


# ---------------------------------------------------------
# Evaluation metrics
# ---------------------------------------------------------

def enrichment_factor(y, scores, fraction):

    y = np.asarray(y, dtype=int)
    scores = np.asarray(scores, dtype=float)

    n_top = max(
        1,
        int(math.ceil(len(y) * fraction))
    )

    order = np.argsort(
        -scores,
        kind="mergesort"
    )

    top_indices = order[:n_top]

    prevalence = y.mean()
    top_precision = y[top_indices].mean()

    if prevalence == 0:
        return np.nan

    return top_precision / prevalence


def calculate_metrics(y, scores):

    y = np.asarray(y, dtype=int)
    scores = np.asarray(scores, dtype=float)

    return {
        "n": len(y),

        "actives": int(y.sum()),

        "prevalence": float(y.mean()),

        "roc_auc": roc_auc_score(y, scores),

        "average_precision":
            average_precision_score(y, scores),

        "ef1_percent":
            enrichment_factor(y, scores, 0.01),

        "ef5_percent":
            enrichment_factor(y, scores, 0.05),
    }


# ---------------------------------------------------------
# Reciprocal-fold model training
# ---------------------------------------------------------

def fit_oof(data, feature_columns, model_name):

    outputs = []

    for test_fold in (3, 4):

        train = data[
            data["fold"] != test_fold
        ]

        test = data[
            data["fold"] == test_fold
        ]

        scaler = StandardScaler()

        x_train = scaler.fit_transform(
            train[feature_columns].astype(float)
        )

        x_test = scaler.transform(
            test[feature_columns].astype(float)
        )

        model = LogisticRegression(
            solver="liblinear",
            max_iter=5000,
            random_state=2026
        )

        model.fit(
            x_train,
            train["label"].astype(int)
        )

        scores = model.predict_proba(x_test)[:, 1]

        result = test[
            [
                "compound_id",
                "label",
                "fold",
                "murcko_scaffold",
            ]
        ].copy()

        result["model"] = model_name
        result["score"] = scores

        outputs.append(result)

    return pd.concat(
        outputs,
        ignore_index=True
    )


# ---------------------------------------------------------
# Paired scaffold bootstrap
# ---------------------------------------------------------

def scaffold_bootstrap(
    baseline,
    candidate,
    n_boot=N_BOOT
):

    rng = np.random.default_rng(RANDOM_SEED)

    merged = baseline.merge(
        candidate[
            ["compound_id", "score"]
        ],
        on="compound_id",
        suffixes=("_base", "_candidate"),
        validate="one_to_one"
    )

    scaffolds = (
        merged["murcko_scaffold"]
        .fillna("MISSING_SCAFFOLD")
        .astype(str)
    )

    unique_scaffolds = scaffolds.unique()

    group_indices = {
        scaffold: np.flatnonzero(
            scaffolds.to_numpy() == scaffold
        )
        for scaffold in unique_scaffolds
    }

    delta_auc = []
    delta_ap = []

    for _ in range(n_boot):

        sampled = rng.choice(
            unique_scaffolds,
            size=len(unique_scaffolds),
            replace=True
        )

        indices = np.concatenate([
            group_indices[s]
            for s in sampled
        ])

        sample = merged.iloc[indices]

        y = sample["label"].to_numpy(dtype=int)

        if len(np.unique(y)) < 2:
            continue

        base_scores = sample[
            "score_base"
        ].to_numpy(dtype=float)

        candidate_scores = sample[
            "score_candidate"
        ].to_numpy(dtype=float)

        delta_auc.append(
            roc_auc_score(y, candidate_scores)
            -
            roc_auc_score(y, base_scores)
        )

        delta_ap.append(
            average_precision_score(y, candidate_scores)
            -
            average_precision_score(y, base_scores)
        )

    return {
        "bootstrap_replicates": len(delta_auc),

        "delta_auc_ci_low":
            np.quantile(delta_auc, 0.025),

        "delta_auc_ci_high":
            np.quantile(delta_auc, 0.975),

        "delta_ap_ci_low":
            np.quantile(delta_ap, 0.025),

        "delta_ap_ci_high":
            np.quantile(delta_ap, 0.975),
    }


# ---------------------------------------------------------
# Main analysis
# ---------------------------------------------------------

def main():

    for file in (
        PRED_FILE,
        POSE_FILE,
        META_FILE,
    ):

        if not file.exists():
            raise FileNotFoundError(file)

    print("Loading source files...")

    predictions = pd.read_csv(
        PRED_FILE,
        low_memory=False
    )

    poses = pd.read_csv(
        POSE_FILE,
        low_memory=False
    )

    metadata = pd.read_csv(
        META_FILE,
        low_memory=False
    )

    required_prediction_columns = {
        "compound_id",
        "label",
        "fold",
        "G_unweighted",
        *BASE_FEATURES,
    }

    missing = (
        required_prediction_columns
        -
        set(predictions.columns)
    )

    if missing:
        raise ValueError(
            f"Missing prediction columns: {sorted(missing)}"
        )

    required_pose_columns = {
        "compound_id",
        "hydrophobic_interactions",
        "aromatic_interactions",
    }

    missing = (
        required_pose_columns
        -
        set(poses.columns)
    )

    if missing:
        raise ValueError(
            f"Missing pose columns: {sorted(missing)}"
        )

    if not {
        "compound_id",
        "murcko_scaffold",
    }.issubset(metadata.columns):

        raise ValueError(
            "Metadata must contain compound_id and murcko_scaffold."
        )

    predictions = predictions[
        predictions["fold"].isin([3, 4])
    ].copy()

    predictions["label"] = predictions["label"].astype(int)
    predictions["fold"] = predictions["fold"].astype(int)

    if predictions["compound_id"].duplicated().any():
        raise ValueError(
            "Duplicate compound IDs in prediction cohort."
        )

    print("Extracting pose-level features...")

    pose_rows = []

    hydrophobic_nonempty = 0
    hydrophobic_residue_identified = 0

    aromatic_nonempty = 0
    aromatic_residue_identified = 0

    for row in poses.itertuples(index=False):

        hyd = hydrophobic_features(
            row.hydrophobic_interactions
        )

        arom = aromatic_features(
            row.aromatic_interactions
        )

        if hyd["hydrophobic_raw_pair_count"] > 0:
            hydrophobic_nonempty += 1

        if hyd["hydrophobic_unique_residue_count"] > 0:
            hydrophobic_residue_identified += 1

        if arom["aromatic_raw_interaction_count"] > 0:
            aromatic_nonempty += 1

        if arom["aromatic_unique_residue_count"] > 0:
            aromatic_residue_identified += 1

        pose_rows.append({
            "compound_id": row.compound_id,
            **hyd,
            **arom,
        })

    pose_features = pd.DataFrame(pose_rows)

    pose_features.to_csv(
        OUT_POSE,
        index=False
    )

    print("Aggregating compound-level features...")

    compound_features = aggregate_compounds(
        pose_features
    )

    compound_features.to_csv(
        OUT_COMPOUND,
        index=False
    )

    audit = pd.DataFrame([
        {
            "check": "pose_rows",
            "value": len(pose_features)
        },
        {
            "check": "hydrophobic_nonempty",
            "value": hydrophobic_nonempty
        },
        {
            "check": "hydrophobic_residue_identified",
            "value": hydrophobic_residue_identified
        },
        {
            "check": "aromatic_nonempty",
            "value": aromatic_nonempty
        },
        {
            "check": "aromatic_residue_identified",
            "value": aromatic_residue_identified
        },
        {
            "check": "prediction_compounds",
            "value": len(predictions)
        },
        {
            "check": "prediction_actives",
            "value": int(predictions["label"].sum())
        },
    ])

    audit.to_csv(
        OUT_AUDIT,
        index=False
    )


    # Join the exact same Model G evaluation cohort.
    # Prefer Murcko scaffold; use the existing Model G scaffold_group
    # only where Murcko metadata is absent.
    metadata_columns = ["compound_id"]

    if "murcko_scaffold" in metadata.columns:
        metadata_columns.append("murcko_scaffold")

    if "scaffold_group" in metadata.columns:
        metadata_columns.append("scaffold_group")

    meta_small = metadata[metadata_columns].copy()

    meta_small = meta_small.drop_duplicates(
        "compound_id"
    )

    if "murcko_scaffold" not in meta_small.columns:
        meta_small["murcko_scaffold"] = np.nan

    if "scaffold_group" in meta_small.columns:
        meta_small["murcko_scaffold"] = (
            meta_small["murcko_scaffold"]
            .replace("", np.nan)
            .fillna(meta_small["scaffold_group"])
        )

    data = predictions.merge(
        compound_features,
        on="compound_id",
        how="inner",
        validate="one_to_one"
    )

    data = data.merge(
        meta_small[["compound_id", "murcko_scaffold"]],
        on="compound_id",
        how="left",
        validate="one_to_one"
    )

    if len(data) != len(predictions):
        raise ValueError(
            "Compound merge lost records. "
            "Do not continue with a changed cohort."
        )

    missing_scaffolds = data["murcko_scaffold"].isna().sum()

    print(
        f"Missing scaffold assignments after fallback: "
        f"{missing_scaffolds}"
    )

    if missing_scaffolds:
        raise ValueError(
            "Some compounds lack both Murcko scaffold and "
            "scaffold_group metadata. Inspect those compounds "
            "before bootstrapping."
        )


    # Fill absent interaction counts/frequencies with zero.
    numeric_features = [
        col
        for col in compound_features.columns
        if col != "compound_id"
        and pd.api.types.is_numeric_dtype(
            compound_features[col]
        )
    ]

    data[numeric_features] = (
        data[numeric_features]
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0.0)
    )

    # -----------------------------------------------------
    # Rebuild and verify the exact Model G baseline.
    # -----------------------------------------------------

    print("Rebuilding Model G baseline...")

    baseline = fit_oof(
        data,
        BASE_FEATURES,
        "G_baseline"
    )

    stored = predictions[
        ["compound_id", "G_unweighted"]
    ]

    check = baseline.merge(
        stored,
        on="compound_id",
        validate="one_to_one"
    )

    max_difference = np.max(
        np.abs(
            check["score"] -
            check["G_unweighted"]
        )
    )

    correlation = check[
        ["score", "G_unweighted"]
    ].corr(method="spearman").iloc[0, 1]

    print(
        f"Baseline Spearman: {correlation:.12f}"
    )

    print(
        f"Baseline maximum score difference: "
        f"{max_difference:.12g}"
    )

    if (
        not np.isfinite(max_difference)
        or max_difference > 1e-6
    ):

        raise ValueError(
            "Model G reconstruction failed. "
            "No candidate models were evaluated."
        )

    # -----------------------------------------------------
    # Candidate feature families.
    # -----------------------------------------------------

    candidates = {

        "G_HYD_unique_atom_residue_pairs": [
            "hydrophobic_unique_ligand_atom_residue_pairs_mean",
        ],

        "G_HYD_unique_residue_count": [
            "hydrophobic_unique_residue_count_mean",
        ],

        "G_HYD_native_pocket": [
            "hydrophobic_native_residue_count_mean",
        ],

        "G_HYD_priority_pocket": [
            "hydrophobic_priority_residue_count_mean",
        ],

        "G_HYD_native_plus_priority": [
            "hydrophobic_native_residue_count_mean",
            "hydrophobic_priority_residue_count_mean",
        ],

        "G_HYD_residue_count_and_variability": [
            "hydrophobic_unique_residue_count_mean",
            "hydrophobic_unique_residue_count_std",
        ],

        "G_HYD_native_residue_profile": [
            "hydrophobic_contact_" +
            residue_column_name(residue) +
            "_pose_fraction"
            for residue in NATIVE_RESIDUES
        ],

        "G_AROMATIC_count_and_pose_fraction": [
            "aromatic_raw_interaction_count_mean",
            "aromatic_raw_interaction_count_pose_fraction",
        ],

        "G_AROMATIC_unique_residue_count": [
            "aromatic_unique_residue_count_mean",
        ],

        "G_AROMATIC_count_plus_residue_count": [
            "aromatic_raw_interaction_count_mean",
            "aromatic_unique_residue_count_mean",
        ],

        "G_HYD_residue_plus_AROMATIC": [
            "hydrophobic_unique_residue_count_mean",
            "aromatic_raw_interaction_count_mean",
            "aromatic_raw_interaction_count_pose_fraction",
        ],

        "G_HYD_native_plus_AROMATIC": [
            "hydrophobic_native_residue_count_mean",
            "aromatic_raw_interaction_count_mean",
            "aromatic_raw_interaction_count_pose_fraction",
        ],
    }

    predictions_out = [
        baseline.copy()
    ]

    metric_rows = []
    bootstrap_rows = []

    for evaluation, mask in [
        (
            "pooled_oof_3_4",
            np.ones(len(baseline), dtype=bool)
        ),
        (
            "fold3",
            baseline["fold"].to_numpy() == 3
        ),
        (
            "fold4",
            baseline["fold"].to_numpy() == 4
        ),
    ]:

        result = calculate_metrics(
            baseline.loc[mask, "label"],
            baseline.loc[mask, "score"]
        )

        metric_rows.append({
            "model": "G_baseline",
            "features": "",
            "evaluation": evaluation,
            **result,
        })

    print("Evaluating candidate models...")

    for model_name, extra_features in candidates.items():

        missing_features = [
            col
            for col in extra_features
            if col not in data.columns
        ]

        if missing_features:

            print(
                f"Skipping {model_name}: "
                f"missing {missing_features}"
            )

            continue

        constant_features = [
            col
            for col in extra_features
            if data[col].nunique(dropna=False) <= 1
        ]

        if constant_features:

            print(
                f"Skipping {model_name}: "
                f"constant features {constant_features}"
            )

            continue

        feature_columns = (
            BASE_FEATURES + extra_features
        )

        candidate = fit_oof(
            data,
            feature_columns,
            model_name
        )

        predictions_out.append(candidate)

        for evaluation, mask in [
            (
                "pooled_oof_3_4",
                np.ones(len(candidate), dtype=bool)
            ),
            (
                "fold3",
                candidate["fold"].to_numpy() == 3
            ),
            (
                "fold4",
                candidate["fold"].to_numpy() == 4
            ),
        ]:

            result = calculate_metrics(
                candidate.loc[mask, "label"],
                candidate.loc[mask, "score"]
            )

            metric_rows.append({
                "model": model_name,
                "features": ";".join(extra_features),
                "evaluation": evaluation,
                **result,
            })

        # Paired scaffold bootstrap against the frozen G baseline.
        boot = scaffold_bootstrap(
            baseline,
            candidate
        )

        delta_auc = (
            roc_auc_score(
                candidate["label"],
                candidate["score"]
            )
            -
            roc_auc_score(
                baseline["label"],
                baseline["score"]
            )
        )

        delta_ap = (
            average_precision_score(
                candidate["label"],
                candidate["score"]
            )
            -
            average_precision_score(
                baseline["label"],
                baseline["score"]
            )
        )

        bootstrap_rows.append({
            "model": model_name,
            "features": ";".join(extra_features),
            "delta_auc_point": delta_auc,
            "delta_ap_point": delta_ap,
            **boot,
        })

        print(
            f"{model_name}: "
            f"Delta AUC={delta_auc:+.4f}; "
            f"Delta AP={delta_ap:+.4f}"
        )

    # -----------------------------------------------------
    # Save outputs.
    # -----------------------------------------------------

    pd.concat(
        predictions_out,
        ignore_index=True
    ).to_csv(
        OUT_PRED,
        index=False
    )

    pd.DataFrame(metric_rows).to_csv(
        OUT_METRICS,
        index=False
    )

    pd.DataFrame(bootstrap_rows).to_csv(
        OUT_BOOT,
        index=False
    )

    print("\nSTRUCTURAL FEATURE PARSE AUDIT")

    print(
        audit.to_string(index=False)
    )

    print("\nMATCHED COHORT")

    print(
        f"Compounds: {len(data)}"
    )

    print(
        f"Actives: {int(data['label'].sum())}"
    )

    print(
        f"Decoys: {int((data['label'] == 0).sum())}"
    )

    print(
        f"Scaffolds: {data['murcko_scaffold'].nunique()}"
    )

    print("\nMODEL METRICS")

    print(
        pd.DataFrame(metric_rows).to_string(index=False)
    )

    print("\nPAIRED SCAFFOLD BOOTSTRAP")

    print(
        pd.DataFrame(bootstrap_rows).to_string(index=False)
    )

    print("\nOUTPUT FILES")

    for file in (
        OUT_POSE,
        OUT_COMPOUND,
        OUT_AUDIT,
        OUT_METRICS,
        OUT_PRED,
        OUT_BOOT,
    ):

        print(file.relative_to(ROOT))

    print(
        "\nAnalysis complete. "
        "Original Model G and source files were not modified."
    )


if __name__ == "__main__":
    main()
