
#!/usr/bin/env python
"""
Model G structural-interaction feature exploration.

Uses reciprocal folds 3 and 4 only.
Reconstructs and verifies the original Model G baseline before testing
structural features.

No changes are made to the original Model G files.
"""

from pathlib import Path
from itertools import combinations
import ast
import json
import re
import warnings

import numpy as np
import pandas as pd

from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression


# ----------------------------- CONFIGURATION -----------------------------

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "scripts" / "common.py").exists())
REPORTS = ROOT / "reports"
DOCKING = ROOT / "docking" / "results"

ABCD_FILE = REPORTS / "model_comparison_ABCD.csv"
VSD_FILE = DOCKING / "vsd_7CR1_scores.csv"
G_PRED_FILE = REPORTS / "model_G_class_weight_predictions.csv"
POSE_FILE = REPORTS / "structural_interaction_fingerprints_pose_level.csv"

N_BOOTSTRAP = 2000
RANDOM_SEED = 2026
FOLDS = (3, 4)

EXPECTED_N = 1059
EXPECTED_ACTIVES = 97

BASE_FEATURES = [
    "similarity",
    "pore_favorable",
    "ser303_feature",
    "multipose_fraction",
    "vsd_favorable",
]

NATIVE_RESIDUES = [
    "A:GLY239", "A:LEU243", "A:LEU272", "A:LEU312",
    "A:PHE240", "A:PHE305", "A:PRO308", "A:TRP236",
    "B:ILE300", "B:LEU299", "B:PHE304", "B:SER303",
    "D:PHE104",
]

PRIORITY_RESIDUES = [
    "B:PHE304", "A:LEU312", "A:PHE305",
    "B:SER303", "B:LEU299", "A:TRP236",
]

RESIDUE_RE = re.compile(
    r"(?P<chain>[A-Za-z0-9])\s*:\s*"
    r"(?P<resname>[A-Za-z]{3})\s*"
    r"(?P<resnum>-?\d+)"
)

OUTPUT_PREFIX = "structural_feature_exploration_v4"


# ------------------------------- UTILITIES -------------------------------

def require_file(path):
    if not path.exists():
        raise FileNotFoundError(f"Required input file not found: {path}")


def parse_nested(value):
    """Parse JSON/Python-literal CSV cells."""
    if value is None:
        return None

    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass

    if isinstance(value, (list, dict, tuple, set)):
        return value

    text = str(value).strip()

    if not text or text.lower() in {"nan", "none", "null"}:
        return None

    for parser in (json.loads, ast.literal_eval):
        try:
            return parser(text)
        except Exception:
            pass

    return text


def residue_token(value):
    """Normalize residue strings or [chain, residue name, number] triplets."""
    if value is None:
        return None

    if isinstance(value, (list, tuple)) and len(value) >= 3:
        chain, resname, resnum = value[:3]

        if (
            isinstance(chain, str)
            and isinstance(resname, str)
            and len(resname.strip()) == 3
        ):
            try:
                number = int(resnum)
                return (
                    f"{chain.strip().upper()}:"
                    f"{resname.strip().upper()}{number}"
                )
            except (TypeError, ValueError):
                pass

    match = RESIDUE_RE.search(str(value))

    if not match:
        return None

    return (
        f"{match.group('chain').upper()}:"
        f"{match.group('resname').upper()}"
        f"{match.group('resnum')}"
    )


def collect_residues(obj):
    """
    Recursively identify residues in interaction records.

    Supports:
      A:PHE240
      [A, PHE, 240]
      dictionaries containing protein_residue/residue fields
      nested lists and dictionaries
    """
    found = set()

    def walk(item):
        if item is None:
            return

        if isinstance(item, (list, tuple)):
            token = residue_token(item)

            if token:
                found.add(token)
                return

            for value in item:
                walk(value)

        elif isinstance(item, dict):
            preferred_keys = {
                "protein_residue",
                "residue",
                "residue_id",
                "protein_residue_id",
                "protein",
            }

            for key, value in item.items():
                if str(key).lower() in preferred_keys:
                    token = residue_token(value)

                    if token:
                        found.add(token)

            for key, value in item.items():
                token = residue_token(key)

                if token:
                    found.add(token)

                walk(value)

        elif isinstance(item, str):
            for match in RESIDUE_RE.finditer(item):
                found.add(
                    f"{match.group('chain').upper()}:"
                    f"{match.group('resname').upper()}"
                    f"{match.group('resnum')}"
                )

    walk(obj)
    return found


def interaction_count(value):
    parsed = parse_nested(value)

    if parsed is None:
        return np.nan

    if isinstance(parsed, (list, tuple, set, dict)):
        return float(len(parsed))

    return np.nan


def safe_mean(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    return float(values.mean()) if len(values) else np.nan


def safe_max(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    return float(values.max()) if len(values) else np.nan


def safe_std(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    return float(values.std(ddof=0)) if len(values) else np.nan


def jaccard(a, b):
    union = a | b

    if not union:
        return np.nan

    return len(a & b) / len(union)


def mean_pairwise_jaccard(sets):
    if len(sets) < 2:
        return np.nan

    values = [
        jaccard(a, b)
        for a, b in combinations(sets, 2)
    ]

    values = [v for v in values if np.isfinite(v)]

    return float(np.mean(values)) if values else np.nan


def build_model():
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(
            solver="liblinear",
            max_iter=5000,
            random_state=2026,
        ),
    )


def ef_at_fraction(y, scores, fraction):
    y = np.asarray(y, dtype=int)
    scores = np.asarray(scores, dtype=float)

    n_top = max(1, int(np.ceil(len(y) * fraction)))
    order = np.argsort(-scores, kind="mergesort")[:n_top]

    prevalence = y.mean()

    if prevalence == 0:
        return np.nan

    return float(y[order].mean() / prevalence)


def metrics_for(y, scores):
    return {
        "n": int(len(y)),
        "actives": int(np.sum(y)),
        "prevalence": float(np.mean(y)),
        "roc_auc": float(roc_auc_score(y, scores)),
        "average_precision": float(
            average_precision_score(y, scores)
        ),
        "ef1_percent": ef_at_fraction(y, scores, 0.01),
        "ef5_percent": ef_at_fraction(y, scores, 0.05),
    }


# -------------------------- POSE FEATURE EXTRACTION -----------------------

def extract_pose_features(pose_df):
    required = {
        "compound_id",
        "pose_index",
        "hydrophobic_interactions",
        "contact_residues_le4A",
        "contact_residues_le5A",
        "aromatic_interactions",
    }

    missing = sorted(required - set(pose_df.columns))

    if missing:
        raise ValueError(
            "Pose fingerprint file lacks required columns: "
            + ", ".join(missing)
        )

    # Accommodate both column names used by extractor versions.
    if "cation_pi" not in pose_df.columns:
        if "cation_pi_interactions" in pose_df.columns:
            pose_df = pose_df.rename(
                columns={
                    "cation_pi_interactions": "cation_pi"
                }
            )

    if "salt_bridges" not in pose_df.columns:
        pose_df["salt_bridges"] = None

    if "cation_pi" not in pose_df.columns:
        pose_df["cation_pi"] = None

    has_hbonds = "hydrogen_bonds" in pose_df.columns

    rows = []

    audit = {
        "hydrophobic_nonempty": 0,
        "hydrophobic_residue_identifiable": 0,
        "hydrophobic_atom_residue_pairs_identifiable": 0,
        "aromatic_nonempty": 0,
        "aromatic_residue_identified": 0,
        "hbond_nonempty": 0,
        "salt_bridge_nonempty": 0,
        "cation_pi_nonempty": 0,
    }

    for _, row in pose_df.iterrows():
        hydro = parse_nested(row["hydrophobic_interactions"])
        aromatic = parse_nested(row["aromatic_interactions"])
        contacts4 = parse_nested(row["contact_residues_le4A"])
        contacts5 = parse_nested(row["contact_residues_le5A"])
        salt = parse_nested(row["salt_bridges"])
        cation_pi = parse_nested(row["cation_pi"])

        hbonds = (
            parse_nested(row["hydrogen_bonds"])
            if has_hbonds else None
        )

        h_count = interaction_count(row["hydrophobic_interactions"])
        a_count = interaction_count(row["aromatic_interactions"])
        s_count = interaction_count(row["salt_bridges"])
        cp_count = interaction_count(row["cation_pi"])

        hb_count = (
            interaction_count(row["hydrogen_bonds"])
            if has_hbonds else np.nan
        )

        h_residues = collect_residues(hydro)
        a_residues = collect_residues(aromatic)
        hb_residues = collect_residues(hbonds)

        c4 = collect_residues(contacts4)
        c5 = collect_residues(contacts5)

        # Parse the actual hydrophobic record schema.
        hydro_pairs = set()
        hydro_ligand_atoms = set()
        hydro_distances = []

        if isinstance(hydro, (list, tuple)):
            for item in hydro:
                if not isinstance(item, dict):
                    continue

                residue = residue_token(
                    item.get("protein_residue")
                )

                ligand_atom = item.get("ligand_atom_index")

                if residue is not None:
                    h_residues.add(residue)

                    if ligand_atom is not None:
                        hydro_pairs.add(
                            (str(ligand_atom), residue)
                        )

                if ligand_atom is not None:
                    hydro_ligand_atoms.add(str(ligand_atom))

                try:
                    distance = float(item.get("distance_A"))

                    if np.isfinite(distance):
                        hydro_distances.append(distance)

                except (TypeError, ValueError):
                    pass

        if h_count is not None and np.isfinite(h_count) and h_count > 0:
            audit["hydrophobic_nonempty"] += 1

        if h_residues:
            audit["hydrophobic_residue_identifiable"] += 1

        if hydro_pairs:
            audit[
                "hydrophobic_atom_residue_pairs_identifiable"
            ] += 1

        if a_count is not None and np.isfinite(a_count) and a_count > 0:
            audit["aromatic_nonempty"] += 1

        if a_residues:
            audit["aromatic_residue_identified"] += 1

        if hb_count is not None and np.isfinite(hb_count) and hb_count > 0:
            audit["hbond_nonempty"] += 1

        if s_count is not None and np.isfinite(s_count) and s_count > 0:
            audit["salt_bridge_nonempty"] += 1

        if cp_count is not None and np.isfinite(cp_count) and cp_count > 0:
            audit["cation_pi_nonempty"] += 1

        out = {
            "compound_id": str(row["compound_id"]),
            "pose_index": row["pose_index"],

            "hydrophobic_count": h_count,
            "aromatic_count": a_count,
            "salt_bridge_count": s_count,
            "cation_pi_count": cp_count,
            "hbond_count": hb_count,

            "hydrophobic_unique_atom_residue_pairs": len(hydro_pairs),
            "hydrophobic_unique_ligand_atoms": len(hydro_ligand_atoms),
            "hydrophobic_unique_residue_count": len(h_residues),
            "hydrophobic_distance_mean": safe_mean(hydro_distances),
            "hydrophobic_distance_min": (
                min(hydro_distances) if hydro_distances else np.nan
            ),

            "aromatic_unique_residue_count": len(a_residues),
            "hbond_unique_residue_count": len(hb_residues),

            "contact_count_le4A": (
                float(len(c4)) if contacts4 is not None else np.nan
            ),
            "contact_count_le5A": (
                float(len(c5)) if contacts5 is not None else np.nan
            ),

            "native_contact_count_le4A": (
                float(len(c4 & set(NATIVE_RESIDUES)))
                if contacts4 is not None else np.nan
            ),
            "native_contact_count_le5A": (
                float(len(c5 & set(NATIVE_RESIDUES)))
                if contacts5 is not None else np.nan
            ),

            "_contacts4": c4,
            "_contacts5": c5,
            "_hydro_residues": h_residues,
            "_aromatic_residues": a_residues,
            "_hbond_residues": hb_residues,
        }

        for residue in NATIVE_RESIDUES:
            safe_name = residue.replace(":", "_")

            out[f"hydrophobic_native_{safe_name}"] = (
                float(residue in h_residues)
                if hydro is not None else np.nan
            )

        for residue in PRIORITY_RESIDUES:
            safe_name = residue.replace(":", "_")

            out[f"contact_{safe_name}_le4A"] = (
                float(residue in c4)
                if contacts4 is not None else np.nan
            )

            out[f"contact_{safe_name}_le5A"] = (
                float(residue in c5)
                if contacts5 is not None else np.nan
            )

            out[f"hydrophobic_{safe_name}"] = (
                float(residue in h_residues)
                if hydro is not None else np.nan
            )

        rows.append(out)

    features = pd.DataFrame(rows)

    features = features.sort_values(
        ["compound_id", "pose_index"],
        kind="mergesort",
    ).reset_index(drop=True)

    return features, audit


# ----------------------- COMPOUND FEATURE AGGREGATION ---------------------

def aggregate_compound_features(pose_features):
    rows = []

    for compound_id, group in pose_features.groupby(
        "compound_id",
        sort=False,
    ):
        def arr(column):
            return group[column].to_numpy(dtype=float)

        def pose_fraction(column):
            values = arr(column)
            valid = np.isfinite(values)

            return (
                float(np.mean(values[valid] > 0))
                if valid.any() else np.nan
            )

        out = {
            "compound_id": compound_id,
            "n_pose_records": len(group),

            "hydrophobic_count_mean": safe_mean(
                arr("hydrophobic_count")
            ),
            "hydrophobic_count_max": safe_max(
                arr("hydrophobic_count")
            ),
            "hydrophobic_count_std": safe_std(
                arr("hydrophobic_count")
            ),
            "hydrophobic_pose_fraction": pose_fraction(
                "hydrophobic_count"
            ),

            "hydrophobic_unique_atom_residue_pairs_mean": safe_mean(
                arr("hydrophobic_unique_atom_residue_pairs")
            ),
            "hydrophobic_unique_ligand_atoms_mean": safe_mean(
                arr("hydrophobic_unique_ligand_atoms")
            ),
            "hydrophobic_unique_residue_count_mean": safe_mean(
                arr("hydrophobic_unique_residue_count")
            ),
            "hydrophobic_unique_residue_count_std": safe_std(
                arr("hydrophobic_unique_residue_count")
            ),
            "hydrophobic_distance_mean": safe_mean(
                arr("hydrophobic_distance_mean")
            ),
            "hydrophobic_distance_min_mean": safe_mean(
                arr("hydrophobic_distance_min")
            ),

            "aromatic_count_mean": safe_mean(
                arr("aromatic_count")
            ),
            "aromatic_count_max": safe_max(
                arr("aromatic_count")
            ),
            "aromatic_count_std": safe_std(
                arr("aromatic_count")
            ),
            "aromatic_pose_fraction": pose_fraction(
                "aromatic_count"
            ),
            "aromatic_unique_residue_count_mean": safe_mean(
                arr("aromatic_unique_residue_count")
            ),
            "aromatic_unique_residue_count_std": safe_std(
                arr("aromatic_unique_residue_count")
            ),

            "hbond_count_mean": safe_mean(
                arr("hbond_count")
            ),
            "hbond_count_max": safe_max(
                arr("hbond_count")
            ),
            "hbond_count_std": safe_std(
                arr("hbond_count")
            ),
            "hbond_pose_fraction": pose_fraction(
                "hbond_count"
            ),
            "hbond_unique_residue_count_mean": safe_mean(
                arr("hbond_unique_residue_count")
            ),

            "contact_count_le4A_mean": safe_mean(
                arr("contact_count_le4A")
            ),
            "contact_count_le5A_mean": safe_mean(
                arr("contact_count_le5A")
            ),
            "native_contact_count_le4A_mean": safe_mean(
                arr("native_contact_count_le4A")
            ),
            "native_contact_count_le5A_mean": safe_mean(
                arr("native_contact_count_le5A")
            ),

            "contact_pose_consistency_le4A": mean_pairwise_jaccard(
                group["_contacts4"].tolist()
            ),
            "contact_pose_consistency_le5A": mean_pairwise_jaccard(
                group["_contacts5"].tolist()
            ),
            "hydrophobic_residue_pose_consistency": mean_pairwise_jaccard(
                group["_hydro_residues"].tolist()
            ),
            "aromatic_residue_pose_consistency": mean_pairwise_jaccard(
                group["_aromatic_residues"].tolist()
            ),
            "hbond_residue_pose_consistency": mean_pairwise_jaccard(
                group["_hbond_residues"].tolist()
            ),

            "salt_bridge_count_mean": safe_mean(
                arr("salt_bridge_count")
            ),
            "cation_pi_count_mean": safe_mean(
                arr("cation_pi_count")
            ),
        }

        for residue in NATIVE_RESIDUES:
            safe_name = residue.replace(":", "_")
            column = f"hydrophobic_native_{safe_name}"

            out[f"hydrophobic_freq_{safe_name}"] = safe_mean(
                arr(column)
            )

        for residue in PRIORITY_RESIDUES:
            safe_name = residue.replace(":", "_")

            out[f"contact_freq_{safe_name}_le4A"] = safe_mean(
                arr(f"contact_{safe_name}_le4A")
            )

            out[f"contact_freq_{safe_name}_le5A"] = safe_mean(
                arr(f"contact_{safe_name}_le5A")
            )

            out[f"hydrophobic_freq_{safe_name}"] = safe_mean(
                arr(f"hydrophobic_{safe_name}")
            )

        rows.append(out)

    return pd.DataFrame(rows)


# ---------------------------- FEATURE AUDIT -------------------------------

def build_feature_audit(compound_features):
    rows = []

    numeric = compound_features.select_dtypes(
        include=[np.number]
    )

    for column in numeric.columns:
        values = numeric[column].to_numpy(dtype=float)
        finite = values[np.isfinite(values)]

        rows.append({
            "feature": column,
            "n_compounds": len(values),
            "n_nonmissing": len(finite),
            "missing_fraction": (
                1 - len(finite) / len(values)
                if len(values) else np.nan
            ),
            "n_unique": int(len(np.unique(finite))),
            "mean": safe_mean(finite),
            "std": safe_std(finite),
            "minimum": (
                float(np.min(finite)) if len(finite) else np.nan
            ),
            "maximum": (
                float(np.max(finite)) if len(finite) else np.nan
            ),
            "zero_fraction": (
                float(np.mean(finite == 0))
                if len(finite) else np.nan
            ),
        })

    return pd.DataFrame(rows)


# ----------------------- MODEL G BASELINE RECONSTRUCTION ------------------

def load_and_reconstruct_baseline():
    for path in (ABCD_FILE, VSD_FILE, G_PRED_FILE):
        require_file(path)

    abcd = pd.read_csv(ABCD_FILE)
    vsd = pd.read_csv(VSD_FILE)
    stored = pd.read_csv(G_PRED_FILE)

    required_abcd = {
        "compound_id", "kind", "fold", "label", "similarity",
        "vina_score", "ser303_feature", "multipose_fraction",
    }

    missing = sorted(required_abcd - set(abcd.columns))

    if missing:
        raise ValueError(
            "ABCD input missing columns: " + ", ".join(missing)
        )

    required_vsd = {
        "compound_id", "fold", "vina_score", "status"
    }

    missing = sorted(required_vsd - set(vsd.columns))

    if missing:
        raise ValueError(
            "VSD input missing columns: " + ", ".join(missing)
        )

    required_stored = {
        "compound_id", "fold", "label",
        "G_unweighted", "scaffold_group",
    }

    missing = sorted(required_stored - set(stored.columns))

    if missing:
        raise ValueError(
            "Stored Model G predictions missing columns: "
            + ", ".join(missing)
        )

    for frame in (abcd, vsd, stored):
        frame["compound_id"] = frame["compound_id"].astype(str)

    abcd = abcd.loc[abcd["fold"].isin(FOLDS)].copy()

    vsd = vsd.loc[
        vsd["fold"].isin(FOLDS)
        & (vsd["status"] == "ok")
    ].copy()

    stored = stored.loc[
        stored["fold"].isin(FOLDS)
    ].copy()

    if abcd["compound_id"].duplicated().any():
        raise ValueError("ABCD file has duplicate compound IDs.")

    if vsd["compound_id"].duplicated().any():
        raise ValueError("VSD file has duplicate compound IDs.")

    if stored["compound_id"].duplicated().any():
        raise ValueError("Stored Model G file has duplicate compound IDs.")

    vsd = vsd[
        ["compound_id", "fold", "vina_score"]
    ].rename(
        columns={
            "vina_score": "vsd_vina_score",
            "fold": "fold_vsd",
        }
    )

    merged = abcd.merge(
        vsd,
        on="compound_id",
        how="inner",
        validate="one_to_one",
    )

    if not (merged["fold"] == merged["fold_vsd"]).all():
        raise ValueError("Fold mismatch between ABCD and VSD inputs.")

    merged["pore_favorable"] = -pd.to_numeric(
        merged["vina_score"],
        errors="coerce",
    )

    merged["vsd_favorable"] = -pd.to_numeric(
        merged["vsd_vina_score"],
        errors="coerce",
    )

    stored_cols = stored[
        [
            "compound_id",
            "fold",
            "label",
            "G_unweighted",
            "scaffold_group",
        ]
    ].rename(
        columns={
            "fold": "fold_stored",
            "label": "label_stored",
        }
    )

    merged = merged.merge(
        stored_cols,
        on="compound_id",
        how="inner",
        validate="one_to_one",
    )

    if not (merged["fold"] == merged["fold_stored"]).all():
        raise ValueError("Fold mismatch with stored Model G predictions.")

    if not (
        merged["label"].astype(int)
        == merged["label_stored"].astype(int)
    ).all():
        raise ValueError("Label mismatch with stored Model G predictions.")

    merged = merged.drop(
        columns=["fold_vsd", "fold_stored", "label_stored"]
    )

    merged = merged.dropna(
        subset=BASE_FEATURES + [
            "label",
            "G_unweighted",
            "scaffold_group",
        ]
    ).copy()

    merged["label"] = merged["label"].astype(int)
    merged["fold"] = merged["fold"].astype(int)

    if len(merged) != EXPECTED_N:
        raise ValueError(
            f"Expected {EXPECTED_N} matched compounds; "
            f"found {len(merged)}."
        )

    if int(merged["label"].sum()) != EXPECTED_ACTIVES:
        raise ValueError(
            f"Expected {EXPECTED_ACTIVES} actives; "
            f"found {int(merged['label'].sum())}."
        )

    if merged["compound_id"].duplicated().any():
        raise ValueError("Duplicate IDs in baseline cohort.")

    # Reconstruct reciprocal-fold OOF Model G.
    merged["G_reconstructed"] = np.nan

    for fold in FOLDS:
        train = merged.loc[merged["fold"] != fold]
        test = merged.loc[merged["fold"] == fold]

        model = build_model()

        model.fit(
            train[BASE_FEATURES],
            train["label"],
        )

        merged.loc[test.index, "G_reconstructed"] = (
            model.predict_proba(test[BASE_FEATURES])[:, 1]
        )

    difference = (
        merged["G_reconstructed"]
        - merged["G_unweighted"]
    ).abs()

    rho = spearmanr(
        merged["G_reconstructed"],
        merged["G_unweighted"],
    ).statistic

    print("\nModel G baseline reproduction")
    print("Matched compounds:", len(merged))
    print("Active compounds:", int(merged["label"].sum()))
    print("Scaffold groups:", merged["scaffold_group"].nunique())
    print("Spearman:", rho)
    print("Maximum absolute score difference:", difference.max())

    if not np.isfinite(rho) or rho < 0.999999:
        raise ValueError("Model G ranking reproduction failed.")

    if difference.max() > 1e-10:
        raise ValueError("Model G score reproduction failed.")

    return merged


# ---------------------------- CANDIDATE MODELS ----------------------------

CANDIDATES = {
    "G_HYD_unique_atom_residue_pairs": [
        "hydrophobic_unique_atom_residue_pairs_mean",
    ],

    "G_HYD_unique_ligand_atoms": [
        "hydrophobic_unique_ligand_atoms_mean",
    ],

    "G_HYD_unique_residues": [
        "hydrophobic_unique_residue_count_mean",
    ],

    "G_HYD_residue_count_and_variability": [
        "hydrophobic_unique_residue_count_mean",
        "hydrophobic_unique_residue_count_std",
    ],

    "G_HYD_distance": [
        "hydrophobic_distance_mean",
        "hydrophobic_distance_min_mean",
    ],

    "G_HYD_residue_pose_consistency": [
        "hydrophobic_residue_pose_consistency",
    ],

    "G_AROMATIC_count_and_pose_fraction": [
        "aromatic_count_mean",
        "aromatic_pose_fraction",
    ],

    "G_AROMATIC_unique_residue_count": [
        "aromatic_unique_residue_count_mean",
    ],

    "G_AROMATIC_count_plus_residue_count": [
        "aromatic_count_mean",
        "aromatic_unique_residue_count_mean",
    ],

    "G_HB_count_and_persistence": [
        "hbond_count_mean",
        "hbond_pose_fraction",
    ],

    "G_HB_count_variability": [
        "hbond_count_mean",
        "hbond_count_std",
    ],

    "G_HYD_AROM_unique": [
        "hydrophobic_unique_atom_residue_pairs_mean",
        "aromatic_count_mean",
        "aromatic_unique_residue_count_mean",
    ],

    "G_HYD_AROM_HB": [
        "hydrophobic_unique_atom_residue_pairs_mean",
        "aromatic_count_mean",
        "aromatic_unique_residue_count_mean",
        "hbond_count_mean",
    ],

    "G_HYD_AROM_contact": [
        "hydrophobic_unique_atom_residue_pairs_mean",
        "aromatic_count_mean",
        "aromatic_unique_residue_count_mean",
        "contact_count_le4A_mean",
    ],

    "G_COMPACT_new_features": [
        "hydrophobic_unique_atom_residue_pairs_mean",
        "aromatic_count_mean",
        "aromatic_pose_fraction",
        "hbond_count_mean",
    ],
}


def evaluate_candidates(data):
    metric_rows = []

    prediction_table = data[
        [
            "compound_id",
            "fold",
            "label",
            "scaffold_group",
            "G_unweighted",
        ]
    ].copy()

    for name, feature_cols in CANDIDATES.items():
        missing = [
            col for col in feature_cols
            if col not in data.columns
        ]

        if missing:
            print(
                f"Skipping {name}; missing features: {missing}"
            )
            continue

        # Complete-case evaluation for each candidate. This prevents
        # silent imputation and keeps the tested cohort explicit.
        valid = data.dropna(
            subset=feature_cols
        ).copy()

        if len(valid) != len(data):
            print(
                f"Skipping {name}: "
                f"{len(data) - len(valid)} compounds have missing features."
            )
            continue

        if valid["label"].nunique() != 2:
            continue

        candidate_scores = np.full(
            len(valid),
            np.nan,
            dtype=float,
        )

        index_to_position = {
            idx: pos for pos, idx in enumerate(valid.index)
        }

        for fold in FOLDS:
            train = valid.loc[valid["fold"] != fold]
            test = valid.loc[valid["fold"] == fold]

            model = build_model()

            model.fit(
                train[BASE_FEATURES + feature_cols],
                train["label"],
            )

            probabilities = model.predict_proba(
                test[BASE_FEATURES + feature_cols]
            )[:, 1]

            for idx, probability in zip(
                test.index,
                probabilities,
            ):
                candidate_scores[
                    index_to_position[idx]
                ] = probability

        if not np.isfinite(candidate_scores).all():
            raise ValueError(
                f"Incomplete OOF scores for candidate {name}."
            )

        valid_y = valid["label"].to_numpy(dtype=int)

        pooled = metrics_for(valid_y, candidate_scores)

        metric_rows.append({
            "candidate": name,
            "fold": "pooled",
            "features": ";".join(feature_cols),
            **pooled,
        })

        for fold in FOLDS:
            mask = valid["fold"].to_numpy() == fold

            fold_metrics = metrics_for(
                valid_y[mask],
                candidate_scores[mask],
            )

            metric_rows.append({
                "candidate": name,
                "fold": fold,
                "features": ";".join(feature_cols),
                **fold_metrics,
            })

        prediction_table.loc[
            valid.index,
            name
        ] = candidate_scores

    # Baseline metrics on the same 1,059-compound cohort.
    baseline = data["G_unweighted"].to_numpy(dtype=float)
    y = data["label"].to_numpy(dtype=int)

    metric_rows.append({
        "candidate": "Model_G_baseline",
        "fold": "pooled",
        "features": ";".join(BASE_FEATURES),
        **metrics_for(y, baseline),
    })

    for fold in FOLDS:
        mask = data["fold"].to_numpy() == fold

        metric_rows.append({
            "candidate": "Model_G_baseline",
            "fold": fold,
            "features": ";".join(BASE_FEATURES),
            **metrics_for(y[mask], baseline[mask]),
        })

    return (
        pd.DataFrame(metric_rows),
        prediction_table,
    )


# --------------------------- SCAFFOLD BOOTSTRAP ---------------------------

def scaffold_bootstrap(
    data,
    baseline_scores,
    candidate_scores,
    n_boot=N_BOOTSTRAP,
    seed=RANDOM_SEED,
):
    rng = np.random.default_rng(seed)

    y = data["label"].to_numpy(dtype=int)
    scaffolds = data["scaffold_group"].astype(str).to_numpy()

    unique_scaffolds = np.unique(scaffolds)

    auc_deltas = []
    ap_deltas = []

    for _ in range(n_boot):
        sampled = rng.choice(
            unique_scaffolds,
            size=len(unique_scaffolds),
            replace=True,
        )

        sampled_indices = []

        for scaffold in sampled:
            sampled_indices.extend(
                np.where(scaffolds == scaffold)[0].tolist()
            )

        idx = np.asarray(sampled_indices, dtype=int)
        yb = y[idx]

        if len(np.unique(yb)) < 2:
            continue

        auc_deltas.append(
            roc_auc_score(yb, candidate_scores[idx])
            - roc_auc_score(yb, baseline_scores[idx])
        )

        ap_deltas.append(
            average_precision_score(yb, candidate_scores[idx])
            - average_precision_score(yb, baseline_scores[idx])
        )

    def summarize(values):
        values = np.asarray(values, dtype=float)

        if not len(values):
            return {
                "mean_delta": np.nan,
                "ci95_low": np.nan,
                "ci95_high": np.nan,
                "valid_replicates": 0,
            }

        return {
            "mean_delta": float(np.mean(values)),
            "ci95_low": float(np.quantile(values, 0.025)),
            "ci95_high": float(np.quantile(values, 0.975)),
            "valid_replicates": int(len(values)),
        }

    auc = summarize(auc_deltas)
    ap = summarize(ap_deltas)

    return auc, ap


def run_all_bootstraps(data, prediction_table):
    rows = []

    baseline = data["G_unweighted"].to_numpy(dtype=float)

    for candidate in CANDIDATES:
        if candidate not in prediction_table.columns:
            continue

        scores = prediction_table[candidate].to_numpy(dtype=float)

        if not np.isfinite(scores).all():
            continue

        auc, ap = scaffold_bootstrap(
            data,
            baseline,
            scores,
        )

        rows.append({
            "candidate": candidate,
            "delta_auc": auc["mean_delta"],
            "delta_auc_ci95_low": auc["ci95_low"],
            "delta_auc_ci95_high": auc["ci95_high"],
            "delta_ap": ap["mean_delta"],
            "delta_ap_ci95_low": ap["ci95_low"],
            "delta_ap_ci95_high": ap["ci95_high"],
            "valid_replicates": min(
                auc["valid_replicates"],
                ap["valid_replicates"],
            ),
        })

    return pd.DataFrame(rows)


# ---------------------------------- MAIN ----------------------------------

def main():
    REPORTS.mkdir(parents=True, exist_ok=True)

    print("Loading structural interaction fingerprint poses...")

    require_file(POSE_FILE)

    poses = pd.read_csv(POSE_FILE)

    print("Pose rows:", len(poses))
    print("Pose compounds:", poses["compound_id"].nunique())

    pose_features, format_audit = extract_pose_features(poses)

    print("\nInteraction record format audit:")

    for key, value in format_audit.items():
        print(f"{key}: {value}")

    # Critical aromatic parsing validation.
    aromatic_total = format_audit["aromatic_nonempty"]
    aromatic_identified = format_audit[
        "aromatic_residue_identified"
    ]

    print("\nAromatic residue parsing diagnostic:")
    print("Aromatic records with interactions:", aromatic_total)
    print("Aromatic records with identified residues:", aromatic_identified)

    if aromatic_total > 0:
        recovery = aromatic_identified / aromatic_total
        print(f"Aromatic residue recovery: {recovery:.1%}")

        if recovery < 0.90:
            raise ValueError(
                "Aromatic residue parsing recovery is below 90%. "
                "Do not interpret aromatic residue features."
            )

    # Save pose-level feature table without temporary set objects.
    pose_output = REPORTS / f"{OUTPUT_PREFIX}_pose_features.csv"

    public_pose = pose_features.drop(
        columns=[
            "_contacts4",
            "_contacts5",
            "_hydro_residues",
            "_aromatic_residues",
            "_hbond_residues",
        ],
        errors="ignore",
    )

    public_pose.to_csv(pose_output, index=False)
    print("\nSaved:", pose_output)

    # Aggregate compound-level features.
    print("\nAggregating compound-level features...")

    compound_features = aggregate_compound_features(
        pose_features
    )

    compound_output = (
        REPORTS / f"{OUTPUT_PREFIX}_compound_features.csv"
    )

    compound_features.to_csv(
        compound_output,
        index=False,
    )

    print("Saved:", compound_output)

    # Feature distribution audit.
    feature_audit = build_feature_audit(
        compound_features
    )

    audit_output = (
        REPORTS / f"{OUTPUT_PREFIX}_feature_audit.csv"
    )

    feature_audit.to_csv(
        audit_output,
        index=False,
    )

    print("Saved:", audit_output)

    # Reconstruct original Model G and verify exact reproduction.
    print("\nLoading and reproducing Model G...")

    baseline_data = load_and_reconstruct_baseline()

    # Merge the structural features into the locked cohort.
    baseline_data = baseline_data.merge(
        compound_features,
        on="compound_id",
        how="inner",
        validate="one_to_one",
    )

    if len(baseline_data) != EXPECTED_N:
        raise ValueError(
            "Structural feature merge changed the matched cohort: "
            f"{len(baseline_data)} compounds."
        )

    if baseline_data["compound_id"].duplicated().any():
        raise ValueError(
            "Duplicate compound IDs after structural feature merge."
        )

    print("\nStructural feature cohort:")
    print("Compounds:", len(baseline_data))
    print("Actives:", int(baseline_data["label"].sum()))
    print("Decoys:", int((baseline_data["label"] == 0).sum()))
    print("Folds:")
    print(baseline_data["fold"].value_counts().sort_index().to_string())

    # Evaluate candidate models.
    print("\nEvaluating structural feature candidates...")

    metrics, candidate_predictions = evaluate_candidates(
        baseline_data
    )

    metrics_output = (
        REPORTS / f"{OUTPUT_PREFIX}_metrics.csv"
    )

    predictions_output = (
        REPORTS / f"{OUTPUT_PREFIX}_predictions.csv"
    )

    metrics.to_csv(
        metrics_output,
        index=False,
    )

    candidate_predictions.to_csv(
        predictions_output,
        index=False,
    )

    print("Saved:", metrics_output)
    print("Saved:", predictions_output)

    # Paired scaffold bootstrap against the original Model G scores.
    print("\nRunning paired scaffold bootstrap...")

    bootstrap = run_all_bootstraps(
        baseline_data,
        candidate_predictions,
    )

    bootstrap_output = (
        REPORTS / f"{OUTPUT_PREFIX}_scaffold_bootstrap.csv"
    )

    bootstrap.to_csv(
        bootstrap_output,
        index=False,
    )

    print("Saved:", bootstrap_output)

    print("\nCandidate metrics:")
    print(metrics.to_string(index=False))

    print("\nPaired scaffold bootstrap:")
    print(bootstrap.to_string(index=False))

    print("\nCompleted.")
    print("Original Model G files were not modified.")
    print("Only folds 3 and 4 were used.")
    print("Folds 0, 1 and 2 were not used for fitting.")


if __name__ == "__main__":
    warnings.filterwarnings(
        "ignore",
        category=RuntimeWarning,
    )
    main()
