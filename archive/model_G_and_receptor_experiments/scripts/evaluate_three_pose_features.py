
#!/usr/bin/env python
"""
Evaluate three independent KCNQ2 pore-docking features against Model G.

Experiments:
1. Pose-coherent Gaussian pharmacophore distance score.
2. Best Vina score among poses with >=2 pharmacophore partners within 3.5 A.
3. Native-contact recall and Jaccard similarity against 13 native 7CR2 residues.

Only folds 3 and 4 are used.
No classifier is trained. Existing Model G predictions are unchanged.

Run from project root:
    python scripts/evaluate_three_pose_features.py --bootstrap 2000
"""

from pathlib import Path
import argparse

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score


ROOT = Path(__file__).resolve().parents[1]

PREDICTIONS = (
    ROOT / "reports" / "model_comparison_ABCDG_VSD_predictions.csv"
)
POSE_DETAILS = (
    ROOT / "reports" / "retigabine_pharmacophore_pose_details.csv"
)
POSE_DIR = ROOT / "docking" / "results" / "pore_7CR2" / "poses"
RECEPTOR_FILE = (
    ROOT / "docking" / "receptors" / "pore_7CR2_receptor.pdbqt"
)
OUT = ROOT / "reports"

PARTNERS = ["w236", "s303", "l299", "f305"]
DISTANCE_COLUMNS = [f"{p}_da_A" for p in PARTNERS]

# Exact 13-residue native FBX contact set from experimental 7CR2.
NATIVE_CONTACTS = {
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
}

CONTACT_CUTOFF = 5.0
GAUSSIAN_CENTER = 3.0
GAUSSIAN_SIGMA = 1.0
STRICT_DA_CUTOFF = 3.5


# ------------------------------------------------------------
# PDBQT parsing
# ------------------------------------------------------------

def parse_ligand_models(path):
    """
    Return a list of (vina_score, heavy_atom_coordinates).

    Pose number 1 corresponds to MODEL 1, etc.
    """
    models = []
    current_atoms = []
    current_score = np.nan
    inside_model = False

    with open(path, "r", errors="replace") as handle:
        for line in handle:

            if line.startswith("MODEL"):
                if inside_model and current_atoms:
                    models.append((
                        current_score,
                        np.asarray(current_atoms, dtype=float)
                    ))

                current_atoms = []
                current_score = np.nan
                inside_model = True

            elif line.startswith("REMARK VINA RESULT:"):
                try:
                    current_score = float(
                        line.split(":", 1)[1].split()[0]
                    )
                except (ValueError, IndexError):
                    pass

            elif line.startswith(("ATOM", "HETATM")):
                atom_type = line.split()[-1].upper()

                if atom_type in {"H", "HD"}:
                    continue

                try:
                    xyz = [
                        float(line[30:38]),
                        float(line[38:46]),
                        float(line[46:54]),
                    ]
                    current_atoms.append(xyz)
                except ValueError:
                    continue

    if current_atoms:
        models.append((
            current_score,
            np.asarray(current_atoms, dtype=float)
        ))

    return models


def parse_receptor(path):
    """
    Read receptor heavy atoms.

    Keys have the form A:PHE305, B:SER303, etc.
    """
    residues = {}

    with open(path, "r", errors="replace") as handle:
        for line in handle:

            if not line.startswith(("ATOM", "HETATM")):
                continue

            atom_type = line.split()[-1].upper()

            if atom_type in {"H", "HD"}:
                continue

            chain = line[21].strip() or "_"
            residue_name = line[17:20].strip()
            residue_number = line[22:26].strip()
            insertion_code = line[26].strip()

            key = (
                f"{chain}:{residue_name}"
                f"{residue_number}{insertion_code}"
            )

            try:
                xyz = [
                    float(line[30:38]),
                    float(line[38:46]),
                    float(line[46:54]),
                ]
            except ValueError:
                continue

            residues.setdefault(key, []).append(xyz)

    return {
        key: np.asarray(coords, dtype=float)
        for key, coords in residues.items()
    }


def get_contact_residues(ligand_xyz, receptor):
    """Return receptor residues within 5.0 A of ligand heavy atoms."""
    contacts = set()

    for residue, receptor_xyz in receptor.items():

        delta = (
            ligand_xyz[:, None, :]
            - receptor_xyz[None, :, :]
        )

        distances_squared = np.einsum(
            "ijk,ijk->ij", delta, delta
        )

        if np.any(distances_squared <= CONTACT_CUTOFF ** 2):
            contacts.add(residue)

    return contacts


# ------------------------------------------------------------
# Metrics and bootstrap
# ------------------------------------------------------------

def enrichment_factor(y, scores, fraction):
    n = len(y)
    k = max(1, int(np.ceil(n * fraction)))

    order = np.argsort(-scores)[:k]
    prevalence = np.mean(y)

    if prevalence == 0:
        return np.nan

    hit_rate = np.mean(y[order])

    return float(hit_rate / prevalence)


def calculate_metrics(y, scores):

    if len(np.unique(y)) != 2:
        return {
            "roc_auc": np.nan,
            "pr_auc": np.nan,
            "EF1_percent": np.nan,
            "EF5_percent": np.nan,
        }

    return {
        "roc_auc": float(roc_auc_score(y, scores)),
        "pr_auc": float(average_precision_score(y, scores)),
        "EF1_percent": enrichment_factor(y, scores, 0.01),
        "EF5_percent": enrichment_factor(y, scores, 0.05),
    }


def paired_auc_bootstrap(
    y, baseline, candidate, n_boot=2000, seed=2026
):
    """
    Paired, label-stratified compound bootstrap.

    This is compound bootstrap, NOT scaffold bootstrap.
    """
    rng = np.random.default_rng(seed)

    positive = np.flatnonzero(y == 1)
    negative = np.flatnonzero(y == 0)

    observed = (
        roc_auc_score(y, candidate)
        - roc_auc_score(y, baseline)
    )

    deltas = []

    for _ in range(n_boot):

        sample = np.concatenate([
            rng.choice(
                positive, size=len(positive), replace=True
            ),
            rng.choice(
                negative, size=len(negative), replace=True
            ),
        ])

        delta = (
            roc_auc_score(y[sample], candidate[sample])
            - roc_auc_score(y[sample], baseline[sample])
        )

        deltas.append(delta)

    low, high = np.percentile(deltas, [2.5, 97.5])

    return float(observed), float(low), float(high)


# ------------------------------------------------------------
# Experiment 1, 2 and 3: calculate per-pose features
# ------------------------------------------------------------

def calculate_pose_features(details, receptor):

    rows = []

    for compound_id, group in details.groupby(
        "compound_id", sort=False
    ):

        pose_file = POSE_DIR / f"{compound_id}.pdbqt"

        if not pose_file.exists():
            continue

        models = parse_ligand_models(pose_file)

        for _, row in group.iterrows():

            pose_number = int(row["pose"])

            if pose_number < 1 or pose_number > len(models):
                continue

            vina_score, ligand_xyz = models[pose_number - 1]

            distances = np.array([
                pd.to_numeric(
                    pd.Series([row[column]]),
                    errors="coerce"
                ).iloc[0]
                for column in DISTANCE_COLUMNS
            ], dtype=float)

            # Chemically unavailable interactions contribute zero.
            # They are NOT treated as geometrically distant.
            available = np.isfinite(distances)

            contributions = np.zeros(4, dtype=float)

            contributions[available] = np.exp(
                -(
                    (distances[available] - GAUSSIAN_CENTER) ** 2
                ) / (2 * GAUSSIAN_SIGMA ** 2)
            )

            # Mean across all four partners.
            # Missing chemical interactions contribute zero.
            distance_score = float(np.mean(contributions))

            # Strict distance-only qualification for constrained docking.
            strict_hits = int(np.sum(
                available & (distances <= STRICT_DA_CUTOFF)
            ))

            qualifies = strict_hits >= 2

            # Native-contact fingerprint.
            contacts = get_contact_residues(
                ligand_xyz, receptor
            )

            intersection = len(
                contacts & NATIVE_CONTACTS
            )

            union = len(
                contacts | NATIVE_CONTACTS
            )

            recall = (
                intersection / len(NATIVE_CONTACTS)
            )

            jaccard = (
                intersection / union if union else 0.0
            )

            rows.append({
                "compound_id": compound_id,
                "pose": pose_number,
                "vina_score": vina_score,

                # Experiment 1
                "distance_score": distance_score,
                "available_partner_count": int(available.sum()),
                "partner_availability_fraction": float(
                    available.mean()
                ),
                "w236_distance_score": contributions[0],
                "s303_distance_score": contributions[1],
                "l299_distance_score": contributions[2],
                "f305_distance_score": contributions[3],

                # Experiment 2
                "strict_distance_hits": strict_hits,
                "qualifies_2plus": qualifies,

                # Experiment 3
                "native_contact_recall": recall,
                "native_contact_jaccard": jaccard,
                "n_pose_contacts": len(contacts),
                "n_gained_contacts": len(
                    contacts - NATIVE_CONTACTS
                ),
                "contact_set": ";".join(sorted(contacts)),
            })

    return pd.DataFrame(rows)


# ------------------------------------------------------------
# Aggregate pose features to compound-level features
# ------------------------------------------------------------

def aggregate_compound_features(poses):

    rows = []

    for compound_id, group in poses.groupby("compound_id"):

        # Experiment 1:
        # Select one pose based on its coherent four-partner score.
        best_distance_pose = group.loc[
            group["distance_score"].idxmax()
        ]

        # Experiment 2:
        # Most favourable Vina score among poses with >=2 strict hits.
        qualifying = group.loc[
            group["qualifies_2plus"]
            & group["vina_score"].notna()
        ]

        if len(qualifying):
            constrained_vina = float(
                -qualifying["vina_score"].min()
            )
        else:
            constrained_vina = np.nan

        # Experiment 3:
        # Select pose with best Jaccard; recall comes from same pose.
        best_contact_pose = group.sort_values(
            ["native_contact_jaccard", "native_contact_recall"],
            ascending=False
        ).iloc[0]

        rows.append({
            "compound_id": compound_id,

            # Gaussian distance feature
            "distance_score_best_pose": float(
                best_distance_pose["distance_score"]
            ),
            "distance_available_partner_count": int(
                best_distance_pose["available_partner_count"]
            ),
            "distance_partner_availability": float(
                best_distance_pose["partner_availability_fraction"]
            ),
            "distance_w236_best_pose": float(
                best_distance_pose["w236_distance_score"]
            ),
            "distance_s303_best_pose": float(
                best_distance_pose["s303_distance_score"]
            ),
            "distance_l299_best_pose": float(
                best_distance_pose["l299_distance_score"]
            ),
            "distance_f305_best_pose": float(
                best_distance_pose["f305_distance_score"]
            ),

            # Constrained docking feature
            "constrained_vina_favorable": constrained_vina,
            "qualifying_pose_fraction": float(
                group["qualifies_2plus"].mean()
            ),
            "no_qualifying_pose": bool(
                qualifying.empty
            ),

            # Native contact features
            "native_contact_jaccard_best_pose": float(
                best_contact_pose["native_contact_jaccard"]
            ),
            "native_contact_recall_best_pose": float(
                best_contact_pose["native_contact_recall"]
            ),
            "native_contact_gained_best_pose": int(
                best_contact_pose["n_gained_contacts"]
            ),

            "n_poses_parsed": len(group),
        })

    return pd.DataFrame(rows)


# ------------------------------------------------------------
# Main
# ------------------------------------------------------------

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--bootstrap", type=int, default=2000
    )

    parser.add_argument(
        "--seed", type=int, default=2026
    )

    args = parser.parse_args()

    for path in [
        PREDICTIONS,
        POSE_DETAILS,
        RECEPTOR_FILE,
    ]:
        if not path.exists():
            raise FileNotFoundError(path)

    print("Loading Model G predictions...")
    predictions = pd.read_csv(PREDICTIONS)

    # Only folds 3 and 4.
    predictions = predictions.loc[
        predictions["fold"].isin([3, 4])
    ].copy()

    required_prediction_columns = {
        "compound_id", "kind", "fold", "label",
        "G_D_plus_VSD",
    }

    missing = (
        required_prediction_columns
        - set(predictions.columns)
    )

    if missing:
        raise ValueError(
            f"Missing prediction columns: {sorted(missing)}"
        )

    if predictions["compound_id"].duplicated().any():
        raise ValueError(
            "Duplicate compound IDs in Model G predictions."
        )

    print("Loading pose-level pharmacophore distances...")
    details = pd.read_csv(POSE_DETAILS)

    details = details.loc[
        details["fold"].isin([3, 4])
    ].copy()

    required_detail_columns = {
        "compound_id", "pose", "fold", "label", "kind",
        *DISTANCE_COLUMNS,
    }

    missing = (
        required_detail_columns - set(details.columns)
    )

    if missing:
        raise ValueError(
            f"Missing pose-detail columns: {sorted(missing)}"
        )

    print("Reading receptor...")
    receptor = parse_receptor(RECEPTOR_FILE)

    missing_native = (
        NATIVE_CONTACTS - set(receptor.keys())
    )

    if missing_native:
        raise ValueError(
            "Native reference residues missing from receptor: "
            f"{sorted(missing_native)}"
        )

    print("Calculating all pose-level features...")
    poses = calculate_pose_features(
        details, receptor
    )

    if poses.empty:
        raise ValueError(
            "No pose data could be matched to docking files."
        )

    poses.to_csv(
        OUT / "three_pose_features_per_pose.csv",
        index=False
    )

    print("Aggregating compound-level features...")
    features = aggregate_compound_features(poses)

    features.to_csv(
        OUT / "three_pose_features_compound.csv",
        index=False
    )

    # Exact compound ID match with Model G.
    data = predictions.merge(
        features,
        on="compound_id",
        how="inner",
        validate="one_to_one",
    )

    if data.empty:
        raise ValueError(
            "No compound IDs overlap Model G and pose features."
        )

    # Verify labels and folds against pose-detail source.
    metadata = details[
        ["compound_id", "fold", "label", "kind"]
    ].drop_duplicates()

    if metadata["compound_id"].duplicated().any():
        raise ValueError(
            "Inconsistent metadata within pose details."
        )

    data = data.merge(
        metadata,
        on="compound_id",
        how="left",
        suffixes=("", "_details"),
        validate="one_to_one",
    )

    for column in ["fold", "label", "kind"]:
        other = f"{column}_details"

        left = pd.to_numeric(
            data[column], errors="coerce"
        ) if column in ["fold", "label"] else data[column].astype(str)

        right = pd.to_numeric(
            data[other], errors="coerce"
        ) if column in ["fold", "label"] else data[other].astype(str)

        if not left.equals(right):
            raise ValueError(
                f"Mismatch in {column} between prediction and pose data."
            )

    data = data.drop(columns=[
        "fold_details", "label_details", "kind_details"
    ])

    data.to_csv(
        OUT / "three_pose_features_matched.csv",
        index=False
    )

    # Candidate features are evaluated independently.
    candidates = {
        "Gaussian_distance_best_pose":
            "distance_score_best_pose",

        "Constrained_Vina_2plus":
            "constrained_vina_favorable",

        "Native_contact_Jaccard":
            "native_contact_jaccard_best_pose",
    }

    metric_rows = []
    bootstrap_rows = []

    # Full common dataset summary for reference.
    full_y = data["label"].to_numpy(dtype=int)

    full_metrics = calculate_metrics(
        full_y,
        data["G_D_plus_VSD"].to_numpy(dtype=float)
    )

    metric_rows.append({
        "experiment": "Model_G_full_matched",
        "evaluation": "pooled_3_4",
        "n": len(data),
        "n_active": int(full_y.sum()),
        "n_decoy": int((full_y == 0).sum()),
        **full_metrics,
    })

    for experiment, feature_column in candidates.items():

        # Candidate and Model G are evaluated on exactly the same rows.
        subset = data.loc[
            data[feature_column].notna()
            & data["G_D_plus_VSD"].notna()
        ].copy()

        for fold_label, part in [
            ("fold3", subset.loc[subset["fold"] == 3]),
            ("fold4", subset.loc[subset["fold"] == 4]),
            ("pooled_3_4", subset),
        ]:

            y = part["label"].to_numpy(dtype=int)

            for model_name, score_column in [
                ("Model_G_same_subset", "G_D_plus_VSD"),
                (experiment, feature_column),
            ]:

                scores = part[
                    score_column
                ].to_numpy(dtype=float)

                metric_rows.append({
                    "experiment": model_name,
                    "evaluation": fold_label,
                    "n": len(part),
                    "n_active": int(y.sum()),
                    "n_decoy": int((y == 0).sum()),
                    **calculate_metrics(y, scores),
                })

        # Paired bootstrap: candidate AUC minus G AUC.
        y = subset["label"].to_numpy(dtype=int)

        delta, low, high = paired_auc_bootstrap(
            y,
            subset["G_D_plus_VSD"].to_numpy(dtype=float),
            subset[feature_column].to_numpy(dtype=float),
            n_boot=args.bootstrap,
            seed=args.seed,
        )

        bootstrap_rows.append({
            "comparison": f"{experiment} minus Model_G",
            "n_matched": len(subset),
            "n_active": int(y.sum()),
            "delta_roc_auc": delta,
            "ci95_low_compound_bootstrap": low,
            "ci95_high_compound_bootstrap": high,
            "bootstrap_replicates": args.bootstrap,
            "resampling_unit": "compound, label-stratified",
        })

    metrics = pd.DataFrame(metric_rows)
    bootstrap = pd.DataFrame(bootstrap_rows)

    metrics.to_csv(
        OUT / "three_pose_features_metrics.csv",
        index=False
    )

    bootstrap.to_csv(
        OUT / "three_pose_features_bootstrap_vs_G.csv",
        index=False
    )

    # --------------------------------------------------------
    # Report
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("THREE POSE-FEATURE EXPERIMENTS COMPLETE")
    print("=" * 70)

    print(f"Pose rows parsed: {len(poses)}")
    print(f"Compounds with pose features: {len(features)}")
    print(f"Matched Model G compounds: {len(data)}")
    print(f"Matched actives: {int(data['label'].sum())}")
    print(
        f"Matched decoys: {int((data['label'] == 0).sum())}"
    )

    print("\nCHEMICAL AVAILABILITY")
    print(
        "Compounds with fewer than four available partners:",
        int(
            (
                features["distance_available_partner_count"] < 4
            ).sum()
        ),
    )

    print("\nCONSTRAINED DOCKING")
    print(
        "Compounds with no qualifying pose:",
        int(features["no_qualifying_pose"].sum()),
    )

    print("\nMETRICS")
    print(metrics.to_string(index=False))

    print("\nPAIRED BOOTSTRAP: CANDIDATE MINUS MODEL G")
    print(bootstrap.to_string(index=False))

    print("\nOUTPUT FILES")
    for filename in [
        "three_pose_features_per_pose.csv",
        "three_pose_features_compound.csv",
        "three_pose_features_matched.csv",
        "three_pose_features_metrics.csv",
        "three_pose_features_bootstrap_vs_G.csv",
    ]:
        print(OUT / filename)

    print("\nImportant:")
    print(
        "Bootstrap intervals are compound-level, not scaffold-level."
    )
    print(
        "EF1/EF5 are conventional enrichment factors."
    )
    print(
        "No new classifier was trained; Model G predictions are unchanged."
    )


if __name__ == "__main__":
    main()
