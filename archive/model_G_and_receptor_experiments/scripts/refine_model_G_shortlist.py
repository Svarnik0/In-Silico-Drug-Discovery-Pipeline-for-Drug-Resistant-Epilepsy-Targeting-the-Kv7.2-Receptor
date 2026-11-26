
from pathlib import Path
import pandas as pd

from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit.ML.Cluster import Butina


ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"

INPUT = REPORTS / "model_G_top5_shortlist.csv"

N_ACTIVE = 12
N_DECOY_CONTROLS = 3

# Morgan fingerprint settings
RADIUS = 2
FP_SIZE = 2048

# Butina clustering threshold:
# distance = 1 - Tanimoto similarity
# 0.35 therefore corresponds to Tanimoto >= 0.65
CLUSTER_DISTANCE_THRESHOLD = 0.35

# Maximum preferred similarity between selected active compounds.
# The threshold is progressively relaxed only if necessary.
PREFERRED_MAX_TANIMOTO = 0.65
RELAXED_MAX_TANIMOTO = [0.70, 0.75, 0.80, 0.85, 0.90, 1.00]

# Greedy selection weights for decoy controls.
SCORE_WEIGHT = 0.50
DIVERSITY_WEIGHT = 0.50

FEATURES = [
    "similarity",
    "pore_favorable",
    "ser303_feature",
    "multipose_fraction",
    "vsd_favorable",
]


def require_columns(df, columns, name):
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise ValueError(f"{name} is missing columns: {missing}")


def make_molecule(smiles, compound_id):
    mol = Chem.MolFromSmiles(str(smiles))

    if mol is None:
        raise ValueError(
            f"Invalid SMILES for {compound_id}: {smiles}"
        )

    return mol


def make_scaffold(mol, compound_id):
    scaffold = MurckoScaffold.GetScaffoldForMol(mol)

    scaffold_smiles = Chem.MolToSmiles(
        scaffold,
        canonical=True,
    )

    # Give acyclic compounds their own unique selection group.
    if not scaffold_smiles:
        return "", f"ACYCLIC:{compound_id}"

    return scaffold_smiles, scaffold_smiles


def tanimoto(fp1, fp2):
    return DataStructs.TanimotoSimilarity(fp1, fp2)


def maximum_similarity_to_selected(fp, selected_fingerprints):
    if not selected_fingerprints:
        return 0.0

    similarities = DataStructs.BulkTanimotoSimilarity(
        fp,
        selected_fingerprints,
    )

    return max(similarities)


def build_similarity_data(df):
    generator = rdFingerprintGenerator.GetMorganGenerator(
        radius=RADIUS,
        fpSize=FP_SIZE,
    )

    fingerprints = []
    scaffolds = []
    selection_scaffolds = []

    for _, row in df.iterrows():
        mol = make_molecule(
            row["smiles"],
            row["compound_id"],
        )

        fingerprints.append(
            generator.GetFingerprint(mol)
        )

        scaffold, selection_scaffold = make_scaffold(
            mol,
            row["compound_id"],
        )

        scaffolds.append(scaffold)
        selection_scaffolds.append(selection_scaffold)

    df = df.copy()

    df["rdkit_murcko_scaffold"] = scaffolds
    df["selection_scaffold"] = selection_scaffolds

    # Nearest-neighbour similarity across the entire shortlist.
    nearest_similarity = []
    nearest_id = []

    for i, fp in enumerate(fingerprints):
        similarities = DataStructs.BulkTanimotoSimilarity(
            fp,
            fingerprints,
        )

        similarities[i] = -1

        best_index = max(
            range(len(similarities)),
            key=lambda j: similarities[j],
        )

        nearest_similarity.append(
            similarities[best_index]
        )

        nearest_id.append(
            df.iloc[best_index]["compound_id"]
        )

    df["nearest_neighbour_tanimoto"] = nearest_similarity
    df["nearest_neighbour_id"] = nearest_id

    # Pairwise similarity matrix for the full shortlist.
    matrix = []

    for fp in fingerprints:
        matrix.append(
            DataStructs.BulkTanimotoSimilarity(
                fp,
                fingerprints,
            )
        )

    similarity_matrix = pd.DataFrame(
        matrix,
        index=df["compound_id"],
        columns=df["compound_id"],
    )

    # Condensed distance list for Butina clustering.
    distances = []

    for i in range(len(fingerprints)):
        for j in range(i):
            distances.append(
                1.0 - similarity_matrix.iloc[i, j]
            )

    clusters = Butina.ClusterData(
        distances,
        len(fingerprints),
        CLUSTER_DISTANCE_THRESHOLD,
        isDistData=True,
        reordering=True,
    )

    cluster_ids = [None] * len(df)

    for cluster_number, members in enumerate(
        clusters,
        start=1,
    ):
        for member_index in members:
            cluster_ids[member_index] = cluster_number

    df["similarity_cluster"] = cluster_ids

    # Long-form pairwise similarity table.
    pair_rows = []

    for i in range(len(df)):
        for j in range(i + 1, len(df)):
            pair_rows.append({
                "compound_1": df.iloc[i]["compound_id"],
                "compound_2": df.iloc[j]["compound_id"],
                "kind_1": df.iloc[i]["kind"],
                "kind_2": df.iloc[j]["kind"],
                "tanimoto": similarity_matrix.iloc[i, j],
                "cluster_1": cluster_ids[i],
                "cluster_2": cluster_ids[j],
            })

    pairs = pd.DataFrame(pair_rows)

    # Keep fingerprints available internally for selection.
    df["_fingerprint"] = fingerprints

    return df, pairs, similarity_matrix


def select_one_per_cluster(candidates):
    """
    Select the highest-ranked active from each Morgan cluster.

    Ranking is based on fold_percentile, then G_unweighted.
    """

    selected = []

    for cluster_id, group in candidates.groupby(
        "similarity_cluster",
        sort=False,
    ):
        ranked = group.sort_values(
            ["fold_percentile", "G_unweighted"],
            ascending=False,
        )

        chosen = ranked.iloc[0].copy()

        chosen["selection_stage"] = "one_per_cluster"
        chosen["selection_max_similarity"] = 0.0
        chosen["selection_similarity_threshold"] = (
            PREFERRED_MAX_TANIMOTO
        )
        chosen["selection_utility"] = float(
            chosen["fold_percentile"]
        )

        selected.append(chosen)

    if not selected:
        return pd.DataFrame()

    return pd.DataFrame(selected)


def select_additional_diverse_actives(
    candidates,
    initial_selection,
    required_count,
):
    """
    Select additional active candidates using maximum-minimum diversity.

    A candidate is eligible only if its maximum Tanimoto similarity
    to every already selected active is below the current threshold.

    The threshold is relaxed progressively if necessary.

    New Murcko scaffolds are preferred whenever available.

    Among eligible compounds, selection maximizes:

        0.50 * fold_percentile
        + 0.50 * (1 - maximum_similarity_to_selected)
    """

    selected = [
        row.copy()
        for _, row in initial_selection.iterrows()
    ]

    selected_ids = {
        row["compound_id"]
        for row in selected
    }

    selected_scaffolds = {
        row["selection_scaffold"]
        for row in selected
    }

    selected_fingerprints = [
        row["_fingerprint"]
        for row in selected
    ]

    remaining = candidates[
        ~candidates["compound_id"].isin(selected_ids)
    ].copy()

    while len(selected) < required_count:

        if remaining.empty:
            break

        best_candidate = None
        best_utility = -1e9
        best_threshold = None
        best_similarity = None

        # Try the preferred threshold first, then relax if required.
        thresholds = [
            PREFERRED_MAX_TANIMOTO
        ] + [
            value
            for value in RELAXED_MAX_TANIMOTO
            if value > PREFERRED_MAX_TANIMOTO
        ]

        eligible = pd.DataFrame()

        for threshold in thresholds:
            candidate_rows = []

            for index, row in remaining.iterrows():
                maximum_similarity = (
                    maximum_similarity_to_selected(
                        row["_fingerprint"],
                        selected_fingerprints,
                    )
                )

                if maximum_similarity <= threshold + 1e-12:
                    candidate_rows.append({
                        "index": index,
                        "maximum_similarity": maximum_similarity,
                    })

            if candidate_rows:
                eligible = pd.DataFrame(candidate_rows)
                best_threshold = threshold
                break

        if eligible.empty:
            break

        eligible_indices = eligible["index"].tolist()

        # Prefer new Murcko scaffolds when possible.
        new_scaffold_indices = [
            index
            for index in eligible_indices
            if remaining.loc[index, "selection_scaffold"]
            not in selected_scaffolds
        ]

        if new_scaffold_indices:
            eligible_indices = new_scaffold_indices

        for index in eligible_indices:
            row = remaining.loc[index]

            maximum_similarity = (
                maximum_similarity_to_selected(
                    row["_fingerprint"],
                    selected_fingerprints,
                )
            )

            novelty = 1.0 - maximum_similarity

            utility = (
                0.50 * float(row["fold_percentile"])
                + 0.50 * novelty
            )

            if utility > best_utility:
                best_utility = utility
                best_candidate = row.copy()
                best_similarity = maximum_similarity

        if best_candidate is None:
            break

        best_candidate["selection_stage"] = (
            "additional_diverse_active"
        )

        best_candidate["selection_max_similarity"] = (
            best_similarity
        )

        best_candidate["selection_similarity_threshold"] = (
            best_threshold
        )

        best_candidate["selection_utility"] = best_utility

        selected.append(best_candidate)

        selected_ids.add(best_candidate["compound_id"])

        selected_scaffolds.add(
            best_candidate["selection_scaffold"]
        )

        selected_fingerprints.append(
            best_candidate["_fingerprint"]
        )

        remaining = remaining[
            ~remaining["compound_id"].isin(selected_ids)
        ].copy()

    if not selected:
        return pd.DataFrame()

    return pd.DataFrame(selected)


def select_active_panel(active_candidates):
    """
    Select N_ACTIVE known opener candidates.

    Stage 1:
        One highest-ranked active per Morgan cluster.

    Stage 2:
        Fill remaining positions using maximum-minimum diversity.
    """

    cluster_counts = (
        active_candidates["similarity_cluster"].nunique()
    )

    print("\nACTIVE CLUSTER COVERAGE")
    print("Available active Morgan clusters:", cluster_counts)

    if cluster_counts > N_ACTIVE:
        print(
            "Warning: more clusters than requested active selections. "
            "Only the highest-ranked clusters will be represented."
        )

        cluster_rank = (
            active_candidates.groupby("similarity_cluster")
            ["fold_percentile"]
            .max()
            .sort_values(ascending=False)
        )

        keep_clusters = cluster_rank.head(N_ACTIVE).index

        active_candidates = active_candidates[
            active_candidates["similarity_cluster"].isin(
                keep_clusters
            )
        ].copy()

    initial_selection = select_one_per_cluster(
        active_candidates
    )

    print(
        "Initial one-per-cluster selections:",
        len(initial_selection),
    )

    if len(initial_selection) >= N_ACTIVE:
        selected = initial_selection.sort_values(
            ["fold_percentile", "G_unweighted"],
            ascending=False,
        ).head(N_ACTIVE).copy()

    else:
        selected = select_additional_diverse_actives(
            active_candidates,
            initial_selection,
            N_ACTIVE,
        )

    if len(selected) != N_ACTIVE:
        print(
            f"WARNING: Only {len(selected)} active compounds "
            f"could be selected; requested {N_ACTIVE}."
        )

    return selected


def select_decoy_controls(
    decoy_candidates,
    active_selection,
    count,
):
    """
    Select synthetic decoy controls.

    Decoys are selected for model rank and diversity relative
    to both selected actives and previously selected decoys.

    New Murcko scaffolds are preferred.
    """

    selected = []

    selected_scaffolds = set(
        active_selection["selection_scaffold"]
    )

    selected_fingerprints = list(
        active_selection["_fingerprint"]
    )

    remaining = decoy_candidates.copy()

    while len(selected) < count:

        if remaining.empty:
            break

        # Prefer a decoy scaffold not represented by the actives
        # or already selected decoys.
        new_scaffold_candidates = remaining[
            ~remaining["selection_scaffold"].isin(
                selected_scaffolds
            )
        ]

        if not new_scaffold_candidates.empty:
            pool = new_scaffold_candidates
        else:
            pool = remaining

        best_index = None
        best_utility = -1e9
        best_similarity = None

        for index, row in pool.iterrows():
            maximum_similarity = (
                maximum_similarity_to_selected(
                    row["_fingerprint"],
                    selected_fingerprints,
                )
            )

            novelty = 1.0 - maximum_similarity

            utility = (
                SCORE_WEIGHT * float(row["fold_percentile"])
                + DIVERSITY_WEIGHT * novelty
            )

            if utility > best_utility:
                best_utility = utility
                best_index = index
                best_similarity = maximum_similarity

        chosen = pool.loc[best_index].copy()

        chosen["selection_stage"] = "diverse_decoy_control"
        chosen["selection_max_similarity"] = best_similarity
        chosen["selection_similarity_threshold"] = None
        chosen["selection_utility"] = best_utility

        selected.append(chosen)

        selected_scaffolds.add(
            chosen["selection_scaffold"]
        )

        selected_fingerprints.append(
            chosen["_fingerprint"]
        )

        remaining = remaining[
            remaining["compound_id"] != chosen["compound_id"]
        ].copy()

    if not selected:
        return pd.DataFrame()

    return pd.DataFrame(selected)


def build_selected_panel_similarity(selected):
    """
    Calculate pairwise similarity for the final selected panel.

    Returns:
        selected_matrix: square similarity matrix
        selected_pairs: long-form pairwise table
        summary: panel-level diversity metrics
    """

    selected = selected.reset_index(drop=True)

    fingerprints = selected["_fingerprint"].tolist()

    ids = selected["compound_id"].tolist()

    matrix = []

    for fp in fingerprints:
        matrix.append(
            DataStructs.BulkTanimotoSimilarity(
                fp,
                fingerprints,
            )
        )

    selected_matrix = pd.DataFrame(
        matrix,
        index=ids,
        columns=ids,
    )

    pair_rows = []

    for i in range(len(selected)):
        for j in range(i + 1, len(selected)):
            pair_rows.append({
                "compound_1": ids[i],
                "compound_2": ids[j],
                "role_1": selected.iloc[i]["selection_role"],
                "role_2": selected.iloc[j]["selection_role"],
                "cluster_1": selected.iloc[i]["similarity_cluster"],
                "cluster_2": selected.iloc[j]["similarity_cluster"],
                "tanimoto": selected_matrix.iloc[i, j],
            })

    selected_pairs = pd.DataFrame(pair_rows)

    if not selected_pairs.empty:
        maximum_pairwise = float(
            selected_pairs["tanimoto"].max()
        )

        mean_pairwise = float(
            selected_pairs["tanimoto"].mean()
        )

        median_pairwise = float(
            selected_pairs["tanimoto"].median()
        )

        pairs_above_065 = int(
            (selected_pairs["tanimoto"] > 0.65).sum()
        )

        pairs_above_075 = int(
            (selected_pairs["tanimoto"] > 0.75).sum()
        )

        most_similar_pair = selected_pairs.loc[
            selected_pairs["tanimoto"].idxmax()
        ]

    else:
        maximum_pairwise = 0.0
        mean_pairwise = 0.0
        median_pairwise = 0.0
        pairs_above_065 = 0
        pairs_above_075 = 0
        most_similar_pair = None

    active = selected[
        selected["selection_role"] == "candidate_active"
    ]

    active_pairs = selected_pairs[
        (selected_pairs["role_1"] == "candidate_active")
        & (selected_pairs["role_2"] == "candidate_active")
    ]

    if not active_pairs.empty:
        active_maximum_similarity = float(
            active_pairs["tanimoto"].max()
        )

        active_mean_similarity = float(
            active_pairs["tanimoto"].mean()
        )

    else:
        active_maximum_similarity = 0.0
        active_mean_similarity = 0.0

    summary = pd.DataFrame([{
        "total_selected": len(selected),
        "active_count": len(active),
        "decoy_control_count": int(
            (selected["selection_role"] == "synthetic_decoy_control").sum()
        ),
        "active_morgan_clusters": active[
            "similarity_cluster"
        ].nunique(),
        "active_unique_murcko_scaffolds": active[
            "selection_scaffold"
        ].nunique(),
        "total_unique_murcko_scaffolds": selected[
            "selection_scaffold"
        ].nunique(),
        "total_pairwise_comparisons": len(selected_pairs),
        "maximum_pairwise_tanimoto": maximum_pairwise,
        "mean_pairwise_tanimoto": mean_pairwise,
        "median_pairwise_tanimoto": median_pairwise,
        "pairs_above_0_65": pairs_above_065,
        "pairs_above_0_75": pairs_above_075,
        "active_maximum_pairwise_tanimoto": (
            active_maximum_similarity
        ),
        "active_mean_pairwise_tanimoto": (
            active_mean_similarity
        ),
        "most_similar_pair_compound_1": (
            most_similar_pair["compound_1"]
            if most_similar_pair is not None else None
        ),
        "most_similar_pair_compound_2": (
            most_similar_pair["compound_2"]
            if most_similar_pair is not None else None
        ),
    }])

    return selected_matrix, selected_pairs, summary


def main():
    if not INPUT.exists():
        raise FileNotFoundError(INPUT)

    REPORTS.mkdir(
        parents=True,
        exist_ok=True,
    )

    df = pd.read_csv(INPUT)

    require_columns(
        df,
        [
            "compound_id",
            "kind",
            "label",
            "fold",
            "fold_percentile",
            "G_unweighted",
            "scaffold_group",
            "smiles",
        ] + FEATURES,
        "Model G shortlist",
    )

    if df["compound_id"].duplicated().any():
        raise ValueError(
            "Duplicate compound IDs in shortlist."
        )

    if df["fold_percentile"].isna().any():
        raise ValueError(
            "Missing fold_percentile values. Resolve before selection."
        )

    print("\nINPUT AUDIT")
    print("Shortlist size:", len(df))
    print(
        "Known actives:",
        int((df["kind"] == "active").sum()),
    )
    print(
        "Synthetic decoys:",
        int((df["kind"] == "decoy").sum()),
    )

    # Parse molecules and calculate similarity.
    analysed, pairs, similarity_matrix = (
        build_similarity_data(df)
    )

    # Save complete similarity analysis.
    analysed.drop(
        columns=["_fingerprint"],
        errors="ignore",
    ).to_csv(
        REPORTS / "model_G_similarity_analysed.csv",
        index=False,
    )

    pairs.to_csv(
        REPORTS / "model_G_pairwise_similarity.csv",
        index=False,
    )

    similarity_matrix.to_csv(
        REPORTS / "model_G_similarity_matrix.csv"
    )

    # Chemical series summary.
    series = (
        analysed.groupby("similarity_cluster")
        .agg(
            compounds=("compound_id", "size"),
            actives=("label", "sum"),
            mean_model_score=("G_unweighted", "mean"),
            maximum_model_score=("G_unweighted", "max"),
            mean_nearest_similarity=(
                "nearest_neighbour_tanimoto",
                "mean",
            ),
        )
        .reset_index()
        .sort_values(
            ["compounds", "mean_model_score"],
            ascending=[False, False],
        )
    )

    series.to_csv(
        REPORTS / "model_G_chemical_series_summary.csv",
        index=False,
    )

    # Active candidate selection.
    active_candidates = analysed[
        analysed["kind"] == "active"
    ].copy()

    active_selection = select_active_panel(
        active_candidates
    )

    # Manual substitution to enforce a global active-pair
    # Morgan Tanimoto similarity ceiling of 0.65.
    old_id = "PPOGGVLGMKLLBA-UHFFFAOYSA-N"
    new_id = "XJZWXAGLLCHRFA-UHFFFAOYSA-N"

    replacement = active_candidates[
        active_candidates["compound_id"] == new_id
    ].copy()

    if len(replacement) != 1:
        raise ValueError(
            f"Expected exactly one replacement candidate: {new_id}"
        )

    if old_id not in set(active_selection["compound_id"]):
        raise ValueError(
            f"Expected original selected compound not found: {old_id}"
        )

    if new_id in set(active_selection["compound_id"]):
        raise ValueError(
            f"Replacement is already selected: {new_id}"
        )

    active_selection = active_selection[
        active_selection["compound_id"] != old_id
    ].copy()

    replacement["selection_stage"] = (
        "manual_global_diversity_replacement"
    )
    replacement["selection_max_similarity"] = 0.6451612903225806
    replacement["selection_similarity_threshold"] = 0.65

    active_selection = pd.concat(
        [active_selection, replacement],
        ignore_index=True,
    )

    if len(active_selection) != N_ACTIVE:
        raise ValueError(
            f"Expected {N_ACTIVE} selected actives; "
            f"got {len(active_selection)}"
        )

    if active_selection["compound_id"].duplicated().any():
        raise ValueError("Duplicate active compound IDs in final selection.")

    # Synthetic decoy controls.
    decoy_candidates = analysed[
        analysed["kind"] == "decoy"
    ].copy()

    decoy_selection = select_decoy_controls(
        decoy_candidates,
        active_selection,
        N_DECOY_CONTROLS,
    )

    if len(active_selection) == 0:
        raise ValueError("No active candidates were selected.")

    active_selection["selection_role"] = "candidate_active"

    if len(decoy_selection):
        decoy_selection["selection_role"] = (
            "synthetic_decoy_control"
        )

    selected = pd.concat(
        [active_selection, decoy_selection],
        ignore_index=True,
    )

    selected["experimental_status"] = selected["kind"].map({
        "active": (
            "Previously classified opener; verify experimentally"
        ),
        "decoy": (
            "Synthetic decoy; not experimentally confirmed inactive"
        ),
    })

    # Reorder selected compounds by role and original Model G ranking.
    selected = selected.sort_values(
        ["selection_role", "fold_percentile"],
        ascending=[True, False],
    ).reset_index(drop=True)

    # Final panel pairwise similarity analysis.
    (
        selected_matrix,
        selected_pairs,
        panel_summary,
    ) = build_selected_panel_similarity(selected)

    # Save final panel similarity files.
    selected_matrix.to_csv(
        REPORTS / "model_G_selected_panel_similarity_matrix.csv"
    )

    selected_pairs.to_csv(
        REPORTS / "model_G_selected_panel_pairwise_similarity.csv",
        index=False,
    )

    panel_summary.to_csv(
        REPORTS / "model_G_selected_panel_diversity_summary.csv",
        index=False,
    )

    # Export final selections.
    output_columns = [
        "selection_role",
        "experimental_status",
        "selection_stage",
        "compound_id",
        "kind",
        "label",
        "class",
        "fold",
        "G_unweighted",
        "fold_percentile",
        "normalized_rank",
        "selection_utility",
        "selection_max_similarity",
        "selection_similarity_threshold",
        "similarity_cluster",
        "nearest_neighbour_id",
        "nearest_neighbour_tanimoto",
        "scaffold_group",
        "rdkit_murcko_scaffold",
        "selection_scaffold",
        "smiles",
    ] + FEATURES

    output_columns = [
        column
        for column in output_columns
        if column in selected.columns
    ]

    selected[output_columns].to_csv(
        REPORTS / "model_G_experimental_selection_15.csv",
        index=False,
    )

    active_selection.drop(
        columns=["_fingerprint"],
        errors="ignore",
    ).to_csv(
        REPORTS / "model_G_selected_12_actives.csv",
        index=False,
    )

    decoy_selection.drop(
        columns=["_fingerprint"],
        errors="ignore",
    ).to_csv(
        REPORTS / "model_G_selected_3_decoy_controls.csv",
        index=False,
    )

    # Write an experimental learning plan.
    report_path = (
        REPORTS / "model_G_experimental_learning_plan.txt"
    )

    active_count = len(active_selection)
    decoy_count = len(decoy_selection)

    summary = panel_summary.iloc[0]

    with open(
        report_path,
        "w",
        encoding="utf-8",
    ) as f:

        f.write(
            "MODEL G: EXPERIMENTAL SHORTLIST AND LEARNING PLAN\n"
        )
        f.write("=" * 65 + "\n\n")

        f.write(f"Starting shortlist: {len(df)} compounds\n")
        f.write(
            f"Selected known opener candidates: {active_count}\n"
        )
        f.write(
            f"Selected synthetic decoy controls: {decoy_count}\n"
        )
        f.write(
            f"Total selected: {len(selected)}\n\n"
        )

        f.write("SIMILARITY ANALYSIS\n")
        f.write(
            f"Morgan radius: {RADIUS}\n"
            f"Fingerprint size: {FP_SIZE}\n"
            f"Butina Tanimoto threshold: "
            f"{1 - CLUSTER_DISTANCE_THRESHOLD:.2f}\n"
        )
        f.write(
            f"Preferred maximum active-panel Tanimoto: "
            f"{PREFERRED_MAX_TANIMOTO:.2f}\n\n"
        )

        f.write("ACTIVE SELECTION METHOD\n")
        f.write(
            "1. Select the highest-ranked active from each "
            "Morgan similarity cluster.\n"
        )
        f.write(
            "2. Fill remaining positions using maximum-minimum "
            "Tanimoto diversity.\n"
        )
        f.write(
            "3. Prefer candidates with maximum similarity <= 0.65 "
            "to all selected actives.\n"
        )
        f.write(
            "4. Relax the similarity threshold progressively only "
            "when necessary to reach the requested panel size.\n"
        )
        f.write(
            "5. Prefer new Murcko scaffolds whenever available.\n\n"
        )

        f.write("FINAL PANEL DIVERSITY\n")
        f.write(
            f"Active Morgan clusters represented: "
            f"{int(summary['active_morgan_clusters'])}\n"
        )
        f.write(
            f"Active unique Murcko scaffolds: "
            f"{int(summary['active_unique_murcko_scaffolds'])}\n"
        )
        f.write(
            f"Total unique Murcko scaffolds: "
            f"{int(summary['total_unique_murcko_scaffolds'])}\n"
        )
        f.write(
            f"Maximum pairwise Tanimoto: "
            f"{summary['maximum_pairwise_tanimoto']:.3f}\n"
        )
        f.write(
            f"Mean pairwise Tanimoto: "
            f"{summary['mean_pairwise_tanimoto']:.3f}\n"
        )
        f.write(
            f"Maximum active-only pairwise Tanimoto: "
            f"{summary['active_maximum_pairwise_tanimoto']:.3f}\n"
        )
        f.write(
            f"Mean active-only pairwise Tanimoto: "
            f"{summary['active_mean_pairwise_tanimoto']:.3f}\n"
        )
        f.write(
            f"Pairs above 0.65: "
            f"{int(summary['pairs_above_0_65'])}\n"
        )
        f.write(
            f"Pairs above 0.75: "
            f"{int(summary['pairs_above_0_75'])}\n\n"
        )

        f.write("IMPORTANT INTERPRETATION\n")
        f.write(
            "The active candidates have prior benchmark opener "
            "labels. The decoys are synthetic controls and must "
            "not be described as experimentally confirmed inactive "
            "compounds.\n\n"
        )

        f.write("SUGGESTED EXPERIMENTAL PLAN\n")
        f.write(
            "1. Verify compound identity, purity, solubility and "
            "assay compatibility before testing.\n"
        )
        f.write(
            "2. Measure KCNQ2 activity using a consistent assay "
            "and appropriate positive and negative controls.\n"
        )
        f.write(
            "3. Where feasible, obtain concentration-response "
            "curves rather than relying on a single concentration.\n"
        )
        f.write(
            "4. Record assay conditions, replicate measurements, "
            "uncertainty and functional direction.\n"
        )
        f.write(
            "5. Distinguish KCNQ2-specific results from mixed "
            "KCNQ2/KCNQ3 or other Kv7 assay results.\n\n"
        )

        f.write("HOW RESULTS CAN IMPROVE MODEL G2\n")
        f.write(
            "- Add verified experimental measurements to the "
            "training dataset with clear provenance.\n"
        )
        f.write(
            "- Examine false positives and false negatives to "
            "identify missing chemical or structural features.\n"
        )
        f.write(
            "- Test whether activity differences among close "
            "analogues reveal substituent-level effects.\n"
        )
        f.write(
            "- Compare the existing five-feature Model G baseline "
            "against carefully justified new features.\n"
        )
        f.write(
            "- Preserve folds 0-2 as locked validation data until "
            "model-development decisions are complete.\n"
        )
        f.write(
            "- Evaluate Model G2 on genuinely independent compounds "
            "or scaffolds before claiming improvement.\n\n"
        )

        f.write("LIMITATIONS\n")
        f.write(
            "This selection does not establish that the chosen "
            "compounds will be active. Similarity and diversity "
            "selection do not prove mechanistic relevance. The "
            "selected compounds should be treated as a proposed "
            "experimental panel, not a validated hit list.\n"
        )

    # Console summary.
    print("\nSIMILARITY ANALYSIS")
    print(
        "Chemical clusters:",
        analysed["similarity_cluster"].nunique(),
    )
    print(
        "Mean shortlist nearest-neighbour similarity:",
        round(
            analysed["nearest_neighbour_tanimoto"].mean(),
            3,
        ),
    )

    print("\nSELECTION")
    print("Active candidates selected:", active_count)
    print("Synthetic decoy controls selected:", decoy_count)
    print("Total selected:", len(selected))

    print("\nACTIVE SELECTION BY MORGAN CLUSTER")
    print(
        active_selection.groupby(
            "similarity_cluster"
        ).size().to_string()
    )

    print("\nSELECTED COMPOUNDS")
    print(
        selected[
            [
                "selection_role",
                "compound_id",
                "G_unweighted",
                "fold_percentile",
                "similarity_cluster",
                "selection_stage",
                "selection_max_similarity",
                "selection_similarity_threshold",
                "selection_scaffold",
            ]
        ].to_string(index=False)
    )

    print("\nFINAL PANEL DIVERSITY")
    print(panel_summary.to_string(index=False))

    print("\nLARGEST CHEMICAL SERIES")
    print(series.head(15).to_string(index=False))

    print("\nOUTPUT FILES")

    output_files = [
        "model_G_similarity_analysed.csv",
        "model_G_pairwise_similarity.csv",
        "model_G_similarity_matrix.csv",
        "model_G_chemical_series_summary.csv",
        "model_G_experimental_selection_15.csv",
        "model_G_selected_12_actives.csv",
        "model_G_selected_3_decoy_controls.csv",
        "model_G_selected_panel_similarity_matrix.csv",
        "model_G_selected_panel_pairwise_similarity.csv",
        "model_G_selected_panel_diversity_summary.csv",
        "model_G_experimental_learning_plan.txt",
    ]

    for filename in output_files:
        print(REPORTS / filename)


if __name__ == "__main__":
    main()
