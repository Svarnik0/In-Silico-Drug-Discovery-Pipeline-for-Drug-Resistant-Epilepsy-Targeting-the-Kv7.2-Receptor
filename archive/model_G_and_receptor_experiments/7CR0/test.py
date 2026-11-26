
import os
import numpy as np
import pandas as pd

from rdkit import Chem
from rdkit.Chem import Crippen

from scipy.stats import spearmanr, mannwhitneyu

from sklearn.linear_model import LinearRegression
from sklearn.metrics import roc_auc_score


# ============================================================
# 1. CONFIGURATION
# ============================================================

SCORES_FILE = "../docking/results/pore_7CR2_scores_backup.csv"
DECOYS_FILE = "../data/processed/kv7_decoys_uncapped.csv"
BENCH_FILE = "../data/processed/kv7_benchmark_compounds.csv"

OUTPUT_DIR = "../reports"
OUTPUT_FILE = os.path.join(
    OUTPUT_DIR,
    "combined_docking_analysis.csv"
)

DECOY_THRESHOLD = -8.0


# ============================================================
# 2. LOAD DATA
# ============================================================

scores = pd.read_csv(SCORES_FILE)
decoys = pd.read_csv(DECOYS_FILE)

bench = pd.read_csv(BENCH_FILE)

actives = bench[
    bench["class"] == "opener_potent"
].copy()

decoys = decoys.copy()

print("=" * 60)
print("DOCKING ANALYSIS")
print("=" * 60)


# ============================================================
# 3. DECOY DOCKING THRESHOLD ANALYSIS
# ============================================================

decoy_scores = scores.loc[
    scores["kind"] == "decoy",
    "vina_score"
].dropna()

print("\n1. DECOY DOCKING THRESHOLD")

print("Number of decoys:", len(decoy_scores))

print(
    f"Fraction with Vina < {DECOY_THRESHOLD}:",
    round((decoy_scores < DECOY_THRESHOLD).mean(), 4)
)


# ============================================================
# 4. CALCULATE MOLECULAR DESCRIPTORS
# ============================================================

def calculate_descriptors(smiles):

    mol = Chem.MolFromSmiles(smiles)

    if mol is None:
        return pd.Series({
            "ha": np.nan,
            "clogp": np.nan
        })

    return pd.Series({
        "ha": mol.GetNumHeavyAtoms(),
        "clogp": Crippen.MolLogP(mol)
    })


actives[["ha", "clogp"]] = actives[
    "smiles"
].apply(calculate_descriptors)

decoys[["ha", "clogp"]] = decoys[
    "smiles"
].apply(calculate_descriptors)


# ============================================================
# 5. MERGE ACTIVE AND DECOY STRUCTURES WITH SCORES
# ============================================================

active_structures = actives[
    ["inchikey", "ha", "clogp"]
].rename(
    columns={"inchikey": "compound_id"}
)

decoy_structures = decoys[
    ["decoy_id", "ha", "clogp"]
].rename(
    columns={"decoy_id": "compound_id"}
)

structures = pd.concat(
    [active_structures, decoy_structures],
    ignore_index=True
)

m = scores[
    scores["kind"].isin(["active", "decoy"])
].merge(
    structures,
    on="compound_id",
    how="inner",
    validate="one_to_one"
)

m = m.dropna(
    subset=["vina_score", "ha", "clogp"]
).copy()

m["y"] = (m["kind"] == "active").astype(int)

# Higher values = more favorable docking
m["raw_vina"] = -m["vina_score"]

# Ligand efficiency
m["ligand_efficiency"] = (
    m["raw_vina"] / m["ha"]
)

print("\n2. MATCHED COMPOUNDS")

print("Total:", len(m))
print("Actives:", int(m["y"].sum()))
print("Decoys:", int((m["y"] == 0).sum()))

print("\nCompound counts:")
print(m["kind"].value_counts())


# ============================================================
# 6. MOLECULAR PROPERTY DISTRIBUTIONS
# ============================================================

print("\n3. DESCRIPTOR SUMMARIES")

for kind, group in m.groupby("kind"):

    print(
        f"\n{kind}:"
    )

    print(
        "Mean heavy atoms:",
        round(group["ha"].mean(), 2)
    )

    print(
        "Mean cLogP:",
        round(group["clogp"].mean(), 3)
    )

    print(
        "Mean Vina:",
        round(group["vina_score"].mean(), 3)
    )

    print(
        "Mean ligand efficiency:",
        round(group["ligand_efficiency"].mean(), 4)
    )


# ============================================================
# 7. ACTIVE VS DECOY SIZE AND LIPOPHILICITY TESTS
# ============================================================

active = m[m["kind"] == "active"]
decoy = m[m["kind"] == "decoy"]

print("\n4. ACTIVE VS DECOY STATISTICAL TESTS")

print("\nHeavy atom counts:")

print("Active:")
print(active["ha"].describe())

print("\nDecoy:")
print(decoy["ha"].describe())

print("\nHeavy atom difference:")
print(
    mannwhitneyu(
        active["ha"],
        decoy["ha"],
        alternative="two-sided"
    )
)

print("\ncLogP difference:")
print(
    mannwhitneyu(
        active["clogp"],
        decoy["clogp"],
        alternative="two-sided"
    )
)


# ============================================================
# 8. SIZE AND LIPOPHILICITY CORRELATIONS
# ============================================================

print("\n5. DESCRIPTOR CORRELATIONS")

for kind, group in m.groupby("kind"):

    print(f"\n{kind}:")

    print(
        "Heavy atoms vs favorable Vina:",
        spearmanr(
            group["ha"],
            group["raw_vina"]
        )
    )

    print(
        "cLogP vs favorable Vina:",
        spearmanr(
            group["clogp"],
            group["raw_vina"]
        )
    )

    print(
        "Heavy atoms vs ligand efficiency:",
        spearmanr(
            group["ha"],
            group["ligand_efficiency"]
        )
    )


# ============================================================
# 9. DECOY-ONLY DESCRIPTOR AUC ANALYSIS
# ============================================================

print("\n6. DECOY-ONLY ANALYSIS")

print("Decoy count:", len(decoy))

print(
    "Size vs Vina:",
    spearmanr(
        decoy["ha"],
        decoy["raw_vina"]
    )
)

print(
    "Size vs ligand efficiency:",
    spearmanr(
        decoy["ha"],
        decoy["ligand_efficiency"]
    )
)

print(
    "Mean heavy atoms:",
    round(decoy["ha"].mean(), 2)
)

print(
    "Mean Vina score:",
    round(decoy["vina_score"].mean(), 3)
)

print(
    "Mean ligand efficiency:",
    round(decoy["ligand_efficiency"].mean(), 4)
)


# ============================================================
# 10. RAW AND DESCRIPTOR-ONLY AUC
# ============================================================

print("\n7. POOLED ROC-AUC ANALYSIS")

auc_metrics = {
    "raw_vina": m["raw_vina"],
    "heavy_atoms_larger": m["ha"],
    "heavy_atoms_smaller": -m["ha"],
    "clogp_higher": m["clogp"],
    "clogp_lower": -m["clogp"],
    "ligand_efficiency": m["ligand_efficiency"]
}

for name, values in auc_metrics.items():

    auc = roc_auc_score(
        m["y"],
        values
    )

    print(
        name,
        "AUC:",
        round(auc, 4)
    )


# ============================================================
# 11. CROSS-FITTED DECOY-ONLY SCORE CORRECTIONS
# ============================================================

m["size_adjusted"] = np.nan

m["lipophilicity_adjusted"] = np.nan

m["size_lipophilicity_adjusted"] = np.nan


for fold in sorted(m["fold"].dropna().unique()):

    train = m[
        (m["kind"] == "decoy") &
        (m["fold"] != fold)
    ]

    test = m[
        m["fold"] == fold
    ]

    if len(train) < 2:
        raise ValueError(
            f"Insufficient decoy training compounds for fold {fold}"
        )

    # --------------------------------------------------------
    # Size-only correction
    # --------------------------------------------------------

    model_size = LinearRegression()

    model_size.fit(
        train[["ha"]],
        train["raw_vina"]
    )

    predicted_size = model_size.predict(
        test[["ha"]]
    )

    m.loc[test.index, "size_adjusted"] = (
        test["raw_vina"].to_numpy()
        - predicted_size
    )

    # --------------------------------------------------------
    # cLogP-only correction
    # --------------------------------------------------------

    model_logp = LinearRegression()

    model_logp.fit(
        train[["clogp"]],
        train["raw_vina"]
    )

    predicted_logp = model_logp.predict(
        test[["clogp"]]
    )

    m.loc[
        test.index,
        "lipophilicity_adjusted"
    ] = (
        test["raw_vina"].to_numpy()
        - predicted_logp
    )

    # --------------------------------------------------------
    # Combined size + cLogP correction
    # --------------------------------------------------------

    model_both = LinearRegression()

    model_both.fit(
        train[["ha", "clogp"]],
        train["raw_vina"]
    )

    predicted_both = model_both.predict(
        test[["ha", "clogp"]]
    )

    m.loc[
        test.index,
        "size_lipophilicity_adjusted"
    ] = (
        test["raw_vina"].to_numpy()
        - predicted_both
    )


# ============================================================
# 12. COMPARE CROSS-FITTED AUC PERFORMANCE
# ============================================================

metrics = [
    "raw_vina",
    "ligand_efficiency",
    "size_adjusted",
    "lipophilicity_adjusted",
    "size_lipophilicity_adjusted"
]

print("\n8. OVERALL CROSS-FITTED AUC")

for metric in metrics:

    valid = m.dropna(
        subset=["y", metric]
    )

    auc = roc_auc_score(
        valid["y"],
        valid[metric]
    )

    print(
        metric,
        "AUC:",
        round(auc, 4)
    )


# ============================================================
# 13. FOLD-SPECIFIC AUC PERFORMANCE
# ============================================================

print("\n9. AUC BY FOLD")

for fold, group in m.groupby("fold"):

    print(f"\nFold {fold}")

    for metric in metrics:

        valid = group.dropna(
            subset=["y", metric]
        )

        if valid["y"].nunique() < 2:
            print(metric, "AUC: undefined (one class)")
            continue

        auc = roc_auc_score(
            valid["y"],
            valid[metric]
        )

        print(
            metric,
            "AUC:",
            round(auc, 4)
        )


# ============================================================
# 14. SAVE RESULTS
# ============================================================

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)

m.to_csv(
    OUTPUT_FILE,
    index=False
)

print("\n" + "=" * 60)
print("ANALYSIS COMPLETE")
print("=" * 60)

print("\nSaved results:")
print(OUTPUT_FILE)
