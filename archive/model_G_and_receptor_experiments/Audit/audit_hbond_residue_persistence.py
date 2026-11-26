
import json
import numpy as np
import pandas as pd

FILE = "reports/structural_interaction_fingerprints_pose_level.csv"

df = pd.read_csv(FILE)

def has_residue_hbond(value, target):
    try:
        bonds = json.loads(value) if isinstance(value, str) else []
    except (ValueError, TypeError):
        bonds = []

    return int(any(
        b.get("protein_residue") == target
        for b in bonds
    ))

df["hb_W236"] = df["hydrogen_bonds"].apply(
    lambda x: has_residue_hbond(x, ["A", "TRP", 236])
)
df["hb_S303"] = df["hydrogen_bonds"].apply(
    lambda x: has_residue_hbond(x, ["B", "SER", 303])
)

print("Pose rows:", len(df))
print("Compounds:", df["compound_id"].nunique())

for residue in ["W236", "S303"]:
    col = "hb_" + residue

    compound = (
        df.groupby(["compound_id", "kind"], as_index=False)
        .agg(
            pose_frequency=(col, "mean"),
            positive_poses=(col, "sum"),
            n_poses=(col, "count")
        )
    )

    compound["persistent_5_of_9"] = (
        compound["positive_poses"] >= 5
    ).astype(int)

    print("\n" + "=" * 60)
    print(residue, "POSE PERSISTENCE")

    print("\nActive versus decoy:")
    print(
        compound.groupby("kind").agg(
            compounds=("compound_id", "count"),
            mean_pose_frequency=("pose_frequency", "mean"),
            median_pose_frequency=("pose_frequency", "median"),
            compounds_with_any=("positive_poses",
                                lambda x: int((x > 0).sum())),
            persistent_compounds=("persistent_5_of_9", "sum"),
            mean_positive_poses=("positive_poses", "mean")
        ).round(4).to_string()
    )

    print("\nPose frequency by label:")
    print(
        compound.groupby("kind")["pose_frequency"]
        .describe()
        .round(4).to_string()
    )

    print("\nCompounds with at least 5 positive poses:")
    print(
        compound.groupby("kind")["persistent_5_of_9"]
        .sum().to_string()
    )

    print("\nPose count distribution:")
    print(compound["n_poses"].value_counts().sort_index().to_string())
