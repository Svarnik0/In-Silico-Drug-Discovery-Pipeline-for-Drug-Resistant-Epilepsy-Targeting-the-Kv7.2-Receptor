
import json
import pandas as pd

h = pd.read_csv(
    "reports/structural_interaction_fingerprints_pose_level.csv"
)
p = pd.read_csv(
    "reports/retigabine_pharmacophore_pose_details.csv"
)

rows = []

for _, r in h.iterrows():
    try:
        bonds = (
            json.loads(r["hydrogen_bonds"])
            if isinstance(r["hydrogen_bonds"], str)
            else []
        )
    except (ValueError, TypeError):
        bonds = []

    residues = {
        tuple(b.get("protein_residue", []))
        for b in bonds
        if b.get("protein_residue")
    }

    rows.append({
        "compound_id": r["compound_id"],
        "pose": int(r["pose_index"]),
        "fp_W236": int(("A", "TRP", 236) in residues),
        "fp_S303": int(("B", "SER", 303) in residues),
        "fp_L299": int(("B", "LEU", 299) in residues),
        "fp_F305": int(("A", "PHE", 305) in residues),
        "fp_n_hbonds": int(r["n_hbonds"]),
    })

f = pd.DataFrame(rows)

m = p.merge(
    f,
    on=["compound_id", "pose"],
    how="inner"
)

print("Matched pose rows:", len(m), "of", len(p))

comparisons = [
    ("w236_hb", "fp_W236"),
    ("s303_hb", "fp_S303"),
    ("l299_hb", "fp_L299"),
    ("f305_hb", "fp_F305"),
]

for x, y in comparisons:
    a = m[x].fillna(0).astype(int)
    b = m[y]

    print("\n", x, "vs", y)
    print("Pharmacophore positives:", int(a.sum()))
    print("Fingerprint positives:", int(b.sum()))
    print("Both positive:", int(((a == 1) & (b == 1)).sum()))
    print("Pharmacophore only:", int(((a == 1) & (b == 0)).sum()))
    print("Fingerprint only:", int(((a == 0) & (b == 1)).sum()))

print("\nFingerprint residue frequencies:")
print(m[["fp_W236", "fp_S303", "fp_L299", "fp_F305"]].sum().to_string())
