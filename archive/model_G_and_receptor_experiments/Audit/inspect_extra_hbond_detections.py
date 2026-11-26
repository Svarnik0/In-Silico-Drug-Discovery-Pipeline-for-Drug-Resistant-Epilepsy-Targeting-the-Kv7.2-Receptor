
import json
import pandas as pd

h = pd.read_csv(
    "reports/structural_interaction_fingerprints_pose_level.csv"
)
p = pd.read_csv(
    "reports/retigabine_pharmacophore_pose_details.csv"
)

m = p.merge(
    h,
    left_on=["compound_id", "pose"],
    right_on=["compound_id", "pose_index"],
    how="inner"
)

for residue, flag, chain, resname, resnum in [
    ("W236", "w236_hb", "A", "TRP", 236),
    ("S303", "s303_hb", "B", "SER", 303),
]:
    extra = []

    for _, r in m.iterrows():
        if int(r[flag] if pd.notna(r[flag]) else 0) != 0:
            continue

        try:
            bonds = json.loads(r["hydrogen_bonds"])
        except (ValueError, TypeError):
            bonds = []

        for b in bonds:
            if b.get("protein_residue") == [chain, resname, resnum]:
                extra.append({
                    "compound_id": r["compound_id"],
                    "kind": r["kind_x"],
                    "pose": r["pose"],
                    "direction": b.get("direction"),
                    "donor": b.get("protein_donor"),
                    "ligand_acceptor_index": b.get("ligand_acceptor_index"),
                    "D_A_A": b.get("D_A_A"),
                    "H_A_A": b.get("H_A_A"),
                    "D_H_A_deg": b.get("D_H_A_deg"),
                })

    d = pd.DataFrame(extra)

    print("\n" + "=" * 65)
    print(residue, "additional interactions:", len(d))

    if len(d):
        print("\nGeometry summary:")
        print(d[["D_A_A", "H_A_A", "D_H_A_deg"]].describe().round(3))

        print("\nDirection counts:")
        print(d["direction"].value_counts().to_string())

        print("\nExamples:")
        print(d.head(12).to_string(index=False))

