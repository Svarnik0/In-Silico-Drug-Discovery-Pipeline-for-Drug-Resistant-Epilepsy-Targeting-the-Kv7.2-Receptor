
from Bio.PDB import MMCIFParser
import numpy as np

PDB = "data/raw/pdb/7CR2.cif"

structure = MMCIFParser(QUIET=True).get_structure("7CR2", PDB)
model = structure[0]

ligand = next(
    r for r in model["A"]
    if r.resname == "FBX" and r.id[1] == 801
)

def distance(a, b):
    return np.linalg.norm(a.coord - b.coord)

checks = [
    ("W236", "TRP", 236, ["NE1"], ["O2", "O3"]),
    ("S303", "SER", 303, ["OG"], ["O2", "O3"]),
    ("L299", "LEU", 299, ["O"], ["N4", "N5", "N6"]),
    ("F305", "PHE", 305, ["O"], ["N4", "N5", "N6"]),
]

print("Native ligand: chain A, FBX 801")
print("=" * 65)

for label, resname, resnum, protein_atoms, ligand_atoms in checks:
    print(f"\n{label}:")
    results = []

    for chain in model:
        residues = [
            r for r in chain
            if r.resname == resname and r.id[1] == resnum
        ]

        for residue in residues:
            for pa in protein_atoms:
                if pa not in residue:
                    continue

                for la in ligand_atoms:
                    if la not in ligand:
                        continue

                    d = distance(residue[pa], ligand[la])
                    results.append(
                        (d, chain.id, pa, la)
                    )

    for d, chain, pa, la in sorted(results)[:8]:
        print(
            f"  protein chain {chain}: "
            f"{pa} -- ligand {la}: {d:.3f} A"
        )
