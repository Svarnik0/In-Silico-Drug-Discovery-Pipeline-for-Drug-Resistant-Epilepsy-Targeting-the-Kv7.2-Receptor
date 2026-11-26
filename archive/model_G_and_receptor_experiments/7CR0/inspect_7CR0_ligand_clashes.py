from Bio.PDB import PDBParser
from scipy.spatial.distance import cdist
import numpy as np

parser = PDBParser(QUIET=True)

ligand = parser.get_structure(
    "ligand", "docking/receptors/pore_7CR0_ligand_ref.pdb"
)

receptor = parser.get_structure(
    "receptor", "docking/receptors/pore_7CR0_receptor.pdb"
)

lig_atoms = [
    a for a in ligand.get_atoms()
    if a.element not in ("H", "D")
]

rec_atoms = [
    a for a in receptor.get_atoms()
    if a.element not in ("H", "D")
]

lig_xyz = np.array([a.coord for a in lig_atoms])
rec_xyz = np.array([a.coord for a in rec_atoms])

dist = cdist(lig_xyz, rec_xyz)

print("Closest ligand-receptor atom pairs")
print("=" * 75)

pairs = []

for i, j in zip(*np.where(dist < 3.0)):
    la = lig_atoms[i]
    ra = rec_atoms[j]
    residue = ra.get_parent()
    chain = residue.get_parent()

    pairs.append((
        dist[i, j],
        la.get_name(),
        ra.get_name(),
        chain.id,
        residue.resname,
        residue.id[1]
    ))

for d, latom, ratom, chain, resname, resnum in sorted(pairs)[:60]:
    print(
        f"{d:6.3f} A | ligand {latom:5s} | "
        f"chain {chain} {resname}{resnum} atom {ratom}"
    )

print("\nContact counts by receptor chain (<2 A):")
for chain_id in ("A", "B", "D"):
    indices = [
        j for j, a in enumerate(rec_atoms)
        if a.get_parent().get_parent().id == chain_id
    ]

    if indices:
        print(
            chain_id,
            int(np.sum(dist[:, indices] < 2.0))
        )