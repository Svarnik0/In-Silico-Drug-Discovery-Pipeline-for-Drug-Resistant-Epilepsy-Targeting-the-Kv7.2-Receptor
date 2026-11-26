
from Bio.PDB import PDBParser
from scipy.spatial.distance import cdist
import numpy as np

parser = PDBParser(QUIET=True)

ligand = parser.get_structure(
    "ligand", "docking/receptors/pore_7CR0_ligand_ref.pdb"
)

lig_atoms = [
    a for a in ligand.get_atoms()
    if a.element not in ("H", "D")
]
lig_xyz = np.array([a.coord for a in lig_atoms])

receptors = {
    "7CR0_apo": "docking/receptors/pore_7CR0_receptor.pdb",
    "7CR0_TRP236_control": (
        "docking/receptors/pore_7CR0_rotamer_receptor.pdb"
    ),
}

for label, path in receptors.items():
    receptor = parser.get_structure(label, path)

    rec_atoms = [
        a for a in receptor.get_atoms()
        if a.element not in ("H", "D")
    ]
    rec_xyz = np.array([a.coord for a in rec_atoms])

    distances = cdist(lig_xyz, rec_xyz)

    print("\n", label)
    print("=" * 65)
    print("Minimum distance:", round(float(distances.min()), 3), "A")
    print("Atom pairs <2 A:", int(np.sum(distances < 2.0)))
    print("Atom pairs <2.5 A:", int(np.sum(distances < 2.5)))
    print("Atom pairs <3 A:", int(np.sum(distances < 3.0)))
    print("Atom pairs <5 A:", int(np.sum(distances < 5.0)))

    # Count close contacts by receptor residue.
    residue_counts = {}

    for i, j in zip(*np.where(distances < 2.5)):
        atom = rec_atoms[j]
        residue = atom.get_parent()
        chain = residue.get_parent()

        key = (
            chain.id,
            residue.resname,
            residue.id[1]
        )
        residue_counts[key] = residue_counts.get(key, 0) + 1

    print("Residues with contacts <2.5 A:")
    for key, count in sorted(residue_counts.items()):
        print(f"  Chain {key[0]} {key[1]}{key[2]}: {count}")
