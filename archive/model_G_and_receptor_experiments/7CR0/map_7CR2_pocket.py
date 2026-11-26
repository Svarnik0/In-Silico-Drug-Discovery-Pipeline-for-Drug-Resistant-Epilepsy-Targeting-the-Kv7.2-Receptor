from Bio.PDB import MMCIFParser
from Bio.PDB import PDBParser
from scipy.spatial.distance import cdist
import numpy as np

# Load structures
parser = MMCIFParser(QUIET=True)
s2 = parser.get_structure("7CR2", "data/raw/pdb/7CR2.cif")

# Load the existing 7CR2 ligand reference
pdb_parser = PDBParser(QUIET=True)
lig = pdb_parser.get_structure(
    "ligand",
    "docking/receptors/pore_7CR2_ligand_ref.pdb"
)

lig_atoms = [
    a for a in lig.get_atoms()
    if a.element not in ("H", "D")
]

lig_xyz = np.array([a.coord for a in lig_atoms])

print("7CR2 retigabine pocket contacts")
print("=" * 65)

for chain in s2[0]:
    atoms = [
        a for a in chain.get_atoms()
        if a.element not in ("H", "D")
        and a.get_parent().id[0] == " "
    ]

    if not atoms:
        continue

    xyz = np.array([a.coord for a in atoms])
    distances = cdist(lig_xyz, xyz)

    contacts_5 = np.sum(distances < 5.0)
    contacts_8 = np.sum(distances < 8.0)
    minimum = distances.min()

    residue_contacts = set()

    for j, atom in enumerate(atoms):
        if np.min(distances[:, j]) < 5.0:
            residue = atom.get_parent()
            residue_contacts.add(
                f"{residue.resname}{residue.id[1]}"
            )

    print(
        f"Chain {chain.id}: "
        f"min={minimum:.2f} A, "
        f"atom contacts <5 A={contacts_5}, "
        f"<8 A={contacts_8}"
    )
    print("  Residues:", ", ".join(sorted(residue_contacts)))