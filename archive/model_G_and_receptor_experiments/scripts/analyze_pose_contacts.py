
from pathlib import Path
import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors

BASE = Path("docking")
POSES = BASE / "results" / "pore_7CR2" / "poses"
RECEPTOR = BASE / "receptors" / "pore_7CR2_receptor_meeko.pdb"

LIGANDS = {
    "DECOY": POSES / "DECOY02220.sdf",
    "ACTIVE": POSES / "BHFMDROWZJGHES-UHFFFAOYSA-N.sdf",
}


def read_protein(path):
    coords = []
    elements = []
    residues = []

    for line in path.read_text().splitlines():
        if not line.startswith(("ATOM  ", "HETATM")):
            continue

        element = line[76:78].strip().upper()
        if not element or element in {"H", "D"}:
            continue

        try:
            xyz = [
                float(line[30:38]),
                float(line[38:46]),
                float(line[46:54]),
            ]
        except ValueError:
            continue

        atom_name = line[12:16].strip()
        resname = line[17:20].strip()
        chain = line[21:22].strip()
        resnum = line[22:26].strip()

        coords.append(xyz)
        elements.append(element)
        residues.append(
            f"{resname}_{chain}_{resnum}_{atom_name}"
        )

    return np.asarray(coords), elements, residues


def analyze(name, path, protein_coords, protein_elements, protein_labels):
    mol = Chem.SDMolSupplier(str(path), removeHs=False)[0]
    if mol is None:
        raise ValueError(f"Could not read {path}")

    mol = Chem.RemoveHs(mol)
    conf = mol.GetConformer()

    ligand_coords = np.asarray([
        list(conf.GetAtomPosition(i))
        for i in range(mol.GetNumAtoms())
    ])

    ligand_elements = [
        atom.GetSymbol().upper() for atom in mol.GetAtoms()
    ]

    # Distances between every ligand and protein heavy atom.
    distances = np.linalg.norm(
        ligand_coords[:, None, :] - protein_coords[None, :, :],
        axis=2,
    )

    print("\n" + "=" * 65)
    print(name)
    print("=" * 65)

    print("Heavy atoms:", mol.GetNumHeavyAtoms())
    print("Molecular weight:", round(Descriptors.MolWt(mol), 2))
    print("cLogP:", round(Descriptors.MolLogP(mol), 2))
    print("TPSA:", round(rdMolDescriptors.CalcTPSA(mol), 2))
    print("Rotatable bonds:", rdMolDescriptors.CalcNumRotatableBonds(mol))
    print("Aromatic rings:", rdMolDescriptors.CalcNumAromaticRings(mol))

    for cutoff in (2.2, 3.0, 3.5, 4.0, 4.5):
        pairs = np.argwhere(distances < cutoff)
        residues = {
            protein_labels[j].split("_")[0] + "_" +
            protein_labels[j].split("_")[1] + "_" +
            protein_labels[j].split("_")[2]
            for i, j in pairs
        }
        print(
            f"Contacts < {cutoff:.1f} A: "
            f"{len(pairs)} atom pairs; "
            f"{len(residues)} distinct residues"
        )

    # Residues with the most contacts within 4 A.
    pairs = np.argwhere(distances < 4.0)
    counts = {}

    for i, j in pairs:
        residue = "_".join(protein_labels[j].split("_")[:3])
        counts[residue] = counts.get(residue, 0) + 1

    print("\nMost-contacted residues (<4 A):")
    for residue, count in sorted(
        counts.items(), key=lambda x: x[1], reverse=True
    )[:15]:
        print(f"  {residue}: {count} atom pairs")

    # Potentially concerning very close heavy-atom contacts.
    close_pairs = np.argwhere(distances < 2.2)

    print("\nVery close contacts (<2.2 A):")
    if len(close_pairs) == 0:
        print("  None")
    else:
        for i, j in close_pairs[:20]:
            print(
                f"  Ligand atom {i} ({ligand_elements[i]}) -- "
                f"{protein_labels[j]} "
                f"({protein_elements[j]}): "
                f"{distances[i, j]:.2f} A"
            )


protein_coords, protein_elements, protein_labels = read_protein(RECEPTOR)

print("Protein heavy atoms:", len(protein_coords))

for name, path in LIGANDS.items():
    analyze(
        name, path,
        protein_coords, protein_elements, protein_labels
    )
