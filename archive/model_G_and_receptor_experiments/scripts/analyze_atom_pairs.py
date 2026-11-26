
from pathlib import Path
import numpy as np
from rdkit import Chem

POSES = Path("docking/results/pore_7CR2/poses")
RECEPTOR = Path("docking/receptors/pore_7CR2_receptor_meeko.pdb")

LIGANDS = {
    "DECOY": POSES / "DECOY02220.sdf",
    "ACTIVE": POSES / "BHFMDROWZJGHES-UHFFFAOYSA-N.sdf",
}


def read_protein(path):
    coords, elements, labels = [], [], []

    for line in path.read_text().splitlines():
        if not line.startswith(("ATOM  ", "HETATM")):
            continue

        element = line[76:78].strip().upper()
        if element not in {"C", "N", "O", "S", "P"}:
            continue

        try:
            xyz = [
                float(line[30:38]),
                float(line[38:46]),
                float(line[46:54]),
            ]
        except ValueError:
            continue

        label = (
            f"{line[17:20].strip()} "
            f"{line[21:22].strip()}{line[22:26].strip()} "
            f"{line[12:16].strip()}"
        )

        coords.append(xyz)
        elements.append(element)
        labels.append(label)

    return np.asarray(coords), elements, labels


protein_coords, protein_elements, protein_labels = read_protein(RECEPTOR)

for name, path in LIGANDS.items():
    mol = Chem.SDMolSupplier(str(path), removeHs=True)[0]

    if mol is None:
        print(f"Could not read {path}")
        continue

    conf = mol.GetConformer()
    ligand_coords = np.asarray([
        list(conf.GetAtomPosition(i))
        for i in range(mol.GetNumAtoms())
    ])

    distances = np.linalg.norm(
        ligand_coords[:, None, :] - protein_coords[None, :, :],
        axis=2,
    )

    print("\n" + "=" * 65)
    print(name)
    print("=" * 65)

    pairs = np.argwhere(distances < 3.6)
    pairs = sorted(pairs, key=lambda p: distances[p[0], p[1]])

    print("\nAll atom pairs within 3.6 A:")

    for i, j in pairs:
        atom = mol.GetAtomWithIdx(int(i))
        neighbors = ",".join(
            n.GetSymbol() for n in atom.GetNeighbors()
        )

        print(
            f"Ligand atom {i:2d} "
            f"{atom.GetSymbol():2s} "
            f"(neighbors: {neighbors:8s}) -- "
            f"{protein_labels[j]:18s} "
            f"{protein_elements[j]:2s} "
            f"{distances[i, j]:.2f} A"
        )

    print("\nPotential N/O polar atom pairs within 3.6 A:")

    polar_count = 0
    for i, j in pairs:
        ligand_element = mol.GetAtomWithIdx(int(i)).GetSymbol().upper()
        protein_element = protein_elements[j]

        if ligand_element in {"N", "O"} and protein_element in {"N", "O"}:
            polar_count += 1
            print(
                f"  Ligand {i} ({ligand_element}) -- "
                f"{protein_labels[j]} ({protein_element}): "
                f"{distances[i, j]:.2f} A"
            )

    if polar_count == 0:
        print("  None")
