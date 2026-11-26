
from rdkit import Chem

files = {
    "DECOY": "docking/results/pore_7CR2/poses/DECOY02220.sdf",
    "ACTIVE": "docking/results/pore_7CR2/poses/BHFMDROWZJGHES-UHFFFAOYSA-N.sdf",
}

for name, path in files.items():
    mol = Chem.SDMolSupplier(path, removeHs=False)[0]

    if mol is None:
        print("Could not read:", path)
        continue

    print("\n" + "=" * 60)
    print(name)
    print("=" * 60)

    for atom in mol.GetAtoms():
        if atom.GetSymbol() not in ("N", "O", "S", "F"):
            continue

        idx = atom.GetIdx()
        pos = mol.GetConformer().GetAtomPosition(idx)

        neighbors = []
        for neighbor in atom.GetNeighbors():
            bond = mol.GetBondBetweenAtoms(idx, neighbor.GetIdx())
            neighbors.append(
                f"{neighbor.GetSymbol()}{neighbor.GetIdx()}"
                f"(bond={bond.GetBondType()})"
            )

        print(
            f"Atom {idx}: {atom.GetSymbol()}, "
            f"formal charge={atom.GetFormalCharge()}, "
            f"aromatic={atom.GetIsAromatic()}, "
            f"hybridization={atom.GetHybridization()}, "
            f"neighbors={neighbors}, "
            f"position=({pos.x:.2f}, {pos.y:.2f}, {pos.z:.2f})"
        )
