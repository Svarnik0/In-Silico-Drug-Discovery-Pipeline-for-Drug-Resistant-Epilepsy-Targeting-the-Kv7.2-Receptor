
from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors

files = {
    "DECOY": "docking/results/pore_7CR2/poses/DECOY02220.sdf",
    "ACTIVE": "docking/results/pore_7CR2/poses/BHFMDROWZJGHES-UHFFFAOYSA-N.sdf",
}

for name, path in files.items():
    mol = Chem.SDMolSupplier(path, removeHs=True)[0]

    if mol is None:
        print(f"\n{name}: Could not read SDF file: {path}")
        continue

    print(f"\n{'=' * 40}")
    print(name)
    print(f"{'=' * 40}")

    print("Heavy atoms:", mol.GetNumHeavyAtoms())
    print("Molecular weight:", round(Descriptors.MolWt(mol), 2))
    print("cLogP:", round(Descriptors.MolLogP(mol), 2))
    print("TPSA:", round(rdMolDescriptors.CalcTPSA(mol), 2))
    print("Rotatable bonds:", rdMolDescriptors.CalcNumRotatableBonds(mol))
    print("Aromatic rings:", rdMolDescriptors.CalcNumAromaticRings(mol))
