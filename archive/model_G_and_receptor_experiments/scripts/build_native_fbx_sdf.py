
from Bio.PDB import PDBParser
from Bio.PDB.MMCIF2Dict import MMCIF2Dict
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors
from rdkit.Geometry import Point3D
import numpy as np
from pathlib import Path

# Input files
cif_file = Path("../ligands/FBX.cif")
pdb_file = Path("../docking/receptors/pore_7CR2_ligand_ref.pdb")
output_file = Path("../ligands/FBX_native.sdf")

# Read official FBX chemical-component dictionary
d = MMCIF2Dict(str(cif_file))

atom_names = d["_chem_comp_atom.atom_id"]
elements = d["_chem_comp_atom.type_symbol"]

charges = d.get("_chem_comp_atom.charge", ["0"] * len(atom_names))

bond_a = d["_chem_comp_bond.atom_id_1"]
bond_b = d["_chem_comp_bond.atom_id_2"]
bond_orders = d["_chem_comp_bond.value_order"]

# Read experimental ligand coordinates
structure = PDBParser(QUIET=True).get_structure("native", str(pdb_file))
residue = next(r for r in structure.get_residues() if r.resname == "FBX")

coordinates = {
    atom.name: atom.coord
    for atom in residue.get_atoms()
}

# Verify every dictionary atom has an experimental coordinate
missing = sorted(set(atom_names) - set(coordinates))
extra = sorted(set(coordinates) - set(atom_names))

if missing or extra:
    raise ValueError(
        f"Atom-name mismatch. Missing: {missing}; extra: {extra}"
    )

# Build RDKit molecule using official atom and bond definitions
rw = Chem.RWMol()

for i, (name, element, charge) in enumerate(
    zip(atom_names, elements, charges)
):
    atom = Chem.Atom(element)

    if charge not in (".", "?", ""):
        atom.SetFormalCharge(int(charge))

    atom.SetNoImplicit(True)
    atom.SetProp("atomLabel", name)
    atom.SetAtomMapNum(i + 1)

    rw.AddAtom(atom)

bond_type_map = {
    "SING": Chem.BondType.SINGLE,
    "DOUB": Chem.BondType.DOUBLE,
    "TRIP": Chem.BondType.TRIPLE,
    "AROM": Chem.BondType.AROMATIC,
}

atom_index = {name: i for i, name in enumerate(atom_names)}

for a, b, order in zip(bond_a, bond_b, bond_orders):
    if order not in bond_type_map:
        raise ValueError(f"Unsupported bond order: {order}")

    rw.AddBond(atom_index[a], atom_index[b], bond_type_map[order])

mol = rw.GetMol()
Chem.SanitizeMol(mol)

# Attach exact experimental coordinates in dictionary atom order
conf = Chem.Conformer(len(atom_names))

for i, name in enumerate(atom_names):
    xyz = coordinates[name]
    conf.SetAtomPosition(
        i,
        Point3D(float(xyz[0]), float(xyz[1]), float(xyz[2]))
    )

mol.AddConformer(conf, assignId=True)

# Verify atom count and formula
print("Atoms:", mol.GetNumAtoms())
print("Formula:", rdMolDescriptors.CalcMolFormula(mol))
print("Conformers:", mol.GetNumConformers())

# Verify coordinates against experimental PDB
differences = []

for i, name in enumerate(atom_names):
    expected = coordinates[name]
    observed = np.array(mol.GetConformer().GetAtomPosition(i))
    differences.append(np.linalg.norm(observed - expected))

print("Maximum coordinate difference:", max(differences), "A")

# Write SDF
writer = Chem.SDWriter(str(output_file))
writer.write(mol)
writer.close()

print("Saved:", output_file)
