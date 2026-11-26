
from pathlib import Path
import numpy as np
from rdkit import Chem

POSES = Path("docking/results/pore_7CR2/poses")
RECEPTOR = Path("docking/receptors/pore_7CR2_receptor_H.pdb")

ACTIVE = POSES / "BHFMDROWZJGHES-UHFFFAOYSA-N.sdf"


def angle(a, b, c):
    """Angle ABC in degrees."""
    v1 = a - b
    v2 = c - b

    cosine = np.dot(v1, v2) / (
        np.linalg.norm(v1) * np.linalg.norm(v2)
    )

    return np.degrees(np.arccos(np.clip(cosine, -1, 1)))


mol = Chem.SDMolSupplier(str(ACTIVE), removeHs=False)[0]

if mol is None:
    raise RuntimeError("Could not read active SDF")

conf = mol.GetConformer()

# Ligand N10 and its attached hydrogen.
n10 = np.array(conf.GetAtomPosition(10))

n10_h = [
    np.array(conf.GetAtomPosition(n.GetIdx()))
    for n in mol.GetAtomWithIdx(10).GetNeighbors()
    if n.GetSymbol() == "H"
]

# Ligand carbonyl oxygen O0.
o0 = np.array(conf.GetAtomPosition(0))

# Read hydrogenated receptor.
protein_atoms = []

for line in RECEPTOR.read_text().splitlines():
    if not line.startswith(("ATOM  ", "HETATM")):
        continue

    element = line[76:78].strip().upper()

    try:
        xyz = np.array([
            float(line[30:38]),
            float(line[38:46]),
            float(line[46:54]),
        ])
    except ValueError:
        continue

    atom_name = line[12:16].strip()
    resname = line[17:20].strip()
    chain = line[21:22].strip()
    resnum = line[22:26].strip()

    protein_atoms.append(
        (xyz, element, atom_name, resname, chain, resnum)
    )


def nearest_hydrogens(target, donor_residue):
    candidates = []

    for xyz, element, atom_name, resname, chain, resnum in protein_atoms:
        if element != "H":
            continue

        if (resname, chain, resnum) != donor_residue:
            continue

        distance = np.linalg.norm(xyz - target)

        if distance < 1.4:
            candidates.append((distance, xyz, atom_name))

    return candidates


print("\nACTIVE O0 -- SER B303 OG")

ser_og = [
    atom for atom in protein_atoms
    if atom[2:6] == ("OG", "SER", "B", "303")
]

if not ser_og:
    print("SER B303 OG not found in receptor")
else:
    og = ser_og[0][0]
    print("O0--OG distance:", round(np.linalg.norm(o0 - og), 2), "A")

    hs = nearest_hydrogens(og, ("SER", "B", "303"))

    if hs:
        for distance, h, atom_name in hs:
            print(
                "Serine hydrogen:", atom_name,
                "O-H distance:", round(distance, 2), "A",
                "O-H...O angle:", round(angle(og, h, o0), 1), "degrees"
            )
    else:
        print("No serine hydroxyl hydrogen found within 1.4 A")


print("\nACTIVE N10 -- LEU B299 O")

leu_o = [
    atom for atom in protein_atoms
    if atom[2:6] == ("O", "LEU", "B", "299")
]

if not leu_o:
    print("LEU B299 O not found in receptor")
else:
    acceptor = leu_o[0][0]

    for h in n10_h:
        print(
            "N10--O distance:",
            round(np.linalg.norm(n10 - acceptor), 2), "A"
        )

        print(
            "N-H...O angle:",
            round(angle(n10, h, acceptor), 1), "degrees"
        )
