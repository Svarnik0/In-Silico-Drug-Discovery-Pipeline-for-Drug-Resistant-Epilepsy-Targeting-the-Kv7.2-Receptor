import gemmi
import numpy as np

structure = gemmi.read_structure("../data/raw/pdb/7CR7.cif")
model = structure[0]

# Chain-B FBX ligand coordinates
ligand = None

for chain in model:
    if chain.name != "B":
        continue
    for residue in chain:
        if residue.name.strip().upper() == "FBX":
            ligand = np.array([
                [a.pos.x, a.pos.y, a.pos.z]
                for a in residue
                if a.element.name.upper() not in ("H", "D")
            ])

if ligand is None:
    raise RuntimeError("Chain-B FBX ligand not found")

print("Distances to chain-B FBX ligand")
print("=" * 65)

for chain in model:
    if chain.name not in ("A", "B", "D", "G", "C", "E", "F", "H"):
        continue

    atoms = []
    for residue in chain:
        if residue.name.strip().upper() in ("FBX", "HOH", "WAT", "DOD"):
            continue
        for atom in residue:
            if atom.element.name.upper() not in ("H", "D"):
                atoms.append((residue, atom))

    if not atoms:
        continue

    coords = np.array([
        [atom.pos.x, atom.pos.y, atom.pos.z]
        for residue, atom in atoms
    ])

    distances = np.linalg.norm(
        coords[:, None, :] - ligand[None, :, :],
        axis=2
    ).min(axis=1)

    close_residues = sorted({
        f"{residue.name}{residue.seqid.num}"
        for (residue, atom), distance in zip(atoms, distances)
        if distance < 5.0
    })

    print(f"\nChain {chain.name}")
    print(f"Minimum distance: {distances.min():.2f} A")
    print(f"Atoms within 5 A: {(distances < 5.0).sum()}")
    print(f"Residues within 5 A: {close_residues}")