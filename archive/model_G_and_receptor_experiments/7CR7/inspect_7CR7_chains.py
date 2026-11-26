import gemmi
from collections import Counter

structure = gemmi.read_structure("../data/raw/pdb/7CR7.cif")
model = structure[0]

print("=" * 65)
print("7CR7 CHAIN COMPOSITION")
print("=" * 65)

for chain in model:
    residues = [
        r for r in chain
        if r.name.strip().upper() not in ("FBX", "HOH", "WAT", "DOD")
    ]

    names = Counter(r.name.strip() for r in residues)

    print(f"\nChain: {chain.name}")
    print("Residues excluding ligand/water:", len(residues))
    print("First residues:",
          [(r.name, r.seqid.num) for r in residues[:8]])
    print("Last residues:",
          [(r.name, r.seqid.num) for r in residues[-5:]])
    print("Most common residue names:", names.most_common(5))