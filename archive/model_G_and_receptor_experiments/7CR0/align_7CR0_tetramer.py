from Bio.PDB import MMCIFParser
from Bio.SVDSuperimposer import SVDSuperimposer
from scipy.spatial.distance import cdist
import numpy as np

parser = MMCIFParser(QUIET=True)

s0 = parser.get_structure("7CR0", "data/raw/pdb/7CR0.cif")
s2 = parser.get_structure("7CR2", "data/raw/pdb/7CR2.cif")

m0 = s0[0]
m2 = s2[0]

def get_ca(chain):
    return {
        r.id: r["CA"]
        for r in chain
        if r.id[0] == " " and "CA" in r
    }

# First test all possible chain mappings.
# Select the mapping with the lowest whole-tetramer RMSD.
from itertools import permutations

best = None

for perm in permutations(["A", "B", "C", "D"]):
    fixed = []
    moving = []

    for chain2, chain0 in zip(["A", "B", "C", "D"], perm):
        ca2 = get_ca(m2[chain2])
        ca0 = get_ca(m0[chain0])

        common = sorted(set(ca2) & set(ca0))

        for residue in common:
            fixed.append(ca2[residue].coord)
            moving.append(ca0[residue].coord)

    fixed = np.asarray(fixed)
    moving = np.asarray(moving)

    sup = SVDSuperimposer()
    sup.set(fixed, moving)
    sup.run()

    rmsd = sup.get_rms()

    if best is None or rmsd < best[0]:
        best = (rmsd, perm, sup.get_rotran())

rmsd, perm, (rotation, translation) = best

print("Best tetramer mapping")
print("---------------------")
print("7CR2 chains A,B,C,D -> 7CR0 chains:", perm)
print(f"Whole-tetramer C-alpha RMSD: {rmsd:.3f} A")

# Transform all 7CR0 coordinates into the 7CR2 reference frame.
# Then compare the pocket-facing chains.
print("\nPocket chain mapping:")
for chain2 in ["A", "B", "C", "D"]:
    index = ["A", "B", "C", "D"].index(chain2)
    print(f"7CR2 {chain2} -> 7CR0 {perm[index]}")

# Calculate chain-wise RMSD using the global tetramer transformation.
print("\nPer-chain RMSD after global tetramer alignment:")
for chain2, chain0 in zip(["A", "B", "C", "D"], perm):
    ca2 = get_ca(m2[chain2])
    ca0 = get_ca(m0[chain0])
    common = sorted(set(ca2) & set(ca0))

    fixed = np.asarray([ca2[r].coord for r in common])
    moving = np.asarray([ca0[r].coord for r in common])

    moved = moving @ rotation + translation
    chain_rmsd = np.sqrt(np.mean(np.sum((fixed - moved) ** 2, axis=1)))

    print(
        f"7CR2 {chain2} vs 7CR0 {chain0}: "
        f"{chain_rmsd:.3f} A ({len(common)} residues)"
    )