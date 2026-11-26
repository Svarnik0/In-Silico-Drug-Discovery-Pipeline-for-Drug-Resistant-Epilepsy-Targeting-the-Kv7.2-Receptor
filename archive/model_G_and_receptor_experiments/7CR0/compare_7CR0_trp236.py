from Bio.PDB import MMCIFParser
from Bio.SVDSuperimposer import SVDSuperimposer
from itertools import permutations
import numpy as np

parser = MMCIFParser(QUIET=True)
s0 = parser.get_structure("7CR0", "data/raw/pdb/7CR0.cif")
s2 = parser.get_structure("7CR2", "data/raw/pdb/7CR2.cif")

m0, m2 = s0[0], s2[0]

def get_ca(chain):
    return {
        r.id: r["CA"]
        for r in chain
        if r.id[0] == " " and "CA" in r
    }

best = None

for perm in permutations(["A", "B", "C", "D"]):
    fixed, moving = [], []

    for c2, c0 in zip(["A", "B", "C", "D"], perm):
        ca2, ca0 = get_ca(m2[c2]), get_ca(m0[c0])
        for rid in sorted(set(ca2) & set(ca0)):
            fixed.append(ca2[rid].coord)
            moving.append(ca0[rid].coord)

    sup = SVDSuperimposer()
    sup.set(np.array(fixed), np.array(moving))
    sup.run()

    if best is None or sup.get_rms() < best[0]:
        best = (sup.get_rms(), perm, sup.get_rotran())

rmsd, perm, (rotation, translation) = best

r2 = m2["A"][(" ", 236, " ")]
r0 = m0["A"][(" ", 236, " ")]

print(f"Global RMSD: {rmsd:.3f} A")
print("Comparing 7CR2 A TRP236 with 7CR0", perm[0], "TRP236")

common = sorted(
    set(r2.child_dict) & set(r0.child_dict)
)

print("\nSide-chain atom displacements after global alignment:")
for name in common:
    if name in ("N", "CA", "C", "O"):
        continue

    a2 = r2[name].coord
    a0 = r0[name].coord @ rotation + translation
    d = np.linalg.norm(a2 - a0)

    print(f"{name:5s}: {d:.3f} A")

print("\nBackbone displacement:")
for name in ("N", "CA", "C", "O"):
    if name in r2 and name in r0:
        a2 = r2[name].coord
        a0 = r0[name].coord @ rotation + translation
        print(f"{name:5s}: {np.linalg.norm(a2-a0):.3f} A")