
from Bio.PDB import MMCIFParser, PDBIO, Select, PDBParser
from Bio.SVDSuperimposer import SVDSuperimposer
from itertools import permutations
from copy import deepcopy
from pathlib import Path
import numpy as np

ROOT = Path("../Validation Scripts/scripts")
OUT = ROOT / "docking" / "receptors"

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

# Recalculate the global tetramer alignment.
best = None

for perm in permutations(["A", "B", "C", "D"]):
    fixed, moving = [], []

    for c2, c0 in zip(["A", "B", "C", "D"], perm):
        ca2, ca0 = get_ca(m2[c2]), get_ca(m0[c0])

        for rid in sorted(set(ca2) & set(ca0)):
            fixed.append(ca2[rid].coord)
            moving.append(ca0[rid].coord)

    sup = SVDSuperimposer()
    sup.set(np.asarray(fixed), np.asarray(moving))
    sup.run()

    if best is None or sup.get_rms() < best[0]:
        best = (sup.get_rms(), perm, sup.get_rotran())

rmsd, perm, (rotation, translation) = best

print(f"Global tetramer RMSD: {rmsd:.3f} A")
print("Chain mapping:", perm)

if perm != ("A", "B", "C", "D"):
    raise RuntimeError("Unexpected chain mapping; stopping.")

if rmsd > 2.0:
    raise RuntimeError("Global alignment RMSD too high.")

# Deep copy the apo structure so the original remains untouched.
control = deepcopy(s0)

res0 = control[0]["A"][(" ", 236, " ")]
res2 = m2["A"][(" ", 236, " ")]

backbone = {"N", "CA", "C", "O"}
sidechain_names = set(res0.child_dict) - backbone

if set(res0.child_dict) != set(res2.child_dict):
    raise RuntimeError("TRP236 atom sets do not match.")

# Transform bound-state side-chain coordinates into apo frame.
# Alignment was: apo @ rotation + translation = bound.
# Therefore: bound -> apo is (bound - translation) @ rotation.T.
for name in sidechain_names:
    source_atom = res2[name]
    target_atom = res0[name]

    if source_atom.element != target_atom.element:
        raise RuntimeError(f"Element mismatch for {name}")

    target_atom.coord = (
        source_atom.coord - translation
    ) @ rotation.T

# Save control receptor with A/B/D protein chains, matching original setup.
class PocketChains(Select):
    def accept_chain(self, chain):
        return chain.id in ("A", "B", "D")

    def accept_residue(self, residue):
        return residue.id[0] == " "

    def accept_atom(self, atom):
        return atom.element not in ("H", "D")

io = PDBIO()
io.set_structure(control)
output = OUT / "pore_7CR0_rotamer_receptor.pdb"
io.save(str(output), PocketChains())

# Verify the swapped side chain against transformed 7CR2 coordinates.
print("\nTRP236 side-chain verification:")
for name in sorted(sidechain_names):
    expected = (res2[name].coord - translation) @ rotation.T
    actual = res0[name].coord
    displacement = np.linalg.norm(expected - actual)
    print(f"{name:5s}: {displacement:.4f} A")

# Verify backbone was not changed relative to original apo structure.
original = m0["A"][(" ", 236, " ")]
print("\nBackbone preservation:")
for name in ("N", "CA", "C", "O"):
    d = np.linalg.norm(
        control[0]["A"][(" ", 236, " ")][name].coord
        - original[name].coord
    )
    print(f"{name:5s}: {d:.4f} A")

print("\nCreated:", output)
print("Original apo receptor was not modified.")
