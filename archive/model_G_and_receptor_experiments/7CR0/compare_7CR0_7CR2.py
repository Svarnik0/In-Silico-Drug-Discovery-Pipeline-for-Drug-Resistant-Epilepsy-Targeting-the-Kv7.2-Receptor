
from Bio.PDB import MMCIFParser
from Bio.SVDSuperimposer import SVDSuperimposer
from Bio.PDB.Polypeptide import protein_letters_3to1_extended
import numpy as np

parser = MMCIFParser(QUIET=True)

s0 = parser.get_structure("7CR0", "data/raw/pdb/7CR0.cif")
s2 = parser.get_structure("7CR2", "data/raw/pdb/7CR2.cif")

chains0 = s0[0]
chains2 = s2[0]

def get_sequence(chain):
    return "".join(
        protein_letters_3to1_extended.get(r.resname, "X")
        for r in chain
        if r.id[0] == " "
    )

def get_ca_atoms(chain):
    return {
        r.id: r["CA"]
        for r in chain
        if r.id[0] == " " and "CA" in r
    }

print("\n7CR0 versus 7CR2 chain comparison")
print("=" * 75)

results = []

for id0 in ["A", "B", "C", "D"]:
    for id2 in ["A", "B", "D"]:

        c0 = chains0[id0]
        c2 = chains2[id2]

        seq0 = get_sequence(c0)
        seq2 = get_sequence(c2)

        n = min(len(seq0), len(seq2))
        identity = sum(
            a == b for a, b in zip(seq0[:n], seq2[:n])
        ) / n * 100

        ca0 = get_ca_atoms(c0)
        ca2 = get_ca_atoms(c2)

        common = sorted(set(ca0) & set(ca2))

        if len(common) < 100:
            print(
                f"7CR0 {id0} vs 7CR2 {id2}: "
                f"only {len(common)} common residue IDs"
            )
            continue

        fixed = np.array([
            ca2[r].coord for r in common
        ])

        moving = np.array([
            ca0[r].coord for r in common
        ])

        sup = SVDSuperimposer()
        sup.set(fixed, moving)
        sup.run()

        rmsd = sup.get_rms()

        results.append((identity, rmsd, id0, id2, len(common)))

        print(
            f"7CR0 {id0} vs 7CR2 {id2}: "
            f"identity={identity:.2f}% "
            f"C-alpha RMSD={rmsd:.3f} A "
            f"common residues={len(common)}"
        )

print("\nBest sequence-matched comparisons:")
for row in sorted(results, key=lambda x: (-x[0], x[1]))[:6]:
    identity, rmsd, id0, id2, count = row
    print(
        f"7CR0 {id0} -> 7CR2 {id2}: "
        f"{identity:.2f}% identity, "
        f"{rmsd:.3f} A RMSD, "
        f"{count} residues"
    )
