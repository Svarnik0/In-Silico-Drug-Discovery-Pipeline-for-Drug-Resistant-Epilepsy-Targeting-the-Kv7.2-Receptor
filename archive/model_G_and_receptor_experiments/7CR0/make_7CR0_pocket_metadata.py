
import json
from pathlib import Path
from Bio.PDB import PDBParser

root = Path("docking/receptors")
parser = PDBParser(QUIET=True)

site = "pore_7CR0"
box_path = root / f"{site}_box.json"

box = json.loads(box_path.read_text(encoding="utf-8"))

contacts = [
    "A:TRP236",
    "A:PHE240",
    "A:LEU243",
    "A:PHE305",
    "A:PRO308",
    "A:LEU312",
    "B:LEU299",
    "B:ILE300",
    "B:SER303",
    "B:PHE304",
    "D:PHE104",
]

# Verify residue names and numbering in the actual receptor.
structure = parser.get_structure(
    "7CR0",
    str(root / f"{site}_receptor.pdb")
)

available = set()

for chain in structure[0]:
    for residue in chain:
        if residue.id[0] == " ":
            available.add(
                f"{chain.id}:{residue.resname}{residue.id[1]}"
            )

missing = sorted(set(contacts) - available)

if missing:
    raise SystemExit(f"Missing pocket residues: {missing}")

box["ligand"] = "FBX"
box["n_contact_residues"] = len(contacts)

metadata = [{
    "ligand": "FBX",
    "chain": "A",
    "resnum": 801,
    "n_heavy_atoms": 22,
    "centroid_xyz": box["center"],
    "extent_A": box["ligand_extent_A"],
    "contact_cutoff_A": 4.5,
    "contact_residues": contacts,
}]

(root / "pockets_7CR0.json").write_text(
    json.dumps(metadata, indent=2) + "\n",
    encoding="utf-8"
)

box_path.write_text(
    json.dumps(box, indent=2) + "\n",
    encoding="utf-8"
)

print("7CR0 pocket metadata created.")
print("Verified contact residues:", len(contacts))
for item in contacts:
    print(" ", item)

