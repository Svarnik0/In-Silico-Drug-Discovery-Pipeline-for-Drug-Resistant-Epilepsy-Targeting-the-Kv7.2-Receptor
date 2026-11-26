import json
import gemmi
from pathlib import Path

CIF = Path("data/raw/pdb/7CR7.cif")
POCKETS = Path("docking/receptors/pockets_7CR7.json")
OUT = Path("docking/receptors")

if not CIF.exists() or not POCKETS.exists():
    raise FileNotFoundError("7CR7 CIF or pocket JSON is missing")

# Select the specific chain-B FBX copy.
pockets = json.loads(POCKETS.read_text(encoding="utf-8"))
matches = [
    p for p in pockets
    if p["ligand"] == "FBX" and p["chain"] == "B"
]

if len(matches) != 1:
    raise RuntimeError(
        f"Expected exactly one chain-B FBX pocket, found {len(matches)}"
    )

pocket = matches[0]

# Keep the same local channel subunits as the matched comparison.
keep = {"A", "B", "D"}

structure = gemmi.read_structure(str(CIF))
structure.setup_entities()

model = structure[0]
if not all(chain in [c.name for c in model] for chain in keep):
    raise RuntimeError("One or more required chains A/B/D are missing")

# Save the native chain-B ligand reference.
ligand_structure = structure.clone()
ligand_model = ligand_structure[0]

for chain_id in [c.name for c in ligand_model]:
    if chain_id != "B":
        ligand_model.remove_chain(chain_id)

chain = ligand_model["B"]
for i in reversed(range(len(chain))):
    residue = chain[i]
    if not (
        residue.name.strip() == "FBX"
        and residue.seqid.num == pocket["resnum"]
    ):
        del chain[i]

ligand_path = OUT / "pore_7CR7_ligand_ref.pdb"
ligand_structure.write_pdb(str(ligand_path))

# Prepare the protein receptor: remove ligands, waters and hydrogens.
structure.remove_ligands_and_waters()
structure.remove_hydrogens()
structure.remove_alternative_conformations()

model = structure[0]
for chain_id in [c.name for c in model]:
    if chain_id not in keep:
        model.remove_chain(chain_id)

receptor_path = OUT / "pore_7CR7_receptor.pdb"
structure.write_pdb(str(receptor_path))

# Use the actual chain-B ligand centroid and a 22 A cubic box.
center = pocket["centroid_xyz"]
box_size = 22.0

box = {
    "site": "pore_7CR7",
    "pdb_id": "7CR7",
    "ligand": "FBX",
    "ligand_chain": "B",
    "chains_kept": sorted(keep),
    "center": center,
    "size": [box_size] * 3,
    "ligand_extent_A": pocket["extent_A"],
    "n_contact_residues": len(pocket["contact_residues"]),
    "note": "Original cryo-EM coordinates; do not re-center the receptor"
}

box_path = OUT / "pore_7CR7_box.json"
box_path.write_text(json.dumps(box, indent=2), encoding="utf-8")

vina_path = OUT / "pore_7CR7_vina_box.txt"
vina_path.write_text(
    f"center_x = {center[0]}\n"
    f"center_y = {center[1]}\n"
    f"center_z = {center[2]}\n"
    f"size_x = {box_size}\n"
    f"size_y = {box_size}\n"
    f"size_z = {box_size}\n",
    encoding="utf-8"
)

print("7CR7 TRIMMING COMPLETE")
print("Selected ligand chain:", pocket["chain"])
print("Ligand residue:", pocket["resnum"])
print("Chains retained:", sorted(keep))
print("Center:", center)
print("Box dimensions:", [box_size] * 3)
print("Contact residues:", len(pocket["contact_residues"]))
print("Receptor:", receptor_path)
print("Ligand reference:", ligand_path)
print("Box:", box_path)