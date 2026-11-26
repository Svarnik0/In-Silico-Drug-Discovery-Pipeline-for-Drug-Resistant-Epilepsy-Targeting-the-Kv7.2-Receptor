import json
from pathlib import Path
from prepare_receptors_pdbqt import process

root = Path("docking/receptors")

# The rotamer-control receptor uses the same transferred ligand and box.
apo_box_path = root / "pore_7CR0_box.json"
rotamer_box_path = root / "pore_7CR0_rotamer_box.json"

apo_box = json.loads(apo_box_path.read_text(encoding="utf-8"))
rotamer_box = dict(apo_box)
rotamer_box["site"] = "pore_7CR0_rotamer"

rotamer_box_path.write_text(
    json.dumps(rotamer_box, indent=2) + "\n",
    encoding="utf-8"
)

print("Created:", rotamer_box_path)
print("PDB ID:", rotamer_box["pdb_id"])
print("Ligand:", rotamer_box["ligand"])
print("Ligand chain:", rotamer_box["ligand_chain"])

# Prepare both receptors independently.
for site in ("pore_7CR0", "pore_7CR0_rotamer"):
    print(f"\nPreparing {site}...")
    success = process(site)
    if not success:
        raise SystemExit(f"Meeko preparation failed for {site}")

print("\nBoth 7CR0 receptor preparations completed.")