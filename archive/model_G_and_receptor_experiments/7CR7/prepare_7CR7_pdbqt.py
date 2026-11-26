from prepare_receptors_pdbqt import process

success = process("pore_7CR7")

if not success:
    raise SystemExit("7CR7 PDBQT preparation failed validation")

print("\n7CR7 PDBQT preparation and validation passed.")