from pathlib import Path
import sys

from rdkit import Chem
from meeko import PDBQTMolecule, RDKitMolCreate


def convert_pose(input_path, output_path):
    input_path = Path(input_path)
    output_path = Path(output_path)

    pdbqt = PDBQTMolecule.from_file(
        str(input_path),
        name=input_path.stem,
    )

    mols = RDKitMolCreate.from_pdbqt_mol(pdbqt)

    if not mols:
        raise RuntimeError(f"No RDKit molecule created from {input_path}")

    # Use the first (top-ranked) pose.
    mol = mols[0]
    mol.SetProp("_Name", input_path.stem)

    writer = Chem.SDWriter(str(output_path))
    writer.write(mol)
    writer.close()

    print(
        f"{input_path.name}: converted "
        f"({len(mols)} pose(s) read) -> {output_path}"
    )


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(
            "Usage: python scripts/convert_poses.py input.pdbqt output.sdf"
        )

    convert_pose(sys.argv[1], sys.argv[2])