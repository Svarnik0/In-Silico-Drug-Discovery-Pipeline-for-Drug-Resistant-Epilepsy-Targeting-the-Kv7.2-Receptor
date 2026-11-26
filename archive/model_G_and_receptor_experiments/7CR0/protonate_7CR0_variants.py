
from pathlib import Path

from openmm.app import PDBFile
from pdbfixer import PDBFixer

RECEPTOR_DIR = Path("docking/receptors")

SITES = [
    "pore_7CR0",
    "pore_7CR0_rotamer",
]

PH = 7.0

for site in SITES:
    source = RECEPTOR_DIR / f"{site}_receptor.pdb"
    output = RECEPTOR_DIR / f"{site}_receptor_H.pdb"

    if not source.exists():
        raise FileNotFoundError(source)

    if output.exists():
        raise FileExistsError(
            f"{output} already exists. Inspect it before overwriting."
        )

    fixer = PDBFixer(filename=str(source))

    fixer.findMissingResidues()
    gaps = len(fixer.missingResidues)
    fixer.missingResidues = {}

    fixer.findNonstandardResidues()
    fixer.replaceNonstandardResidues()

    fixer.removeHeterogens(keepWater=False)

    fixer.findMissingAtoms()
    missing_atoms = sum(len(v) for v in fixer.missingAtoms.values())

    fixer.addMissingAtoms()
    fixer.addMissingHydrogens(PH)

    with output.open("w") as handle:
        PDBFile.writeFile(
            fixer.topology,
            fixer.positions,
            handle,
            keepIds=True,
        )

    print(f"\n{site}")
    print(f"  Unmodelled chain gaps: {gaps}")
    print(f"  Missing heavy atoms added: {missing_atoms}")
    print(f"  Output: {output}")
