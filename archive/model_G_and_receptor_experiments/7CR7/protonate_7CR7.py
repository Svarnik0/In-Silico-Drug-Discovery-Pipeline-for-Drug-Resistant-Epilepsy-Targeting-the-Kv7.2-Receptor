from pathlib import Path
from openmm.app import PDBFile
from pdbfixer import PDBFixer

source = Path("docking/receptors/pore_7CR7_receptor.pdb")
output = Path("docking/receptors/pore_7CR7_receptor_H.pdb")

if not source.exists():
    raise FileNotFoundError(source)

fixer = PDBFixer(filename=str(source))

fixer.findMissingResidues()
n_gaps = len(fixer.missingResidues)
fixer.missingResidues = {}

fixer.findNonstandardResidues()
fixer.replaceNonstandardResidues()

fixer.removeHeterogens(keepWater=False)

fixer.findMissingAtoms()
added = sum(len(v) for v in fixer.missingAtoms.values())

fixer.addMissingAtoms()
fixer.addMissingHydrogens(7.0)

with output.open("w") as handle:
    PDBFile.writeFile(
        fixer.topology,
        fixer.positions,
        handle,
        keepIds=True
    )

chains = [chain.id for chain in fixer.topology.chains()]

print("7CR7 PROTONATION COMPLETE")
print("Unmodelled chain gaps:", n_gaps)
print("Missing heavy atoms added:", added)
print("Chains:", chains)
print("Output:", output)