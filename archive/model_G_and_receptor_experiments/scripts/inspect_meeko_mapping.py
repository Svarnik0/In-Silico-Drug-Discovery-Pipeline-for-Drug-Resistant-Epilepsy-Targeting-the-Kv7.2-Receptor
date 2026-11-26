
import numpy as np
from meeko import PDBQTMolecule

path = (
    "docking/results/pore_7CR2/poses/"
    "ADUWFEHREZRCTH-UHFFFAOYSA-N.pdbqt"
)

q = PDBQTMolecule.from_file(path, name="test")

print("Pose coordinates:", q._positions.shape)
print("Atom records:", len(q._atoms))

# Compare stored atom coordinates with pose 1.
stored = np.array([a["xyz"] for a in q._atoms])
pose1 = q._positions[0]

print(
    "Pose 1 max coordinate difference:",
    round(float(np.max(np.linalg.norm(stored - pose1, axis=1))), 5),
    "A"
)

# Check that each pose retains the same atom count.
print("Pose atom counts:", [len(p) for p in q._positions])
