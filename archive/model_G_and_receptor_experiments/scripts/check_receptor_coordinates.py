
from pathlib import Path
from Bio.PDB import PDBParser, MMCIFParser

ROOT = Path(__file__).resolve().parent

files = {
    "Experimental CIF": ROOT / "data" / "raw" / "pdb" / "7CR2.cif",
    "Receptor PDB": ROOT / "docking" / "receptors" / "pore_7CR2_receptor.pdb",
    "Receptor H PDB": ROOT / "docking" / "receptors" / "pore_7CR2_receptor_H.pdb",
    "Meeko receptor PDB": ROOT / "docking" / "receptors" / "pore_7CR2_receptor_meeko.pdb",
    "Receptor PDBQT": ROOT / "docking" / "receptors" / "pore_7CR2_receptor.pdbqt",
}

targets = [
    (236, "TRP", "NE1"),
    (236, "TRP", "HE1"),
    (303, "SER", "OG"),
    (299, "LEU", "O"),
    (305, "PHE", "O"),
]

for label, path in files.items():
    print("\n" + "=" * 65)
    print(label)
    print(path)
    print("=" * 65)

    if not path.exists():
        print("FILE NOT FOUND")
        continue

    if path.suffix == ".cif":
        structure = MMCIFParser(QUIET=True).get_structure(label, str(path))
        for chain in structure[0]:
            for residue in chain:
                for resnum, resname, atomname in targets:
                    if residue.id[1] == resnum and residue.resname == resname:
                        if atomname in residue:
                            xyz = residue[atomname].coord
                            print(
                                f"Chain {chain.id} {resname}{resnum} "
                                f"{atomname}: "
                                f"{xyz[0]:.3f}, {xyz[1]:.3f}, {xyz[2]:.3f}"
                            )

    elif path.suffix == ".pdbqt":
        with open(path) as f:
            for line in f:
                if line.startswith(("ATOM", "HETATM")):
                    atomname = line[12:16].strip()
                    resname = line[17:20].strip()
                    chain = line[21].strip()
                    try:
                        resnum = int(line[22:26])
                    except ValueError:
                        continue

                    if (resnum, resname, atomname) in targets:
                        xyz = [
                            float(line[30:38]),
                            float(line[38:46]),
                            float(line[46:54])
                        ]
                        print(
                            f"Chain {chain} {resname}{resnum} {atomname}: "
                            f"{xyz[0]:.3f}, {xyz[1]:.3f}, {xyz[2]:.3f}"
                        )

    else:
        structure = PDBParser(QUIET=True).get_structure(label, str(path))
        for chain in structure[0]:
            for residue in chain:
                for resnum, resname, atomname in targets:
                    if residue.id[1] == resnum and residue.resname == resname:
                        if atomname in residue:
                            xyz = residue[atomname].coord
                            print(
                                f"Chain {chain.id} {resname}{resnum} "
                                f"{atomname}: "
                                f"{xyz[0]:.3f}, {xyz[1]:.3f}, {xyz[2]:.3f}"
                            )
