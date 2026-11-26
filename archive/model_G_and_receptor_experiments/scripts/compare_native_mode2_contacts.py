from Bio.PDB import MMCIFParser, PDBParser
from Bio.PDB.Polypeptide import is_aa
import numpy as np

CIF_FILE = "../data/raw/pdb/7CR2.cif"
NATIVE_FILE = "../docking/results/FBX_native_pose.pdb"
MODE2_FILE = "../docking/results/FBX_mode2_pose.pdb"
CUTOFF = 5.0


def heavy_atoms(entity):
    return [
        atom for atom in entity.get_atoms()
        if (atom.element or "").strip().upper() not in ("H", "D")
    ]


def residue_key(chain, residue):
    number = residue.id[1]
    insertion = residue.id[2].strip()
    return f"{chain.id}:{residue.resname}{number}{insertion}"


def get_contacts(receptor, ligand):
    ligand_atoms = heavy_atoms(ligand)
    ligand_coords = np.array([a.coord for a in ligand_atoms])

    contacts = {}

    for chain in receptor:
        for residue in chain:
            if not is_aa(residue, standard=True):
                continue

            receptor_atoms = heavy_atoms(residue)
            if not receptor_atoms:
                continue

            receptor_coords = np.array([a.coord for a in receptor_atoms])

            distances = np.linalg.norm(
                receptor_coords[:, None, :] -
                ligand_coords[None, :, :],
                axis=2
            )

            minimum = float(distances.min())
            pair_count = int(np.sum(distances <= CUTOFF))

            if minimum <= CUTOFF:
                key = residue_key(chain, residue)
                contacts[key] = {
                    "minimum": minimum,
                    "pairs": pair_count,
                }

    return contacts


def print_group(title, keys, native, mode2):
    print(f"\n{title} ({len(keys)} residues)")
    print("-" * 75)

    for key in sorted(keys):
        n = native.get(key)
        m = mode2.get(key)

        n_text = (
            f"{n['minimum']:.2f} A ({n['pairs']} pairs)"
            if n else "-"
        )
        m_text = (
            f"{m['minimum']:.2f} A ({m['pairs']} pairs)"
            if m else "-"
        )

        print(f"{key:15s} Native: {n_text:22s} Mode 2: {m_text}")


def main():
    cif_parser = MMCIFParser(QUIET=True)
    pdb_parser = PDBParser(QUIET=True)

    receptor_structure = cif_parser.get_structure("receptor", CIF_FILE)
    native_structure = pdb_parser.get_structure("native", NATIVE_FILE)
    mode2_structure = pdb_parser.get_structure("mode2", MODE2_FILE)

    receptor = receptor_structure[0]
    native_ligand = native_structure[0]
    mode2_ligand = mode2_structure[0]

    print("Receptor: experimental 7CR2, all protein chains")
    print(f"Contact cutoff: {CUTOFF:.1f} A")
    print("Ligand atoms: heavy atoms only")

    native = get_contacts(receptor, native_ligand)
    mode2 = get_contacts(receptor, mode2_ligand)

    native_keys = set(native)
    mode2_keys = set(mode2)

    shared = native_keys & mode2_keys
    lost = native_keys - mode2_keys
    gained = mode2_keys - native_keys

    print("\nCONTACT SUMMARY")
    print("=" * 75)
    print(f"Native contact residues: {len(native_keys)}")
    print(f"Mode 2 contact residues: {len(mode2_keys)}")
    print(f"Conserved residues:      {len(shared)}")
    print(f"Lost in Mode 2:           {len(lost)}")
    print(f"Gained in Mode 2:         {len(gained)}")
    print(
        f"Native contact retention: "
        f"{100 * len(shared) / len(native_keys):.1f}%"
        if native_keys else "Native contact retention: N/A"
    )

    print_group("CONSERVED CONTACTS", shared, native, mode2)
    print_group("LOST CONTACTS", lost, native, mode2)
    print_group("GAINED CONTACTS", gained, native, mode2)


if __name__ == "__main__":
    main()