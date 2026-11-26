
from pathlib import Path
import json

import numpy as np
import pandas as pd
from Bio.PDB import MMCIFParser


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

RECEPTOR = (
    ROOT / "docking" / "receptors" / "pore_7CR2_receptor.pdbqt"
)

# Native retigabine from the experimental 7CR2 mmCIF structure
NATIVE_LIGAND = ROOT / "data" / "raw" / "pdb" / "7CR2.cif"
NATIVE_LIGAND_CHAIN = "A"
NATIVE_LIGAND_RESNAME = "FBX"
NATIVE_LIGAND_RESID = 801

OUT_DIR = ROOT / "reports" / "stage_A_native_validation"
OUT_DETAILS = OUT_DIR / "native_retigabine_interactions.csv"
OUT_FEATURES = OUT_DIR / "native_retigabine_features.csv"
OUT_SUMMARY = OUT_DIR / "native_retigabine_summary.json"

# Predeclared geometric criteria
MAX_DA = 3.5
MAX_HA = 2.6
MIN_DHA = 120.0

# Ligand donor-heavy-atom : attached hydrogen
LIGAND_DONOR_PAIRS = [
    ("N4", "H15"),
    ("N5", "H16"),
    ("N6", "H17"),
    ("N6", "H18"),
]

# Ligand hydrogen-bond acceptors
LIGAND_ACCEPTOR_NAMES = {"O2", "O3"}

# Receptor target assignments
TARGETS = {
    "W236": {
        "chain": "A",
        "resnum": 236,
        "resname": "TRP",
        "donor": "NE1",
        "hydrogen": "HE1",
    },
    "S303": {
        "chain": "B",
        "resnum": 303,
        "resname": "SER",
        "donor": "OG",
        "hydrogen": "HG",
    },
    "L299": {
        "chain": "B",
        "resnum": 299,
        "resname": "LEU",
        "acceptor": "O",
    },
    "F305": {
        "chain": "A",
        "resnum": 305,
        "resname": "PHE",
        "acceptor": "O",
    },
}


# ============================================================
# RECEPTOR PARSING
# ============================================================

def parse_pdbqt_atom(line):
    """Parse one receptor PDBQT ATOM/HETATM record."""
    return {
        "name": line[12:16].strip(),
        "resname": line[17:20].strip(),
        "chain": line[21:22].strip(),
        "resnum": int(line[22:26]),
        "xyz": np.array([
            float(line[30:38]),
            float(line[38:46]),
            float(line[46:54]),
        ], dtype=float),
        "type": line[77:79].strip(),
    }


def parse_receptor(path):
    atoms = []

    for line in path.read_text(errors="replace").splitlines():
        if line.startswith(("ATOM  ", "HETATM")):
            atoms.append(parse_pdbqt_atom(line))

    if not atoms:
        raise RuntimeError(
            f"No ATOM/HETATM records found in receptor: {path}"
        )

    return atoms


# ============================================================
# NATIVE LIGAND mmCIF PARSING
# ============================================================

def parse_native_ligand(path):
    """
    Read the native retigabine residue from the 7CR2 mmCIF file.

    Selects only the explicitly configured chain, residue name,
    and residue number. Coordinates are taken directly from
    the experimental structure.
    """
    if not path.exists():
        raise FileNotFoundError(
            f"Native mmCIF file not found: {path}"
        )

    parser = MMCIFParser(QUIET=True)
    structure = parser.get_structure("7CR2", str(path))

    model = structure[0]

    if NATIVE_LIGAND_CHAIN not in model:
        raise RuntimeError(
            f"Chain {NATIVE_LIGAND_CHAIN} not found in mmCIF. "
            f"Available chains: {[c.id for c in model]}"
        )

    chain = model[NATIVE_LIGAND_CHAIN]

    matching_residues = [
        residue
        for residue in chain
        if residue.resname == NATIVE_LIGAND_RESNAME
        and residue.id[1] == NATIVE_LIGAND_RESID
    ]

    if len(matching_residues) != 1:
        raise RuntimeError(
            "Could not identify exactly one native ligand residue.\n"
            f"Requested: chain={NATIVE_LIGAND_CHAIN}, "
            f"resname={NATIVE_LIGAND_RESNAME}, "
            f"resid={NATIVE_LIGAND_RESID}\n"
            f"Matching residues: {len(matching_residues)}"
        )

    residue = matching_residues[0]

    atoms = []

    for atom in residue.get_atoms():
        # Ignore alternate conformations other than blank or A.
        altloc = atom.get_altloc()
        if altloc not in (" ", "A", ""):
            continue

        atoms.append({
            "name": atom.get_name().strip(),
            "resname": residue.resname,
            "chain": chain.id,
            "resnum": residue.id[1],
            "xyz": np.asarray(atom.get_coord(), dtype=float),
            "element": atom.element.strip().upper(),
            "type": atom.element.strip().upper(),
        })

    if not atoms:
        raise RuntimeError("No atoms extracted from native ligand.")

    # Check atom names required by the pharmacophore assignments.
    required_names = (
        LIGAND_ACCEPTOR_NAMES
        | {name for pair in LIGAND_DONOR_PAIRS for name in pair}
    )

    atom_names = [atom["name"] for atom in atoms]
    duplicate_names = sorted({
        name for name in atom_names if atom_names.count(name) > 1
    })

    if duplicate_names:
        raise RuntimeError(
            f"Duplicate atom names in native ligand: {duplicate_names}"
        )

    missing_names = sorted(required_names - set(atom_names))

    if missing_names:
        raise RuntimeError(
            "Native ligand is missing required pharmacophore atoms: "
            f"{missing_names}\n"
            f"Atom names found: {sorted(atom_names)}"
        )

    print(
        "Native ligand selected: "
        f"chain {chain.id}, {residue.resname} {residue.id[1]}"
    )
    print(f"Native ligand atoms extracted: {len(atoms)}")
    print(f"Required pharmacophore atoms found: {sorted(required_names)}")

    return atoms


# ============================================================
# RECEPTOR VALIDATION
# ============================================================

def find_receptor_atom(atoms, target, atom_name):
    config = TARGETS[target]

    matches = [
        atom for atom in atoms
        if atom["chain"] == config["chain"]
        and atom["resnum"] == config["resnum"]
        and atom["resname"] == config["resname"]
        and atom["name"] == atom_name
    ]

    if len(matches) != 1:
        raise RuntimeError(
            f"{target}: expected exactly one {atom_name}; "
            f"found {len(matches)}"
        )

    return matches[0]


def validate_receptor(atoms):
    required = {
        "W236": ("NE1", "HE1"),
        "S303": ("OG", "HG"),
        "L299": ("O",),
        "F305": ("O",),
    }

    print("\nRECEPTOR VALIDATION")

    for target, atom_names in required.items():
        for atom_name in atom_names:
            atom = find_receptor_atom(atoms, target, atom_name)

            print(
                f"PASS  {target} {atom_name:4s} "
                f"chain={atom['chain']} "
                f"type={atom['type']}"
            )

    # Confirm explicit donor hydrogens are typed as HD.
    for target, hydrogen_name in [
        ("W236", "HE1"),
        ("S303", "HG"),
    ]:
        hydrogen = find_receptor_atom(
            atoms, target, hydrogen_name
        )

        if hydrogen["type"] != "HD":
            raise RuntimeError(
                f"{target} {hydrogen_name} is not typed HD: "
                f"{hydrogen['type']}"
            )

    print("Receptor validation: PASS")


# ============================================================
# GEOMETRY
# ============================================================

def distance(atom_a, atom_b):
    return float(
        np.linalg.norm(atom_a["xyz"] - atom_b["xyz"])
    )


def angle_dha(donor, hydrogen, acceptor):
    """Calculate donor-hydrogen-acceptor angle in degrees."""
    v1 = donor["xyz"] - hydrogen["xyz"]
    v2 = acceptor["xyz"] - hydrogen["xyz"]

    n1 = np.linalg.norm(v1)
    n2 = np.linalg.norm(v2)

    if n1 == 0 or n2 == 0:
        return 0.0

    cosine = np.dot(v1, v2) / (n1 * n2)
    cosine = np.clip(cosine, -1.0, 1.0)

    return float(np.degrees(np.arccos(cosine)))


def evaluate_pair(feature, direction, donor, hydrogen, acceptor):
    da = distance(donor, acceptor)
    ha = distance(hydrogen, acceptor)
    dha = angle_dha(donor, hydrogen, acceptor)

    passed = (
        da <= MAX_DA
        and ha <= MAX_HA
        and dha >= MIN_DHA
    )

    return {
        "feature": feature,
        "direction": direction,
        "donor_residue": donor["resname"],
        "donor_chain": donor["chain"],
        "donor_resnum": donor["resnum"],
        "donor_atom": donor["name"],
        "hydrogen_atom": hydrogen["name"],
        "acceptor_residue": acceptor["resname"],
        "acceptor_chain": acceptor["chain"],
        "acceptor_resnum": acceptor["resnum"],
        "acceptor_atom": acceptor["name"],
        "da_distance_A": da,
        "ha_distance_A": ha,
        "dha_angle_deg": dha,
        "passed": int(passed),
    }


# ============================================================
# LIGAND DONOR / ACCEPTOR ASSIGNMENTS
# ============================================================

def ligand_atom_map(atoms):
    result = {}

    for atom in atoms:
        name = atom["name"]

        if name in result:
            raise RuntimeError(
                f"Duplicate ligand atom name: {name}"
            )

        result[name] = atom

    return result


def get_ligand_donor_pairs(atom_map):
    pairs = []

    for donor_name, hydrogen_name in LIGAND_DONOR_PAIRS:
        if donor_name not in atom_map:
            raise RuntimeError(
                f"Missing ligand donor atom {donor_name}"
            )

        if hydrogen_name not in atom_map:
            raise RuntimeError(
                f"Missing ligand hydrogen {hydrogen_name}"
            )

        donor = atom_map[donor_name]
        hydrogen = atom_map[hydrogen_name]
        donor_h_distance = distance(donor, hydrogen)

        if donor_h_distance > 1.25:
            raise RuntimeError(
                f"Unexpected donor-H distance for "
                f"{donor_name}-{hydrogen_name}: "
                f"{donor_h_distance:.3f} A"
            )

        pairs.append((donor, hydrogen))

    return pairs


# ============================================================
# STAGE A: NATIVE CRYSTAL-POSE INTERACTIONS
# ============================================================

def evaluate_native_pose(ligand_atoms, receptor_atoms):
    ligand_map = ligand_atom_map(ligand_atoms)
    ligand_donors = get_ligand_donor_pairs(ligand_map)

    ligand_acceptors = [
        ligand_map[name]
        for name in sorted(LIGAND_ACCEPTOR_NAMES)
    ]

    records = []

    # --------------------------------------------------------
    # W236: receptor indole NH -> ligand oxygen acceptor
    # --------------------------------------------------------

    w_donor = find_receptor_atom(
        receptor_atoms, "W236", "NE1"
    )
    w_hydrogen = find_receptor_atom(
        receptor_atoms, "W236", "HE1"
    )

    for acceptor in ligand_acceptors:
        records.append(
            evaluate_pair(
                "W236",
                "receptor_to_ligand",
                w_donor,
                w_hydrogen,
                acceptor,
            )
        )

    # --------------------------------------------------------
    # S303: both possible directions
    # --------------------------------------------------------

    s_donor = find_receptor_atom(
        receptor_atoms, "S303", "OG"
    )
    s_hydrogen = find_receptor_atom(
        receptor_atoms, "S303", "HG"
    )

    # Receptor serine OH -> ligand acceptor
    for acceptor in ligand_acceptors:
        records.append(
            evaluate_pair(
                "S303",
                "receptor_to_ligand",
                s_donor,
                s_hydrogen,
                acceptor,
            )
        )

    # Ligand donor -> receptor serine OG
    for donor, hydrogen in ligand_donors:
        records.append(
            evaluate_pair(
                "S303",
                "ligand_to_receptor",
                donor,
                hydrogen,
                s_donor,
            )
        )

    # --------------------------------------------------------
    # L299 and F305: ligand donor -> backbone carbonyl O
    # --------------------------------------------------------

    for target in ["L299", "F305"]:
        acceptor = find_receptor_atom(
            receptor_atoms, target, "O"
        )

        for donor, hydrogen in ligand_donors:
            records.append(
                evaluate_pair(
                    target,
                    "ligand_to_receptor",
                    donor,
                    hydrogen,
                    acceptor,
                )
            )

    return records


# ============================================================
# FEATURE SUMMARY
# ============================================================

def summarize_features(records):
    features = ["W236", "S303", "L299", "F305"]
    summary = {}

    for feature in features:
        feature_records = [
            r for r in records
            if r["feature"] == feature
        ]

        passing = [
            r for r in feature_records
            if r["passed"] == 1
        ]

        key = feature.lower()

        summary[f"{key}_hb"] = int(len(passing) > 0)
        summary[f"{key}_passing_pairs"] = len(passing)

        if passing:
            best = max(
                passing,
                key=lambda r: (
                    r["dha_angle_deg"],
                    -r["da_distance_A"],
                    -r["ha_distance_A"],
                ),
            )

            summary[f"{key}_best_DA_A"] = best["da_distance_A"]
            summary[f"{key}_best_HA_A"] = best["ha_distance_A"]
            summary[f"{key}_best_DHA_deg"] = best["dha_angle_deg"]
        else:
            summary[f"{key}_best_DA_A"] = None
            summary[f"{key}_best_HA_A"] = None
            summary[f"{key}_best_DHA_deg"] = None

    summary["pharmacophore_count"] = sum(
        summary[f"{feature.lower()}_hb"]
        for feature in features
    )

    summary["total_tested_pairs"] = len(records)
    summary["total_passing_pairs"] = sum(
        r["passed"] for r in records
    )

    return summary


# ============================================================
# MAIN
# ============================================================

def main():
    print("STAGE A: NATIVE RETIGABINE VALIDATION")
    print("=" * 55)

    if not RECEPTOR.exists():
        raise FileNotFoundError(
            f"Receptor file not found: {RECEPTOR}"
        )

    if not NATIVE_LIGAND.exists():
        raise FileNotFoundError(
            f"Native ligand CIF not found: {NATIVE_LIGAND}"
        )

    print(f"Receptor: {RECEPTOR}")
    print(f"Native ligand CIF: {NATIVE_LIGAND}")
    print(
        f"Selected ligand: chain {NATIVE_LIGAND_CHAIN}, "
        f"{NATIVE_LIGAND_RESNAME} {NATIVE_LIGAND_RESID}"
    )

    receptor_atoms = parse_receptor(RECEPTOR)
    ligand_atoms = parse_native_ligand(NATIVE_LIGAND)

    print(f"Receptor atoms parsed: {len(receptor_atoms)}")

    validate_receptor(receptor_atoms)

    # Diagnostic distance for the expected W236 interaction.
    w_hydrogen = find_receptor_atom(
        receptor_atoms, "W236", "HE1"
    )
    ligand_map = ligand_atom_map(ligand_atoms)
    o3_distance = distance(w_hydrogen, ligand_map["O3"])

    print(
        "\nCoordinate-frame diagnostic:"
        f"\nW236 HE1 to native ligand O3 = {o3_distance:.3f} A"
    )

    if o3_distance > 5.0:
        raise RuntimeError(
            "The receptor and native ligand may not be in the "
            "same coordinate frame. Check the receptor preparation "
            "and the original 7CR2 coordinates before interpreting "
            "the interaction results."
        )

    records = evaluate_native_pose(
        ligand_atoms,
        receptor_atoms,
    )

    summary = summarize_features(records)

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    details_df = pd.DataFrame(records)
    features_df = pd.DataFrame([summary])

    details_df.to_csv(OUT_DETAILS, index=False)
    features_df.to_csv(OUT_FEATURES, index=False)

    summary_json = {
        "stage": "A_native_crystal_pose_validation",
        "native_ligand_file": str(NATIVE_LIGAND),
        "native_ligand_chain": NATIVE_LIGAND_CHAIN,
        "native_ligand_resname": NATIVE_LIGAND_RESNAME,
        "native_ligand_resid": NATIVE_LIGAND_RESID,
        "receptor_file": str(RECEPTOR),
        "criteria": {
            "maximum_donor_acceptor_A": MAX_DA,
            "maximum_hydrogen_acceptor_A": MAX_HA,
            "minimum_DHA_angle_degrees": MIN_DHA,
        },
        "ligand_donor_pairs": [
            {"donor": d, "hydrogen": h}
            for d, h in LIGAND_DONOR_PAIRS
        ],
        "ligand_acceptors": sorted(LIGAND_ACCEPTOR_NAMES),
        "w236_HE1_to_O3_A": o3_distance,
        "features": summary,
        "details_csv": str(OUT_DETAILS),
        "features_csv": str(OUT_FEATURES),
    }

    OUT_SUMMARY.write_text(
        json.dumps(summary_json, indent=2)
    )

    print("\n" + "=" * 55)
    print("STAGE A RESULTS")
    print("=" * 55)

    for feature in ["w236", "s303", "l299", "f305"]:
        flag = summary[f"{feature}_hb"]
        count = summary[f"{feature}_passing_pairs"]

        print(
            f"{feature.upper():5s}: "
            f"{'PASS' if flag else 'NO QUALIFYING PAIR'} "
            f"({count} passing pair(s))"
        )

    print(
        "\nPharmacophore count:",
        summary["pharmacophore_count"],
        "/ 4",
    )

    print("Total tested pairs:", summary["total_tested_pairs"])
    print("Total passing pairs:", summary["total_passing_pairs"])

    print("\nOutput files:")
    print(OUT_DETAILS)
    print(OUT_FEATURES)
    print(OUT_SUMMARY)

    print("\nSTAGE A COMPLETE")


if __name__ == "__main__":
    main()
