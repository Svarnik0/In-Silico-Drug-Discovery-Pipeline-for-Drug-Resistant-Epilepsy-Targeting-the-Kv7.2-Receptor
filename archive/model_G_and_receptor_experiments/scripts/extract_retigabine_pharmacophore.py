
from pathlib import Path
import json
import math
import pandas as pd
import numpy as np

# ------------------------------------------------------------
# Configuration
# ------------------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

BENCHMARK = ROOT / "reports" / "model_comparison_ABCD.csv"
POSE_DIR = ROOT / "docking" / "results" / "pore_7CR2" / "poses"
RECEPTOR = ROOT / "docking" / "receptors" / "pore_7CR2_receptor.pdbqt"

OUT_FEATURES = ROOT / "reports" / "retigabine_pharmacophore_features.csv"
OUT_DETAILS = ROOT / "reports" / "retigabine_pharmacophore_pose_details.csv"
OUT_SUMMARY = ROOT / "reports" / "retigabine_pharmacophore_summary.json"

# Predeclared geometric hydrogen-bond criteria
MAX_DA = 3.5       # donor-acceptor distance, Angstrom
MAX_HA = 2.6       # hydrogen-acceptor distance, Angstrom
MIN_DHA = 120.0    # donor-hydrogen-acceptor angle, degrees

EXPECTED_POSES = 9

# Literature-derived residue assignments in the prepared receptor.
# These chain assignments are specific to this 7CR2 receptor.
TARGETS = {
    "W236": ("A", 236, "TRP"),
    "S303": ("B", 303, "SER"),
    "L299": ("B", 299, "LEU"),
    "F305": ("A", 305, "PHE"),
}


# ------------------------------------------------------------
# PDBQT parsing
# ------------------------------------------------------------

def parse_atom_line(line):
    """Parse one PDBQT ATOM/HETATM record."""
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
        "charge": float(line[70:76]),
        "type": line[77:79].strip(),
    }


def parse_receptor(path):
    atoms = []
    for line in path.read_text(errors="replace").splitlines():
        if line.startswith(("ATOM", "HETATM")):
            atoms.append(parse_atom_line(line))

    return atoms


def parse_ligand_models(path):
    """Return {model_number: [atom, ...]} from a multi-pose PDBQT."""
    models = {}
    current_model = 1

    for line in path.read_text(errors="replace").splitlines():
        if line.startswith("MODEL"):
            current_model = int(line.split()[1])
            models[current_model] = []

        elif line.startswith(("ATOM", "HETATM")):
            models.setdefault(current_model, []).append(
                parse_atom_line(line)
            )

    return models


# ------------------------------------------------------------
# Geometry
# ------------------------------------------------------------

def distance(a, b):
    return float(np.linalg.norm(a["xyz"] - b["xyz"]))


def angle_dha(donor, hydrogen, acceptor):
    """
    Calculate D-H-A angle.
    A linear hydrogen bond approaches 180 degrees.
    """
    v1 = donor["xyz"] - hydrogen["xyz"]
    v2 = acceptor["xyz"] - hydrogen["xyz"]

    n1 = np.linalg.norm(v1)
    n2 = np.linalg.norm(v2)

    if n1 == 0 or n2 == 0:
        return 0.0

    cosine = np.dot(v1, v2) / (n1 * n2)
    cosine = np.clip(cosine, -1.0, 1.0)

    return float(np.degrees(np.arccos(cosine)))


def donor_hydrogen_pairs(atoms):
    """
    Identify explicit donor-H pairs using PDBQT HD atom types.
    The nearest compatible heavy atom within 1.25 A is assigned
    as the parent donor.
    """
    pairs = []

    hydrogens = [a for a in atoms if a["type"] == "HD"]
    heavy_donors = [
        a for a in atoms
        if a["type"] in {"N", "OA", "SA"}
    ]

    for hydrogen in hydrogens:
        candidates = [
            donor for donor in heavy_donors
            if donor["chain"] == hydrogen["chain"]
            and donor["resnum"] == hydrogen["resnum"]
            and donor["resname"] == hydrogen["resname"]
            and distance(donor, hydrogen) <= 1.25
        ]

        if not candidates:
            continue

        donor = min(candidates, key=lambda a: distance(a, hydrogen))
        pairs.append((donor, hydrogen))

    return pairs


def is_hbond(donor, hydrogen, acceptor):
    da = distance(donor, acceptor)
    ha = distance(hydrogen, acceptor)
    dha = angle_dha(donor, hydrogen, acceptor)

    passed = (
        da <= MAX_DA
        and ha <= MAX_HA
        and dha >= MIN_DHA
    )

    return passed, da, ha, dha


# ------------------------------------------------------------
# Receptor atom validation
# ------------------------------------------------------------

def get_receptor_atoms(receptor_atoms, key, atom_names):
    chain, resnum, resname = TARGETS[key]

    found = [
        a for a in receptor_atoms
        if a["chain"] == chain
        and a["resnum"] == resnum
        and a["resname"] == resname
        and a["name"] in atom_names
    ]

    return found


def validate_receptor(receptor_atoms):
    required = {
        "W236": {"NE1", "HE1"},
        "S303": {"OG", "HG"},
        "L299": {"O"},
        "F305": {"O"},
    }

    errors = []

    for key, names in required.items():
        found = {
            a["name"] for a in get_receptor_atoms(
                receptor_atoms, key, names
            )
        }

        missing = names - found

        if missing:
            errors.append(f"{key}: missing {sorted(missing)}")

    if errors:
        raise RuntimeError(
            "Receptor validation failed:\n" + "\n".join(errors)
        )


# ------------------------------------------------------------
# Hydrogen-bond feature calculation
# ------------------------------------------------------------

def evaluate_feature(donor_pairs, acceptors):
    """
    Return whether any geometrically valid hydrogen bond exists,
    together with the best geometry observed.
    """
    best = None

    for donor, hydrogen in donor_pairs:
        for acceptor in acceptors:
            passed, da, ha, dha = is_hbond(
                donor, hydrogen, acceptor
            )

            record = {
                "passed": passed,
                "donor_atom": donor["name"],
                "hydrogen_atom": hydrogen["name"],
                "acceptor_atom": acceptor["name"],
                "da_distance": da,
                "ha_distance": ha,
                "dha_angle": dha,
            }

            if best is None:
                best = record
            elif (
                passed and not best["passed"]
            ) or (
                passed == best["passed"]
                and dha > best["dha_angle"]
            ):
                best = record

    if best is None:
        return False, None

    return best["passed"], best


def evaluate_pose(ligand_atoms, receptor_atoms):
    ligand_pairs = donor_hydrogen_pairs(ligand_atoms)

    ligand_acceptors = [
        a for a in ligand_atoms
        if a["type"] in {"OA", "NA", "SA"}
    ]

    # W236: receptor indole NH donor -> ligand acceptor
    w_donor = get_receptor_atoms(
        receptor_atoms, "W236", {"NE1"}
    )
    w_hydrogen = get_receptor_atoms(
        receptor_atoms, "W236", {"HE1"}
    )
    w_pairs = [
        (d, h) for d in w_donor for h in w_hydrogen
        if d["chain"] == h["chain"]
    ]
    w236, w_detail = evaluate_feature(
        w_pairs, ligand_acceptors
    )

    # S303: either receptor OH donates to ligand acceptor,
    # or ligand donor donates to receptor OG.
    s_donor = get_receptor_atoms(
        receptor_atoms, "S303", {"OG"}
    )
    s_hydrogen = get_receptor_atoms(
        receptor_atoms, "S303", {"HG"}
    )
    s_pairs = [
        (d, h) for d in s_donor for h in s_hydrogen
        if d["chain"] == h["chain"]
    ]

    s_forward, s_detail_forward = evaluate_feature(
        s_pairs, ligand_acceptors
    )

    s_acceptors = get_receptor_atoms(
        receptor_atoms, "S303", {"OG"}
    )
    s_reverse, s_detail_reverse = evaluate_feature(
        ligand_pairs, s_acceptors
    )

    s303 = s_forward or s_reverse

    s_detail = (
        s_detail_forward if s_forward
        else s_detail_reverse if s_reverse
        else s_detail_forward or s_detail_reverse
    )

    # L299 and F305: ligand donor -> backbone carbonyl O
    l_acceptors = get_receptor_atoms(
        receptor_atoms, "L299", {"O"}
    )
    f_acceptors = get_receptor_atoms(
        receptor_atoms, "F305", {"O"}
    )

    l299, l_detail = evaluate_feature(
        ligand_pairs, l_acceptors
    )
    f305, f_detail = evaluate_feature(
        ligand_pairs, f_acceptors
    )

    flags = {
        "w236_hb": int(w236),
        "s303_hb": int(s303),
        "l299_hb": int(l299),
        "f305_hb": int(f305),
    }

    details = {
        "w236": w_detail,
        "s303": s_detail,
        "l299": l_detail,
        "f305": f_detail,
    }

    return flags, details


# ------------------------------------------------------------
# Main extraction
# ------------------------------------------------------------

def main():
    for path in [BENCHMARK, RECEPTOR, POSE_DIR]:
        if not path.exists():
            raise FileNotFoundError(path)

    benchmark = pd.read_csv(BENCHMARK)

    required_columns = {
        "compound_id", "kind", "fold", "label"
    }
    missing = required_columns - set(benchmark.columns)

    if missing:
        raise RuntimeError(
            f"Benchmark is missing columns: {sorted(missing)}"
        )

    receptor_atoms = parse_receptor(RECEPTOR)
    validate_receptor(receptor_atoms)

    detail_rows = []
    summary_rows = []
    missing_pose_ids = []
    invalid_pose_ids = []

    compounds = benchmark.drop_duplicates("compound_id")

    print(f"Benchmark compounds: {len(compounds)}")
    print(f"Receptor atoms parsed: {len(receptor_atoms)}")
    print("Receptor residue/atom validation: PASS")

    for index, row in compounds.iterrows():
        compound_id = str(row["compound_id"])
        pose_path = POSE_DIR / f"{compound_id}.pdbqt"

        if not pose_path.exists():
            missing_pose_ids.append(compound_id)
            continue

        try:
            models = parse_ligand_models(pose_path)

            if len(models) != EXPECTED_POSES:
                invalid_pose_ids.append({
                    "compound_id": compound_id,
                    "reason": f"Expected {EXPECTED_POSES} poses; found {len(models)}"
                })
                continue

            compound_pose_rows = []

            for model_number in sorted(models):
                ligand_atoms = models[model_number]

                flags, details = evaluate_pose(
                    ligand_atoms, receptor_atoms
                )

                count = sum(flags.values())

                pose_record = {
                    "compound_id": compound_id,
                    "kind": row["kind"],
                    "fold": int(row["fold"]),
                    "label": int(row["label"]),
                    "pose": model_number,
                    **flags,
                    "pharmacophore_count": count,
                }

                detail_rows.append(pose_record)
                compound_pose_rows.append(pose_record)

                for feature, detail in details.items():
                    if detail is not None:
                        detail_rows[-1][f"{feature}_da_A"] = detail["da_distance"]
                        detail_rows[-1][f"{feature}_ha_A"] = detail["ha_distance"]
                        detail_rows[-1][f"{feature}_dha_deg"] = detail["dha_angle"]

            pose_df = pd.DataFrame(compound_pose_rows)

            summary = {
                "compound_id": compound_id,
                "kind": row["kind"],
                "fold": int(row["fold"]),
                "label": int(row["label"]),
                "n_poses": len(pose_df),
            }

            for feature in [
                "w236_hb", "s303_hb", "l299_hb", "f305_hb"
            ]:
                fraction = float(pose_df[feature].mean())
                summary[feature] = fraction
                summary[f"{feature}_any"] = int(
                    pose_df[feature].any()
                )

            summary["pharmacophore_count_mean"] = float(
                pose_df["pharmacophore_count"].mean()
            )
            summary["pharmacophore_count_max"] = int(
                pose_df["pharmacophore_count"].max()
            )

            summary_rows.append(summary)

        except Exception as exc:
            invalid_pose_ids.append({
                "compound_id": compound_id,
                "reason": str(exc),
            })

        if len(summary_rows) % 100 == 0 and summary_rows:
            print(
                f"Processed {len(summary_rows)}/{len(compounds)} compounds"
            )

    features_df = pd.DataFrame(summary_rows)
    details_df = pd.DataFrame(detail_rows)

    OUT_FEATURES.parent.mkdir(parents=True, exist_ok=True)

    features_df.to_csv(OUT_FEATURES, index=False)
    details_df.to_csv(OUT_DETAILS, index=False)

    summary_json = {
        "benchmark_compounds": int(len(compounds)),
        "successfully_processed": int(len(features_df)),
        "pose_detail_rows": int(len(details_df)),
        "expected_poses_per_compound": EXPECTED_POSES,
        "missing_pose_count": len(missing_pose_ids),
        "missing_pose_examples": missing_pose_ids[:20],
        "invalid_pose_count": len(invalid_pose_ids),
        "invalid_pose_examples": invalid_pose_ids[:20],
        "criteria": {
            "donor_acceptor_max_A": MAX_DA,
            "hydrogen_acceptor_max_A": MAX_HA,
            "minimum_DHA_angle_deg": MIN_DHA,
        },
        "receptor": str(RECEPTOR),
        "pose_directory": str(POSE_DIR),
        "features_file": str(OUT_FEATURES),
        "details_file": str(OUT_DETAILS),
    }

    OUT_SUMMARY.write_text(
        json.dumps(summary_json, indent=2)
    )

    print("\nEXTRACTION COMPLETE")
    print(json.dumps(summary_json, indent=2))
    print("\nFeature means:")
    if not features_df.empty:
        print(
            features_df[
                [
                    "w236_hb", "s303_hb", "l299_hb",
                    "f305_hb", "pharmacophore_count_mean"
                ]
            ].mean().round(4)
        )


if __name__ == "__main__":
    main()
