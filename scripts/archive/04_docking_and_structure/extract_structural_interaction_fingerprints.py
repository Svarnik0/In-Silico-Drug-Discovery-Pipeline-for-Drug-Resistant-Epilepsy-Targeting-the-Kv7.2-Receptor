
from pathlib import Path
import json
import math
import traceback

import numpy as np
import pandas as pd

from Bio.PDB import PDBParser
from meeko import PDBQTMolecule


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "scripts" / "common.py").exists())

POSE_DIR = ROOT / "docking" / "results" / "pore_7CR2" / "poses"
RECEPTOR_PDB = ROOT / "docking" / "receptors" / "pore_7CR2_receptor_H.pdb"
SCORES_CSV = ROOT / "docking" / "results" / "pore_7CR2_scores.csv"

NATIVE_PDB = ROOT / "docking" / "results" / "FBX_native_pose.pdb"

OUT_DIR = ROOT / "reports"
OUT_DIR.mkdir(parents=True, exist_ok=True)

POSE_OUT = OUT_DIR / "structural_interaction_fingerprints_pose_level.csv"
COMPOUND_OUT = OUT_DIR / "structural_interaction_fingerprints_compound.csv"
NATIVE_OUT = OUT_DIR / "structural_interaction_fingerprints_native_validation.csv"
FAILURE_OUT = OUT_DIR / "structural_interaction_fingerprints_failures.csv"

# Geometric thresholds, Angstroms
CONTACT_CUTOFF = 4.0
RESIDUE_CONTACT_CUTOFF = 5.0
HYDROPHOBIC_CUTOFF = 4.0
HB_HA_CUTOFF = 2.6
HB_DA_CUTOFF = 3.5
HB_ANGLE_CUTOFF = 120.0
DONOR_H_BOND_MAX = 1.30
AROMATIC_CENTROID_CUTOFF = 5.5
SALT_BRIDGE_CUTOFF = 4.0
CATION_PI_CUTOFF = 6.0

# Validated native 7CR2 contact residues
EXPECTED_NATIVE_RESIDUES = {
    ("A", "GLY", 239),
    ("A", "LEU", 243),
    ("A", "LEU", 272),
    ("A", "LEU", 312),
    ("A", "PHE", 240),
    ("A", "PHE", 305),
    ("A", "PRO", 308),
    ("A", "TRP", 236),
    ("B", "ILE", 300),
    ("B", "LEU", 299),
    ("B", "PHE", 304),
    ("B", "SER", 303),
    ("D", "PHE", 104),
}

# Residue atoms used to construct aromatic ring geometries
AROMATIC_RING_ATOMS = {
    "PHE": ["CG", "CD1", "CD2", "CE1", "CE2", "CZ"],
    "TYR": ["CG", "CD1", "CD2", "CE1", "CE2", "CZ"],
    "TRP": ["CD2", "CE2", "CE3", "CZ2", "CZ3", "CH2"],
    "HIS": ["CG", "ND1", "CD2", "CE1", "NE2"],
}

# ============================================================
# GENERAL HELPERS
# ============================================================

def residue_key(atom):
    residue = atom.get_parent()
    chain = residue.get_parent().id
    return (str(chain), str(residue.resname), int(residue.id[1]))


def atom_element(atom):
    element = str(atom.element).strip().upper()
    if not element:
        element = atom.name[0].upper()
    return element


def angle_degrees(a, vertex, c):
    a = np.asarray(a, dtype=float)
    vertex = np.asarray(vertex, dtype=float)
    c = np.asarray(c, dtype=float)

    v1 = a - vertex
    v2 = c - vertex

    denom = np.linalg.norm(v1) * np.linalg.norm(v2)
    if denom == 0:
        return np.nan

    cosine = np.dot(v1, v2) / denom
    return float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))


def residue_label(key):
    chain, resname, resnum = key
    return f"{chain}:{resname}{resnum}"


def safe_json(value):
    return json.dumps(value, separators=(",", ":"), sort_keys=True)


def ligand_atom_type(atom):
    return str(atom["atom_type"]).strip().upper()


def ligand_element(atom):
    return str(atom["name"]).strip().upper()[0]


def ligand_is_heavy(atom):
    return ligand_element(atom) not in ("H", "D")


def ligand_is_acceptor(atom):
    return ligand_atom_type(atom) in ("OA", "NA")


def ligand_is_hydrophobic(atom):
    return ligand_atom_type(atom) in ("C", "A", "S")


def protein_is_hydrophobic(atom):
    return atom_element(atom) in ("C", "S")


def protein_is_acceptor(atom):
    resname = atom.get_parent().resname
    name = atom.name.strip().upper()
    element = atom_element(atom)

    if element == "O":
        if name == "O":
            return True
        if name in {
            "OD1", "OD2", "OE1", "OE2",
            "OG", "OG1", "OH",
        }:
            return True

    if element == "S":
        return resname in ("MET", "CYS")

    if element == "N" and resname == "HIS":
        return name in ("ND1", "NE2")

    return False


def protein_is_positive(atom):
    resname = atom.get_parent().resname
    name = atom.name.strip().upper()

    return (
        (resname == "LYS" and name == "NZ")
        or (resname == "ARG" and name in ("NE", "NH1", "NH2"))
        or (resname == "HIS" and name in ("ND1", "NE2"))
    )


def protein_is_negative(atom):
    resname = atom.get_parent().resname
    name = atom.name.strip().upper()

    return (
        (resname == "ASP" and name in ("OD1", "OD2"))
        or (resname == "GLU" and name in ("OE1", "OE2"))
    )


# ============================================================
# RECEPTOR PREPARATION
# ============================================================

def load_receptor(path):
    parser = PDBParser(QUIET=True)
    structure = parser.get_structure("receptor", str(path))

    atoms = list(structure.get_atoms())

    heavy_atoms = [
        atom for atom in atoms
        if atom_element(atom) not in ("H", "D")
    ]

    hydrogen_atoms = [
        atom for atom in atoms
        if atom_element(atom) in ("H", "D")
    ]

    heavy_xyz = np.array(
        [atom.coord for atom in heavy_atoms],
        dtype=float,
    )

    # Map each explicit receptor hydrogen to its nearest plausible
    # covalently attached heavy atom in the same residue.
    donor_pairs = []

    for hydrogen in hydrogen_atoms:
        residue = hydrogen.get_parent()
        candidates = [
            atom for atom in residue.get_atoms()
            if atom_element(atom) in ("N", "O", "S")
        ]

        if not candidates:
            continue

        distances = [
            np.linalg.norm(atom.coord - hydrogen.coord)
            for atom in candidates
        ]

        best_index = int(np.argmin(distances))
        donor = candidates[best_index]
        bond_distance = float(distances[best_index])

        if bond_distance <= DONOR_H_BOND_MAX:
            donor_pairs.append((donor, hydrogen))

    acceptors = [
        atom for atom in heavy_atoms
        if protein_is_acceptor(atom)
    ]

    aromatic_rings = []

    for residue in structure.get_residues():
        if residue.resname not in AROMATIC_RING_ATOMS:
            continue

        names = AROMATIC_RING_ATOMS[residue.resname]

        ring_atoms = [
            residue[name]
            for name in names
            if name in residue
            and atom_element(residue[name]) in ("C", "N")
        ]

        if len(ring_atoms) < 5:
            continue

        coords = np.array([a.coord for a in ring_atoms], dtype=float)
        centroid = coords.mean(axis=0)

        _, _, vh = np.linalg.svd(coords - centroid, full_matrices=False)
        normal = vh[-1]
        normal = normal / np.linalg.norm(normal)

        aromatic_rings.append({
            "residue": residue_key(ring_atoms[0]),
            "centroid": centroid,
            "normal": normal,
            "atoms": ring_atoms,
        })

    return {
        "structure": structure,
        "atoms": atoms,
        "heavy_atoms": heavy_atoms,
        "heavy_xyz": heavy_xyz,
        "hydrogens": hydrogen_atoms,
        "donor_pairs": donor_pairs,
        "acceptors": acceptors,
        "aromatic_rings": aromatic_rings,
    }


# ============================================================
# LIGAND GEOMETRY AND INTERACTIONS
# ============================================================

def ligand_donor_pairs(atoms, coords):
    pairs = []

    hydrogen_indices = [
        i for i, atom in enumerate(atoms)
        if ligand_atom_type(atom) == "HD"
    ]

    donor_elements = ("N", "O", "S")

    for hi in hydrogen_indices:
        candidates = [
            i for i, atom in enumerate(atoms)
            if ligand_element(atom) in donor_elements
            and np.linalg.norm(coords[i] - coords[hi]) <= DONOR_H_BOND_MAX
        ]

        if not candidates:
            continue

        di = min(
            candidates,
            key=lambda i: np.linalg.norm(coords[i] - coords[hi])
        )
        pairs.append((di, hi))

    return pairs



def ligand_aromatic_rings(atoms, coords):
    """
    Identify aromatic ligand atom groups using AutoDock atom types.
    Include both aromatic carbon (A) and aromatic nitrogen (NA).
    This is still a geometric ring candidate detector, not a
    substitute for explicit chemical bond connectivity.
    """
    aromatic = [
        i for i, atom in enumerate(atoms)
        if ligand_atom_type(atom) in ("A", "NA")
    ]

    if len(aromatic) < 5:
        return []

    remaining = set(aromatic)
    components = []

    while remaining:
        seed = remaining.pop()
        component = {seed}
        stack = [seed]

        while stack:
            current = stack.pop()

            neighbours = [
                j for j in list(remaining)
                if np.linalg.norm(coords[current] - coords[j]) < 1.85
            ]

            for j in neighbours:
                remaining.remove(j)
                component.add(j)
                stack.append(j)

        if len(component) >= 5:
            components.append(sorted(component))

    rings = []

    for component in components:
        xyz = coords[component]
        centroid = xyz.mean(axis=0)

        _, _, vh = np.linalg.svd(
            xyz - centroid,
            full_matrices=False
        )

        normal = vh[-1]
        normal = normal / np.linalg.norm(normal)

        rings.append({
            "indices": component,
            "centroid": centroid,
            "normal": normal,
        })

    return rings



def calculate_hbonds(
    ligand_atoms,
    ligand_coords,
    receptor,
):
    results = []

    ligand_acceptors = [
        i for i, atom in enumerate(ligand_atoms)
        if ligand_is_acceptor(atom)
    ]

    ligand_donors = ligand_donor_pairs(ligand_atoms, ligand_coords)

    receptor_donors = receptor["donor_pairs"]
    receptor_acceptors = receptor["acceptors"]

    # Protein donor -> ligand acceptor
    for donor, hydrogen in receptor_donors:
        dxyz = donor.coord
        hxyz = hydrogen.coord

        for ai in ligand_acceptors:
            axyz = ligand_coords[ai]

            ha = float(np.linalg.norm(hxyz - axyz))
            da = float(np.linalg.norm(dxyz - axyz))
            angle = angle_degrees(dxyz, hxyz, axyz)

            if (
                ha <= HB_HA_CUTOFF
                and da <= HB_DA_CUTOFF
                and angle >= HB_ANGLE_CUTOFF
            ):
                results.append({
                    "direction": "protein_to_ligand",
                    "protein_residue": residue_key(donor),
                    "protein_donor": donor.name,
                    "protein_hydrogen": hydrogen.name,
                    "ligand_acceptor_index": int(ai),
                    "H_A_A": ha,
                    "D_A_A": da,
                    "D_H_A_deg": angle,
                })

    # Ligand donor -> protein acceptor
    for di, hi in ligand_donors:
        dxyz = ligand_coords[di]
        hxyz = ligand_coords[hi]

        for acceptor in receptor_acceptors:
            axyz = acceptor.coord

            ha = float(np.linalg.norm(hxyz - axyz))
            da = float(np.linalg.norm(dxyz - axyz))
            angle = angle_degrees(dxyz, hxyz, axyz)

            if (
                ha <= HB_HA_CUTOFF
                and da <= HB_DA_CUTOFF
                and angle >= HB_ANGLE_CUTOFF
            ):
                results.append({
                    "direction": "ligand_to_protein",
                    "protein_residue": residue_key(acceptor),
                    "protein_acceptor": acceptor.name,
                    "ligand_donor_index": int(di),
                    "ligand_hydrogen_index": int(hi),
                    "H_A_A": ha,
                    "D_A_A": da,
                    "D_H_A_deg": angle,
                })

    return results


def calculate_aromatic_interactions(
    ligand_atoms,
    ligand_coords,
    receptor,
):
    ligand_rings = ligand_aromatic_rings(ligand_atoms, ligand_coords)
    results = []

    for lr in ligand_rings:
        for pr in receptor["aromatic_rings"]:
            delta = lr["centroid"] - pr["centroid"]
            distance = float(np.linalg.norm(delta))

            if distance > AROMATIC_CENTROID_CUTOFF:
                continue

            cosine = abs(float(np.dot(lr["normal"], pr["normal"])))
            cosine = np.clip(cosine, -1.0, 1.0)
            angle = float(np.degrees(np.arccos(cosine)))

            if angle <= 30.0:
                geometry = "parallel_candidate"
            elif angle >= 60.0:
                geometry = "edge_or_t_candidate"
            else:
                geometry = "intermediate_candidate"

            results.append({
                "protein_residue": pr["residue"],
                "centroid_distance_A": distance,
                "ring_normal_angle_deg": angle,
                "geometry": geometry,
                "ligand_ring_atoms": lr["indices"],
            })

    return results


def calculate_salt_bridges(ligand_atoms, ligand_coords, receptor):
    results = []

    positive_ligand = [
        i for i, atom in enumerate(ligand_atoms)
        if float(atom["partial_charges"]) >= 0.30
        and ligand_element(atom) in ("N", "O", "S")
    ]

    negative_ligand = [
        i for i, atom in enumerate(ligand_atoms)
        if float(atom["partial_charges"]) <= -0.30
        and ligand_element(atom) in ("N", "O", "S")
    ]

    for atom in receptor["heavy_atoms"]:
        key = residue_key(atom)

        if protein_is_negative(atom):
            for i in positive_ligand:
                distance = float(np.linalg.norm(ligand_coords[i] - atom.coord))
                if distance <= SALT_BRIDGE_CUTOFF:
                    results.append({
                        "ligand_atom_index": int(i),
                        "protein_residue": key,
                        "protein_atom": atom.name,
                        "distance_A": distance,
                        "type": "positive_ligand_negative_protein",
                    })

        if protein_is_positive(atom):
            for i in negative_ligand:
                distance = float(np.linalg.norm(ligand_coords[i] - atom.coord))
                if distance <= SALT_BRIDGE_CUTOFF:
                    results.append({
                        "ligand_atom_index": int(i),
                        "protein_residue": key,
                        "protein_atom": atom.name,
                        "distance_A": distance,
                        "type": "negative_ligand_positive_protein",
                    })

    return results


def calculate_cation_pi(
    ligand_atoms,
    ligand_coords,
    receptor,
):
    results = []

    ligand_rings = ligand_aromatic_rings(ligand_atoms, ligand_coords)

    positive_protein = [
        atom for atom in receptor["heavy_atoms"]
        if protein_is_positive(atom)
    ]

    positive_ligand = [
        i for i, atom in enumerate(ligand_atoms)
        if float(atom["partial_charges"]) >= 0.30
        and ligand_element(atom) == "N"
    ]

    for ring in ligand_rings:
        for atom in positive_protein:
            distance = float(np.linalg.norm(ring["centroid"] - atom.coord))
            if distance <= CATION_PI_CUTOFF:
                results.append({
                    "direction": "protein_cation_ligand_aromatic",
                    "protein_residue": residue_key(atom),
                    "protein_atom": atom.name,
                    "distance_A": distance,
                })

    for ring in receptor["aromatic_rings"]:
        for i in positive_ligand:
            distance = float(np.linalg.norm(ligand_coords[i] - ring["centroid"]))
            if distance <= CATION_PI_CUTOFF:
                results.append({
                    "direction": "ligand_cation_protein_aromatic",
                    "protein_residue": ring["residue"],
                    "ligand_atom_index": int(i),
                    "distance_A": distance,
                })

    return results


def analyze_pose(ligand_atoms, ligand_coords, receptor):
    heavy_indices = [
        i for i, atom in enumerate(ligand_atoms)
        if ligand_is_heavy(atom)
    ]

    protein_heavy = receptor["heavy_atoms"]
    protein_xyz = receptor["heavy_xyz"]

    ligand_heavy_xyz = ligand_coords[heavy_indices]

    distances = np.linalg.norm(
        ligand_heavy_xyz[:, None, :] - protein_xyz[None, :, :],
        axis=2,
    )

    contact_pairs_4 = np.argwhere(distances <= CONTACT_CUTOFF)
    contact_pairs_5 = np.argwhere(distances <= RESIDUE_CONTACT_CUTOFF)

    residues_4 = {
        residue_key(protein_heavy[j])
        for _, j in contact_pairs_4
    }

    residues_5 = {
        residue_key(protein_heavy[j])
        for _, j in contact_pairs_5
    }

    hydrophobic_pairs = []

    for local_i, protein_j in contact_pairs_4:
        ligand_i = heavy_indices[int(local_i)]
        la = ligand_atoms[ligand_i]
        pa = protein_heavy[int(protein_j)]

        if ligand_is_hydrophobic(la) and protein_is_hydrophobic(pa):
            hydrophobic_pairs.append({
                "ligand_atom_index": int(ligand_i),
                "protein_residue": residue_key(pa),
                "protein_atom": pa.name,
                "distance_A": float(distances[local_i, protein_j]),
            })

    hbonds = calculate_hbonds(ligand_atoms, ligand_coords, receptor)
    aromatic = calculate_aromatic_interactions(
        ligand_atoms, ligand_coords, receptor
    )
    salt_bridges = calculate_salt_bridges(
        ligand_atoms, ligand_coords, receptor
    )
    cation_pi = calculate_cation_pi(
        ligand_atoms, ligand_coords, receptor
    )

    min_distance = float(distances.min()) if distances.size else np.nan

    residue_min_distances = {}
    for residue in residues_5:
        indices = [
            j for j, atom in enumerate(protein_heavy)
            if residue_key(atom) == residue
        ]
        if indices:
            residue_min_distances[residue_label(residue)] = round(
                float(distances[:, indices].min()), 3
            )

    return {
        "n_ligand_heavy_atoms": len(heavy_indices),
        "min_protein_distance_A": min_distance,
        "n_atom_pairs_le4A": int(len(contact_pairs_4)),
        "n_atom_pairs_le5A": int(len(contact_pairs_5)),
        "n_contact_residues_le4A": len(residues_4),
        "n_contact_residues_le5A": len(residues_5),
        "n_hydrophobic_pairs_le4A": len(hydrophobic_pairs),
        "n_hbonds": len(hbonds),
        "n_aromatic_interactions": len(aromatic),
        "n_salt_bridges": len(salt_bridges),
        "n_cation_pi": len(cation_pi),
        "contact_residues_le4A": safe_json(
            sorted(residue_label(x) for x in residues_4)
        ),
        "contact_residues_le5A": safe_json(
            sorted(residue_label(x) for x in residues_5)
        ),
        "residue_min_distances_A": safe_json(residue_min_distances),
        "hydrophobic_interactions": safe_json(hydrophobic_pairs),
        "hydrogen_bonds": safe_json(hbonds),
        "aromatic_interactions": safe_json(aromatic),
        "salt_bridges": safe_json(salt_bridges),
        "cation_pi_interactions": safe_json(cation_pi),
    }


# ============================================================
# NATIVE RETIGABINE VALIDATION
# ============================================================

def validate_native(receptor):
    parser = PDBParser(QUIET=True)
    structure = parser.get_structure("native_ligand", str(NATIVE_PDB))

    ligand_atoms = [
        atom for atom in structure.get_atoms()
        if atom_element(atom) not in ("H", "D")
    ]

    protein_atoms = receptor["heavy_atoms"]
    protein_xyz = receptor["heavy_xyz"]

    ligand_xyz = np.array([atom.coord for atom in ligand_atoms], dtype=float)

    distances = np.linalg.norm(
        ligand_xyz[:, None, :] - protein_xyz[None, :, :],
        axis=2,
    )

    pairs = np.argwhere(distances <= RESIDUE_CONTACT_CUTOFF)

    observed = {
        residue_key(protein_atoms[j])
        for _, j in pairs
    }

    rows = []

    for residue in sorted(EXPECTED_NATIVE_RESIDUES | observed):
        indices = [
            j for j, atom in enumerate(protein_atoms)
            if residue_key(atom) == residue
        ]

        minimum = (
            float(distances[:, indices].min())
            if indices else np.nan
        )

        expected = residue in EXPECTED_NATIVE_RESIDUES
        found = residue in observed

        rows.append({
            "residue": residue_label(residue),
            "expected_native_contact": expected,
            "observed_native_contact_le5A": found,
            "minimum_distance_A": round(minimum, 3)
            if np.isfinite(minimum) else np.nan,
            "validation": (
                "matched" if expected and found
                else "missing_expected" if expected
                else "additional_contact"
            ),
        })

    validation = pd.DataFrame(rows)

    summary = pd.DataFrame([{
        "ligand_heavy_atoms": len(ligand_atoms),
        "receptor_heavy_atoms": len(protein_atoms),
        "minimum_distance_A": float(distances.min()),
        "atom_pairs_le5A": int(len(pairs)),
        "expected_residues": len(EXPECTED_NATIVE_RESIDUES),
        "observed_residues": len(observed),
        "matched_expected_residues": len(
            EXPECTED_NATIVE_RESIDUES & observed
        ),
        "missing_expected_residues": len(
            EXPECTED_NATIVE_RESIDUES - observed
        ),
        "additional_observed_residues": len(
            observed - EXPECTED_NATIVE_RESIDUES
        ),
    }])

    validation.to_csv(NATIVE_OUT, index=False)

    return summary, validation


# ============================================================
# POSE EXTRACTION
# ============================================================

def load_score_metadata():
    if not SCORES_CSV.exists():
        return {}

    df = pd.read_csv(SCORES_CSV)

    if "compound_id" not in df.columns:
        return {}

    return {
        str(row["compound_id"]): row.to_dict()
        for _, row in df.iterrows()
    }


def extract_all_poses(receptor):
    rows = []
    failures = []

    pose_files = sorted(POSE_DIR.glob("*.pdbqt"))
    metadata = load_score_metadata()

    print(f"Pose files found: {len(pose_files)}")

    for file_number, pose_file in enumerate(pose_files, start=1):
        compound_id = pose_file.stem

        try:
            pdbqt = PDBQTMolecule.from_file(
                str(pose_file),
                name=compound_id,
            )

            atoms = pdbqt._atoms
            positions = pdbqt._positions

            if positions.ndim != 3:
                raise ValueError(
                    f"Unexpected pose coordinate shape: {positions.shape}"
                )

            if positions.shape[1] != len(atoms):
                raise ValueError(
                    "Atom count does not match pose coordinate array"
                )

            meta = metadata.get(compound_id, {})

            for pose_index in range(positions.shape[0]):
                coords = np.asarray(positions[pose_index], dtype=float)

                result = analyze_pose(atoms, coords, receptor)

                row = {
                    "compound_id": compound_id,
                    "pose_index": pose_index + 1,
                    "n_poses_in_file": int(positions.shape[0]),
                    "kind": meta.get("kind", ""),
                    "fold": meta.get("fold", np.nan),
                    "vina_score": meta.get("vina_score", np.nan),
                    "status": meta.get("status", ""),
                }

                row.update(result)
                rows.append(row)

        except Exception as exc:
            failures.append({
                "compound_id": compound_id,
                "file": str(pose_file),
                "error": str(exc),
                "traceback": traceback.format_exc(limit=3),
            })

        if file_number % 50 == 0 or file_number == len(pose_files):
            print(
                f"Processed {file_number}/{len(pose_files)} files; "
                f"pose records: {len(rows)}; failures: {len(failures)}"
            )

    return pd.DataFrame(rows), pd.DataFrame(failures)


# ============================================================
# COMPOUND-LEVEL AGGREGATION
# ============================================================

NUMERIC_FEATURES = [
    "n_ligand_heavy_atoms",
    "min_protein_distance_A",
    "n_atom_pairs_le4A",
    "n_atom_pairs_le5A",
    "n_contact_residues_le4A",
    "n_contact_residues_le5A",
    "n_hydrophobic_pairs_le4A",
    "n_hbonds",
    "n_aromatic_interactions",
    "n_salt_bridges",
    "n_cation_pi",
]


def aggregate_compounds(pose_df):
    if pose_df.empty:
        return pd.DataFrame()

    output = []

    for compound_id, group in pose_df.groupby("compound_id", sort=False):
        row = {
            "compound_id": compound_id,
            "n_poses_analyzed": int(len(group)),
        }

        for col in ("kind", "fold"):
            if col in group.columns:
                values = group[col].dropna()
                row[col] = values.iloc[0] if len(values) else np.nan

        for feature in NUMERIC_FEATURES:
            values = pd.to_numeric(group[feature], errors="coerce")

            row[f"{feature}_mean"] = float(values.mean())
            row[f"{feature}_max"] = float(values.max())
            row[f"{feature}_std"] = float(values.std(ddof=0))

            if feature.startswith("n_") and feature != "n_ligand_heavy_atoms":
                row[f"{feature}_pose_frequency"] = float(
                    (values > 0).mean()
                )

        # Residue-level contact persistence across poses
        residue_counts = {}

        for value in group["contact_residues_le5A"].dropna():
            try:
                residues = json.loads(value)
            except Exception:
                continue

            for residue in residues:
                residue_counts[residue] = (
                    residue_counts.get(residue, 0) + 1
                )

        for residue, count in residue_counts.items():
            row[f"contact_freq_{residue}"] = count / len(group)

        # H-bond residue persistence
        hb_counts = {}

        for value in group["hydrogen_bonds"].dropna():
            try:
                interactions = json.loads(value)
            except Exception:
                continue

            for interaction in interactions:
                key = interaction.get("protein_residue")
                if key is not None:
                    label = residue_label(tuple(key))
                    hb_counts[label] = hb_counts.get(label, 0) + 1

        for residue, count in hb_counts.items():
            row[f"hbond_freq_{residue}"] = count / len(group)

        output.append(row)

    return pd.DataFrame(output)


# ============================================================
# MAIN
# ============================================================

def main():
    for path in (POSE_DIR, RECEPTOR_PDB, NATIVE_PDB):
        if not path.exists():
            raise FileNotFoundError(f"Required input missing: {path}")

    print("Loading hydrogenated 7CR2 receptor...")
    receptor = load_receptor(RECEPTOR_PDB)

    print(
        f"Receptor heavy atoms: {len(receptor['heavy_atoms'])}; "
        f"explicit hydrogens: {len(receptor['hydrogens'])}; "
        f"donor-H pairs: {len(receptor['donor_pairs'])}; "
        f"acceptors: {len(receptor['acceptors'])}; "
        f"aromatic rings: {len(receptor['aromatic_rings'])}"
    )

    print("\nValidating native experimental retigabine pose...")
    native_summary, native_detail = validate_native(receptor)
    native_summary.to_csv(
        OUT_DIR / "structural_interaction_fingerprints_native_summary.csv",
        index=False,
    )

    print(native_summary.to_string(index=False))

    missing = int(native_summary.iloc[0]["missing_expected_residues"])
    if missing:
        print(
            "WARNING: Native contact validation did not recover "
            f"all expected residues ({missing} missing)."
        )
    else:
        print("Native contact validation: all 13 expected residues recovered.")

    print("\nExtracting pose-level fingerprints...")
    pose_df, failures_df = extract_all_poses(receptor)

    pose_df.to_csv(POSE_OUT, index=False)
    failures_df.to_csv(FAILURE_OUT, index=False)

    print("\nAggregating compound-level fingerprints...")
    compound_df = aggregate_compounds(pose_df)
    compound_df.to_csv(COMPOUND_OUT, index=False)

    print("\n================ FINAL SUMMARY ================")
    print("Pose-level rows:", len(pose_df))
    print("Compounds analyzed:", pose_df["compound_id"].nunique()
          if not pose_df.empty else 0)
    print("Failed files:", len(failures_df))
    print("Compound-level rows:", len(compound_df))
    print("Native expected residues recovered:",
          int(native_summary.iloc[0]["matched_expected_residues"]),
          "/ 13")

    print("\nOutput files:")
    print(POSE_OUT)
    print(COMPOUND_OUT)
    print(NATIVE_OUT)
    print(OUT_DIR / "structural_interaction_fingerprints_native_summary.csv")
    print(FAILURE_OUT)


if __name__ == "__main__":
    main()
