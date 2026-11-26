
from pathlib import Path
import csv
import re
import math
import numpy as np

from rdkit import Chem
from rdkit.ML.Cluster import Butina
from rdkit.Chem import rdMolAlign
from Bio.PDB import PDBParser


# ============================================================
# FILES AND SETTINGS
# ============================================================

ROOT = Path(__file__).resolve().parent

SDF_FILE = ROOT / "ligands" / "FBX_native.sdf"
POSE_FILE = ROOT / "docking" / "results" / "FBX_native_redocked.pdbqt"
RECEPTOR_FILE = ROOT / "docking" / "receptors" / "pore_7CR2_receptor.pdbqt"

OUTPUT_CSV = (
    ROOT / "docking" / "results"
    / "FBX_docking_interactions_detailed.csv"
)

ATOM_NAMES = [
    "C10", "C13", "C15", "C17", "C20", "C21", "C22",
    "C7", "C8", "C9", "C11", "C12", "C14", "C16",
    "C18", "C19", "F1", "N4", "N5", "N6", "O2", "O3",
    "H1", "H2", "H3", "H4", "H5", "H6", "H7", "H8",
    "H9", "H10", "H11", "H12", "H13", "H14", "H15",
    "H16", "H17", "H18"
]

HEAVY_NAMES = [
    name for name in ATOM_NAMES
    if not name.startswith("H")
]

# Original experimental geometry thresholds.
# Do not relax these thresholds.
DA_CUTOFF = 3.5
HA_CUTOFF = 2.6
ANGLE_CUTOFF = 120.0


# ============================================================
# BASIC GEOMETRY
# ============================================================

def dist(a, b):
    return float(
        np.linalg.norm(
            np.asarray(a) - np.asarray(b)
        )
    )


def angle_dha(d, h, a):
    v1 = np.asarray(d, float) - np.asarray(h, float)
    v2 = np.asarray(a, float) - np.asarray(h, float)

    denom = np.linalg.norm(v1) * np.linalg.norm(v2)

    if denom == 0:
        return float("nan")

    cosine = np.clip(
        np.dot(v1, v2) / denom,
        -1.0,
        1.0
    )

    return math.degrees(math.acos(cosine))


# ============================================================
# READ MEEKO ATOM INDEX MAP
# ============================================================

def read_index_map(path):
    mapping = {}

    with open(path, encoding="utf-8") as fh:

        for line in fh:

            if "REMARK INDEX MAP" in line:

                numbers = [
                    int(x)
                    for x in re.findall(
                        r"\d+",
                        line.split("REMARK INDEX MAP", 1)[1]
                    )
                ]

                for i in range(0, len(numbers) - 1, 2):
                    mapping[numbers[i]] = numbers[i + 1]

    if not mapping:
        raise RuntimeError(
            "No Meeko REMARK INDEX MAP found in redocked PDBQT."
        )

    return mapping


# ============================================================
# READ VINA MODELS AND AFFINITIES
# ============================================================

def read_models_and_scores(path):

    models = {}
    scores = {}

    current_model = None

    score_pattern = re.compile(
        r"REMARK\s+VINA\s+RESULT:\s*(-?\d+(?:\.\d+)?)",
        re.IGNORECASE
    )

    with open(path, encoding="utf-8") as fh:

        for line in fh:

            if line.startswith("MODEL"):

                current_model = int(line.split()[1])
                models[current_model] = {}

            elif line.startswith("ENDMDL"):

                current_model = None

            elif current_model is not None:

                score_match = score_pattern.search(line)

                if score_match:
                    scores[current_model] = float(
                        score_match.group(1)
                    )

                if line.startswith(("ATOM", "HETATM")):

                    serial = int(line[6:11])

                    models[current_model][serial] = np.array([
                        float(line[30:38]),
                        float(line[38:46]),
                        float(line[46:54])
                    ])

    if not models:
        raise RuntimeError(
            "No MODEL records found in redocked PDBQT."
        )

    return models, scores


# ============================================================
# READ RECEPTOR TARGET ATOMS
# ============================================================

def receptor_atoms(path):

    structure = PDBParser(QUIET=True).get_structure(
        "rec",
        str(path)
    )

    wanted = {
        ("A", 236, "TRP", "NE1"),
        ("A", 236, "TRP", "HE1"),
        ("B", 303, "SER", "OG"),
        ("B", 299, "LEU", "O"),
        ("A", 305, "PHE", "O"),
    }

    found = {}

    for atom in structure.get_atoms():

        residue = atom.get_parent()
        chain = residue.get_parent()

        key = (
            chain.id,
            residue.id[1],
            residue.resname,
            atom.get_name()
        )

        if key in wanted:
            found[key] = np.asarray(
                atom.coord,
                dtype=float
            )

    missing = wanted - set(found)

    if missing:
        raise RuntimeError(
            f"Missing receptor atoms: {sorted(missing)}"
        )

    return found


# ============================================================
# NATIVE LIGAND COORDINATES
# ============================================================

def native_coordinates(mol):

    conformer = mol.GetConformer()

    if mol.GetNumAtoms() != len(ATOM_NAMES):

        raise RuntimeError(
            f"Expected {len(ATOM_NAMES)} atoms in FBX_native.sdf; "
            f"found {mol.GetNumAtoms()}"
        )

    return {
        name: np.asarray(
            conformer.GetAtomPosition(i),
            float
        )
        for i, name in enumerate(ATOM_NAMES)
    }


# ============================================================
# RECONSTRUCT DOCKED POSE COORDINATES
# ============================================================

def pose_coordinates(serial_coords, index_map):

    coords = {}

    for index, name in enumerate(ATOM_NAMES, start=1):

        serial = index_map.get(index)

        if serial is not None and serial in serial_coords:
            coords[name] = serial_coords[serial]

    missing_heavy = [
        name for name in HEAVY_NAMES
        if name not in coords
    ]

    if missing_heavy:
        raise RuntimeError(
            "Pose missing mapped heavy atoms: "
            f"{missing_heavy}"
        )

    required = [
        "N5", "N6", "O2", "O3",
        "H16", "H17", "H18"
    ]

    missing = [
        name for name in required
        if name not in coords
    ]

    if missing:
        raise RuntimeError(
            f"Pose missing required mapped atoms: {missing}"
        )

    return coords


# ============================================================
# SYMMETRY-CORRECTED HEAVY-ATOM RMSD
# ============================================================

def symmetry_corrected_heavy_rmsd(native_mol, pose):

    # Remove hydrogens but retain the heavy-atom graph.
    native_heavy = Chem.RemoveHs(
        Chem.Mol(native_mol)
    )

    # Create a copy for the docked coordinates.
    pose_heavy = Chem.Mol(native_heavy)

    conformer = pose_heavy.GetConformer()

    # HEAVY_NAMES follows the original SDF heavy-atom order.
    for index, name in enumerate(HEAVY_NAMES):

        xyz = pose[name]

        conformer.SetAtomPosition(
            index,
            tuple(float(value) for value in xyz)
        )

    # CalcRMS considers graph-equivalent atom mappings.
    # It does NOT superimpose or fit the docked pose.
    rmsd = rdMolAlign.CalcRMS(
        pose_heavy,
        native_heavy
    )

    return float(rmsd)


# ============================================================
# INTERACTION GEOMETRY
# ============================================================

def pair_metrics(donor, acceptor, hydrogen=None):

    result = {
        "DA": dist(donor, acceptor)
    }

    if hydrogen is not None:

        result["HA"] = dist(
            hydrogen,
            acceptor
        )

        result["ANGLE"] = angle_dha(
            donor,
            hydrogen,
            acceptor
        )

        result["STRICT"] = (
            result["DA"] <= DA_CUTOFF
            and result["HA"] <= HA_CUTOFF
            and result["ANGLE"] >= ANGLE_CUTOFF
        )

    else:

        result.update({
            "HA": float("nan"),
            "ANGLE": float("nan"),
            "STRICT": False
        })

    result["DISTANCE_PASS"] = (
        result["DA"] <= DA_CUTOFF
    )

    return result


# ============================================================
# W236: TEST BOTH LIGAND OXYGENS
# ============================================================

def best_w236(pose, rec):

    ne1 = rec[("A", 236, "TRP", "NE1")]
    he1 = rec[("A", 236, "TRP", "HE1")]

    options = []

    for oxygen in ("O2", "O3"):

        metrics = pair_metrics(
            ne1,
            pose[oxygen],
            he1
        )

        options.append((oxygen, metrics))

    # Select by donor-acceptor distance only.
    # Never select based on whether the interaction passes.
    return min(
        options,
        key=lambda item: item[1]["DA"]
    )


# ============================================================
# EVALUATE ONE POSE
# ============================================================

def evaluate(label, pose, rec, vina_score=None, rmsd=None):

    # W236
    w_name, w = best_w236(pose, rec)

    # L299: ligand N5-H16 to LEU299 backbone O
    l = pair_metrics(
        pose["N5"],
        rec[("B", 299, "LEU", "O")],
        pose["H16"]
    )

    # S303 and F305: ligand N6 donor
    s_acceptor = rec[("B", 303, "SER", "OG")]
    f_acceptor = rec[("A", 305, "PHE", "O")]

    s_da = dist(
        pose["N6"],
        s_acceptor
    )

    f_da = dist(
        pose["N6"],
        f_acceptor
    )

    # Test both N6 hydrogens for both acceptors.
    s_h = {
        hydrogen: pair_metrics(
            pose["N6"],
            s_acceptor,
            pose[hydrogen]
        )
        for hydrogen in ("H17", "H18")
    }

    f_h = {
        hydrogen: pair_metrics(
            pose["N6"],
            f_acceptor,
            pose[hydrogen]
        )
        for hydrogen in ("H17", "H18")
    }

    # One-to-one assignment:
    # one hydrogen assigned to S303 and the other to F305.
    assignments = [

        (
            "S303=H17;F305=H18",
            s_h["H17"],
            f_h["H18"]
        ),

        (
            "S303=H18;F305=H17",
            s_h["H18"],
            f_h["H17"]
        )
    ]

    best_assignment = max(
        assignments,
        key=lambda item: (
            int(item[1]["STRICT"])
            + int(item[2]["STRICT"]),

            -item[1]["HA"]
            -item[2]["HA"],

            item[1]["ANGLE"]
            + item[2]["ANGLE"]
        )
    )

    # Strict geometry count.
    strict_count = (
        int(w["STRICT"])
        + int(l["STRICT"])
        + int(best_assignment[1]["STRICT"])
        + int(best_assignment[2]["STRICT"])
    )

    # Primary distance-only count.
    distance_count = (
        int(w["DISTANCE_PASS"])
        + int(l["DISTANCE_PASS"])
        + int(s_da <= DA_CUTOFF)
        + int(f_da <= DA_CUTOFF)
    )

    return {

        "pose": label,

        "vina_score_kcal_mol": vina_score,
        "heavy_atom_RMSD_A": rmsd,

        "W236_O": w_name,
        "W236_DA_A": w["DA"],
        "W236_HA_A": w["HA"],
        "W236_angle_deg": w["ANGLE"],
        "W236_DA_pass": w["DISTANCE_PASS"],
        "W236_strict_pass": w["STRICT"],

        "S303_DA_A": s_da,
        "S303_DA_pass": s_da <= DA_CUTOFF,

        "S303_H17_HA_A": s_h["H17"]["HA"],
        "S303_H17_angle_deg": s_h["H17"]["ANGLE"],
        "S303_H17_strict_pass": s_h["H17"]["STRICT"],

        "S303_H18_HA_A": s_h["H18"]["HA"],
        "S303_H18_angle_deg": s_h["H18"]["ANGLE"],
        "S303_H18_strict_pass": s_h["H18"]["STRICT"],

        "L299_DA_A": l["DA"],
        "L299_HA_A": l["HA"],
        "L299_angle_deg": l["ANGLE"],
        "L299_DA_pass": l["DISTANCE_PASS"],
        "L299_strict_pass": l["STRICT"],

        "F305_DA_A": f_da,
        "F305_DA_pass": f_da <= DA_CUTOFF,

        "F305_H17_HA_A": f_h["H17"]["HA"],
        "F305_H17_angle_deg": f_h["H17"]["ANGLE"],
        "F305_H17_strict_pass": f_h["H17"]["STRICT"],

        "F305_H18_HA_A": f_h["H18"]["HA"],
        "F305_H18_angle_deg": f_h["H18"]["ANGLE"],
        "F305_H18_strict_pass": f_h["H18"]["STRICT"],

        "N6_assignment_best_strict": best_assignment[0],

        "N6_S303_strict_pass": best_assignment[1]["STRICT"],
        "N6_F305_strict_pass": best_assignment[2]["STRICT"],

        "distance_features_4": distance_count,
        "strict_features_4": strict_count
    }

# ============================================================
# PAIRWISE POSE RMSD AND CLUSTERING
# ============================================================

CLUSTER_CUTOFF = 2.0


def make_heavy_pose_mol(native_mol, pose):

    mol = Chem.RemoveHs(Chem.Mol(native_mol))
    conf = mol.GetConformer()

    for index, name in enumerate(HEAVY_NAMES):
        xyz = pose[name]
        conf.SetAtomPosition(index, tuple(float(v) for v in xyz))

    return mol


def cluster_poses(native_mol, pose_data, cutoff=CLUSTER_CUTOFF):

    labels = list(pose_data.keys())

    molecules = {
        label: make_heavy_pose_mol(native_mol, pose_data[label])
        for label in labels
    }

    distances = []

    for i in range(1, len(labels)):
        for j in range(i):
            rmsd = rdMolAlign.CalcRMS(
                molecules[labels[i]],
                molecules[labels[j]]
            )
            distances.append(float(rmsd))

    clusters = Butina.ClusterData(
        distances,
        len(labels),
        cutoff,
        isDistData=True,
        reordering=True
    )

    assignments = {}

    for cluster_number, members in enumerate(clusters, start=1):

        cluster_id = f"C{cluster_number}"

        for member_index in members:
            assignments[labels[member_index]] = {
                "cluster_id": cluster_id,
                "cluster_size": len(members)
            }

    return clusters, assignments

# ============================================================
# RANKING
# ============================================================

def rank_values(rows, field, ascending):

    valid = [
        row for row in rows
        if row[field] is not None
    ]

    ordered = sorted(
        valid,
        key=lambda row: row[field],
        reverse=not ascending
    )

    for rank, row in enumerate(ordered, start=1):

        row[field + "_rank"] = rank


# ============================================================
# FORMATTING
# ============================================================

def fmt(value, digits=3):

    if value is None:
        return "NA"

    if isinstance(value, (float, np.floating)):

        if not np.isfinite(value):
            return "NA"

        return f"{value:.{digits}f}"

    return str(value)


# ============================================================
# MAIN
# ============================================================

def main():

    supplier = Chem.SDMolSupplier(
        str(SDF_FILE),
        removeHs=False
    )

    native_mol = supplier[0] if supplier else None

    if native_mol is None:
        raise RuntimeError(
            f"Could not read {SDF_FILE}"
        )

    native = native_coordinates(native_mol)

    index_map = read_index_map(POSE_FILE)

    models, scores = read_models_and_scores(
        POSE_FILE
    )

    rec = receptor_atoms(
        RECEPTOR_FILE
    )

    # Validate required atom indices.
    required_indices = [
        ATOM_NAMES.index(name) + 1
        for name in (
            "N5", "N6", "O2", "O3",
            "H16", "H17", "H18"
        )
    ]

    absent = [
        index for index in required_indices
        if index not in index_map
    ]

    if absent:
        raise RuntimeError(
            "Required SDF atoms absent from Meeko INDEX MAP: "
            f"{absent}"
        )

    # Native experimental reference.
    rows = [
        evaluate(
            "NATIVE",
            native,
            rec,
            vina_score=None,
            rmsd=0.0
        )
    ]

    # Evaluate all docked poses.
    pose_data = {}
    pose_rows = []

    for model_no in sorted(models):

        pose = pose_coordinates(
            models[model_no],
            index_map
        )

        pose_data[f"MODE_{model_no}"] = pose

        rmsd = symmetry_corrected_heavy_rmsd(
            native_mol,
            pose
        )

        score = scores.get(model_no)

        row = evaluate(
            f"MODE_{model_no}",
            pose,
            rec,
            vina_score=score,
            rmsd=rmsd
        )

        rows.append(row)
        pose_rows.append(row)


    # Cluster the 20 docked poses.
    clusters, assignments = cluster_poses(
        native_mol,
        pose_data,
        cutoff=CLUSTER_CUTOFF
    )

    for row in rows:

        if row["pose"] == "NATIVE":
            row["cluster_id"] = "REFERENCE"
            row["cluster_size"] = 0

        else:
            cluster_info = assignments[row["pose"]]
            row["cluster_id"] = cluster_info["cluster_id"]
            row["cluster_size"] = cluster_info["cluster_size"]

    # Cluster summary.
    print("\nPOSE CLUSTERING")
    print(f"Pairwise RMSD cutoff: {CLUSTER_CUTOFF:.1f} A")
    print(f"Number of clusters: {len(clusters)}")

    for cluster_number, members in enumerate(clusters, start=1):

        labels = list(pose_data.keys())

        member_names = [
            labels[index]
            for index in members
        ]

        cluster_rows = [
            row for row in rows
            if row["pose"] in member_names
        ]

        best_score_row = min(
            cluster_rows,
            key=lambda row: (
                row["vina_score_kcal_mol"]
                if row["vina_score_kcal_mol"] is not None
                else float("inf")
            )
        )

        best_rmsd_row = min(
            cluster_rows,
            key=lambda row: row["heavy_atom_RMSD_A"]
        )

        print(
            f"C{cluster_number}: "
            f"{len(members)} poses | "
            f"{', '.join(member_names)}"
        )

        print(
            f"   Best score: {best_score_row['pose']} "
            f"({fmt(best_score_row['vina_score_kcal_mol'])} kcal/mol)"
        )

        print(
            f"   Closest to native: {best_rmsd_row['pose']} "
            f"({fmt(best_rmsd_row['heavy_atom_RMSD_A'])} A)"
        )

    # Save detailed CSV.
    OUTPUT_CSV.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    fieldnames = list(rows[0].keys())

    fieldnames += [
        "vina_score_kcal_mol_rank",
        "heavy_atom_RMSD_A_rank"
    ]

    with open(
        OUTPUT_CSV,
        "w",
        newline="",
        encoding="utf-8"
    ) as fh:

        writer = csv.DictWriter(
            fh,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(rows)

    # --------------------------------------------------------
    # MAIN SUMMARY TABLE
    # --------------------------------------------------------

    print("\nRETIGABINE NATIVE-REDOCKING ASSESSMENT")

    print(
        "Primary interaction screen: D-A <= 3.5 A"
    )

    print(
        "Strict diagnostic: D-A <= 3.5 A, "
        "H-A <= 2.6 A, angle >= 120 deg"
    )

    print(
        "RMSD: symmetry-corrected heavy-atom RMSD; "
        "no coordinate fitting"
    )

    print(
        "S303 primary classification does not use "
        "receptor OG-HG orientation."
    )

    print(
        "\nPose       Score    RMSD    W236    S303    "
        "L299    F305  Dist  Strict"
    )

    for row in rows:

        print(
            f"{row['pose']:<9}"
            f"{fmt(row['vina_score_kcal_mol']):>8}"
            f"{fmt(row['heavy_atom_RMSD_A']):>8}"
            f"{fmt(row['W236_DA_A']):>8}"
            f"{fmt(row['S303_DA_A']):>8}"
            f"{fmt(row['L299_DA_A']):>8}"
            f"{fmt(row['F305_DA_A']):>8}"
            f"{row['distance_features_4']:>6}/4"
            f"{row['strict_features_4']:>6}/4"
        )

    # --------------------------------------------------------
    # INDIVIDUAL INTERACTION GEOMETRY
    # --------------------------------------------------------

    print("\nINDIVIDUAL FEATURE GEOMETRY")

    print(
        "Pose       W236(O/DA/HA/ang)       "
        "S303(DA; H/HA/ang)       "
        "L299(DA/HA/ang)       "
        "F305(DA; H/HA/ang)"
    )

    for row in pose_rows:

        s_h = (
            "H17"
            if row["N6_assignment_best_strict"].startswith(
                "S303=H17"
            )
            else "H18"
        )

        f_h = (
            "H18" if s_h == "H17" else "H17"
        )

        print(
            f"{row['pose']:<9} "

            f"{row['W236_O']}/"
            f"{fmt(row['W236_DA_A'])}/"
            f"{fmt(row['W236_HA_A'])}/"
            f"{fmt(row['W236_angle_deg'], 1):>5}   "

            f"{fmt(row['S303_DA_A'])}; "
            f"{s_h}/"
            f"{fmt(row[f'S303_{s_h}_HA_A'])}/"
            f"{fmt(row[f'S303_{s_h}_angle_deg'], 1):>5}   "

            f"{fmt(row['L299_DA_A'])}/"
            f"{fmt(row['L299_HA_A'])}/"
            f"{fmt(row['L299_angle_deg'], 1):>5}   "

            f"{fmt(row['F305_DA_A'])}; "
            f"{f_h}/"
            f"{fmt(row[f'F305_{f_h}_HA_A'])}/"
            f"{fmt(row[f'F305_{f_h}_angle_deg'], 1):>5}"
        )

    # --------------------------------------------------------
    # ENSEMBLE SUMMARY
    # --------------------------------------------------------

    scored = [
        row for row in pose_rows
        if row["vina_score_kcal_mol"] is not None
    ]

    if scored:

        best_score = min(
            scored,
            key=lambda row: row["vina_score_kcal_mol"]
        )

        best_rmsd = min(
            scored,
            key=lambda row: row["heavy_atom_RMSD_A"]
        )

        top_score = sorted(
            scored,
            key=lambda row: row["vina_score_kcal_mol"]
        )[:5]

        top_rmsd = sorted(
            scored,
            key=lambda row: row["heavy_atom_RMSD_A"]
        )[:5]

        print("\nENSEMBLE SUMMARY")

        print(
            f"Best Vina score: {best_score['pose']} "
            f"({best_score['vina_score_kcal_mol']:.3f} kcal/mol; "
            f"RMSD {best_score['heavy_atom_RMSD_A']:.3f} A)"
        )

        print(
            f"Lowest RMSD: {best_rmsd['pose']} "
            f"({best_rmsd['heavy_atom_RMSD_A']:.3f} A; "
            f"score {fmt(best_rmsd['vina_score_kcal_mol'])} kcal/mol)"
        )

        print(
            "Top 5 by score: "
            + ", ".join(
                f"{row['pose']} "
                f"(RMSD {row['heavy_atom_RMSD_A']:.2f} A)"
                for row in top_score
            )
        )

        print(
            "Top 5 by RMSD: "
            + ", ".join(
                f"{row['pose']} "
                f"(score {fmt(row['vina_score_kcal_mol'])})"
                for row in top_rmsd
            )
        )

        print(
            "Poses with RMSD <= 2.0 A: "
            f"{sum(row['heavy_atom_RMSD_A'] <= 2.0 for row in pose_rows)}"
            f"/{len(pose_rows)}"
        )

        print(
            "Poses with all four D-A proximity features: "
            f"{sum(row['distance_features_4'] == 4 for row in pose_rows)}"
            f"/{len(pose_rows)}"
        )

        print(
            "Poses with >=3 strict features: "
            f"{sum(row['strict_features_4'] >= 3 for row in pose_rows)}"
            f"/{len(pose_rows)}"
        )

    else:

        print(
            "\nWARNING: No Vina scores were found in the "
            "PDBQT REMARK records."
        )

        print(
            "Check that the pose file is the original "
            "Vina output."
        )

    print(
        f"\nDetailed CSV saved: {OUTPUT_CSV}"
    )

    print("\nINTERPRETATION")

    print(
        "- D-A distances are proximity measurements, "
        "not proof of hydrogen bonds."
    )

    print(
        "- Strict counts are secondary geometry diagnostics."
    )

    print(
        "- W236 uses the nearer O2/O3 by D-A distance, "
        "selected independently of pass/fail."
    )

    print(
        "- Both N6 hydrogens are tested; the one-to-one "
        "assignment is reported."
    )

    print(
        "- Vina score and RMSD are separate metrics; "
        "neither alone establishes pose validity."
    )


if __name__ == "__main__":
    main()
