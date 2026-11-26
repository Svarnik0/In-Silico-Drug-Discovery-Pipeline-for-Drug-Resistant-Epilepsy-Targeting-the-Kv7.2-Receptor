
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd

from rdkit import Chem
from rdkit.Chem import ChemicalFeatures
from rdkit import RDConfig

from meeko import PDBQTMolecule, RDKitMolCreate


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

POSE_DIR = ROOT / "docking" / "results" / "pore_7CR2" / "poses"
RECEPTOR = ROOT / "docking" / "receptors" / "pore_7CR2_receptor_H.pdb"

SCORES_CSV = ROOT / "docking" / "results" / "pore_7CR2_scores_backup.csv"

OUT_DIR = ROOT / "reports"
OUT_DIR.mkdir(parents=True, exist_ok=True)

POSE_OUT = OUT_DIR / "pore_7CR2_hbond_poses_all.csv"
COMPOUND_OUT = OUT_DIR / "pore_7CR2_hbond_compounds_all.csv"
FAILURE_OUT = OUT_DIR / "pore_7CR2_hbond_failures.csv"
UNMATCHED_OUT = OUT_DIR / "pore_7CR2_hbond_unmatched.csv"

# SER B303 geometry criteria
MIN_HBOND_DISTANCE = 2.7
MAX_HBOND_DISTANCE = 3.5
MIN_HBOND_ANGLE = 120.0

# Atom search settings
SER_CHAIN = "B"
SER_RESIDUE = "303"
SER_NAME = "SER"

# Vina output directory can contain individual poses or multi-model files.
PDBQT_PATTERN = "*.pdbqt"


# ============================================================
# RDKit FEATURES
# ============================================================

FEATURE_FILE = str(
    Path(RDConfig.RDDataDir) / "BaseFeatures.fdef"
)

FEATURE_FACTORY = ChemicalFeatures.BuildFeatureFactory(
    FEATURE_FILE
)


# ============================================================
# GEOMETRY
# ============================================================

def distance(a, b):
    return float(np.linalg.norm(np.array(a) - np.array(b)))


def angle_degrees(a, vertex, c):
    """
    Calculate angle A-B-C, with B as the vertex.
    """
    a = np.asarray(a, dtype=float)
    vertex = np.asarray(vertex, dtype=float)
    c = np.asarray(c, dtype=float)

    v1 = a - vertex
    v2 = c - vertex

    denom = np.linalg.norm(v1) * np.linalg.norm(v2)

    if denom == 0:
        return np.nan

    cosine = np.dot(v1, v2) / denom
    cosine = np.clip(cosine, -1.0, 1.0)

    return float(np.degrees(np.arccos(cosine)))


# ============================================================
# RECEPTOR SER B303
# ============================================================

def read_receptor_serine(path):
    """
    Read SER B303 OG and its bonded hydrogen HG.

    Uses PDB coordinates directly. Requires exactly one OG
    and one HG within 1.4 A of OG.
    """

    atoms = []

    with open(path, "r") as handle:
        for line in handle:
            if not line.startswith(("ATOM  ", "HETATM")):
                continue

            atom_name = line[12:16].strip()
            residue = line[17:20].strip()
            chain = line[21].strip()
            resi = line[22:26].strip()

            if (
                residue == SER_NAME
                and chain == SER_CHAIN
                and resi == SER_RESIDUE
            ):
                try:
                    xyz = np.array([
                        float(line[30:38]),
                        float(line[38:46]),
                        float(line[46:54])
                    ])
                except ValueError:
                    continue

                element = line[76:78].strip().upper()

                atoms.append({
                    "name": atom_name,
                    "element": element,
                    "xyz": xyz
                })

    og_atoms = [a for a in atoms if a["name"] == "OG"]

    if len(og_atoms) != 1:
        raise RuntimeError(
            f"Expected one SER B303 OG, found {len(og_atoms)}"
        )

    og = og_atoms[0]["xyz"]

    hg_atoms = [
        a for a in atoms
        if a["element"] == "H"
        and distance(a["xyz"], og) < 1.4
    ]

    if len(hg_atoms) != 1:
        raise RuntimeError(
            f"Expected one hydrogen near SER B303 OG, "
            f"found {len(hg_atoms)}"
        )

    return og, hg_atoms[0]["xyz"]


# ============================================================
# LIGAND ACCEPTORS
# ============================================================

def get_acceptor_indices(mol):
    """
    Use RDKit BaseFeatures to identify hydrogen-bond acceptors.
    Returns heavy-atom indices only.
    """

    features = FEATURE_FACTORY.GetFeaturesForMol(mol)

    indices = set()

    for feature in features:
        if feature.GetFamily() == "Acceptor":
            indices.update(feature.GetAtomIds())

    result = []

    for idx in sorted(indices):
        atom = mol.GetAtomWithIdx(idx)

        if atom.GetAtomicNum() in (7, 8, 16):
            result.append(idx)

    return result


# ============================================================
# VINA SCORE PARSING
# ============================================================

def parse_vina_scores(path):
    """
    Parse REMARK VINA RESULT lines in order.

    One score is expected for each MODEL. If there are fewer
    score records than converted poses, missing values are NaN.
    """

    scores = []

    with open(path, "r", errors="replace") as handle:
        for line in handle:
            if "REMARK VINA RESULT:" in line:
                match = re.search(
                    r"REMARK VINA RESULT:\s*(-?\d+(?:\.\d+)?)",
                    line
                )

                if match:
                    scores.append(float(match.group(1)))

    return scores


# ============================================================
# COMPOUND ID
# ============================================================

def compound_id_from_filename(path):
    """
    Remove seed suffixes but preserve compound IDs.

    Examples:
      ABCDEF-UHFFFAOYSA-N_seed1.pdbqt
      ABCDEF-UHFFFAOYSA-N.pdbqt
      DECOY00123_seed2.pdbqt
    """

    name = path.stem

    name = re.sub(
        r"[_-]seed\d+$",
        "",
        name,
        flags=re.IGNORECASE
    )

    return name


# ============================================================
# POSE CONVERSION
# ============================================================
def convert_all_poses(path):
    """
    Read all poses from one PDBQT file.

    Meeko returns one RDKit molecule per ligand, with one
    conformer per Vina pose. Flatten those conformers so
    each pose can be analyzed separately.
    """

    pdbqt_mol = PDBQTMolecule.from_file(
        str(path),
        name=path.stem,
        poses_to_read=-1
    )

    molecules = RDKitMolCreate.from_pdbqt_mol(
        pdbqt_mol,
        only_cluster_leads=False,
        keep_flexres=False,
        only_hs_with_coords=False
    )

    if molecules is None:
        return []

    pose_entries = []

    for mol in molecules:
        if mol is None:
            continue

        for conformer in mol.GetConformers():
            pose_entries.append(
                (mol, conformer.GetId())
            )

    return pose_entries

# ============================================================
# ANALYZE ONE POSE
# ============================================================

def analyze_pose(
            mol, og, hg, compound_id, filename,
            pose_index, vina_score, conformer_id
    ):

    if mol is None:
        raise RuntimeError("RDKit molecule is None")

    conf = mol.GetConformer(conformer_id)

    acceptors = get_acceptor_indices(mol)

    candidates = []

    for idx in acceptors:
        atom = mol.GetAtomWithIdx(idx)

        if atom.GetAtomicNum() not in (7, 8, 16):
            continue

        acceptor_xyz = np.array(
            conf.GetAtomPosition(idx),
            dtype=float
        )

        da = distance(og, acceptor_xyz)

        # Angle is OG-HG...acceptor, with HG as vertex.
        angle = angle_degrees(og, hg, acceptor_xyz)

        qualifies = (
            MIN_HBOND_DISTANCE <= da <= MAX_HBOND_DISTANCE
            and angle >= MIN_HBOND_ANGLE
        )

        candidates.append({
            "acceptor_index": idx,
            "acceptor_element": atom.GetSymbol(),
            "acceptor_atom_name": atom.GetProp("_TriposAtomName")
                if atom.HasProp("_TriposAtomName")
                else str(idx),
            "distance_A": da,
            "angle_deg": angle,
            "qualifies": qualifies
        })

    # Best qualifying acceptor:
    qualifying = [
        x for x in candidates if x["qualifies"]
    ]

    best_qualifying = (
        min(qualifying, key=lambda x: x["distance_A"])
        if qualifying else None
    )

    # Also preserve closest acceptor, even if it fails geometry.
    closest = (
        min(candidates, key=lambda x: x["distance_A"])
        if candidates else None
    )

    return {
        "compound_id": compound_id,
        "pose_file": filename,
        "pose_index": pose_index,
        "vina_score": vina_score,

        "has_SER_B303_hbond": int(best_qualifying is not None),

        "n_acceptors": len(acceptors),
        "n_qualifying_acceptors": len(qualifying),

        "best_qualifying_acceptor_index": (
            best_qualifying["acceptor_index"]
            if best_qualifying else np.nan
        ),

        "best_qualifying_acceptor_element": (
            best_qualifying["acceptor_element"]
            if best_qualifying else None
        ),

        "best_qualifying_distance_A": (
            best_qualifying["distance_A"]
            if best_qualifying else np.nan
        ),

        "best_qualifying_angle_deg": (
            best_qualifying["angle_deg"]
            if best_qualifying else np.nan
        ),

        "closest_acceptor_index": (
            closest["acceptor_index"]
            if closest else np.nan
        ),

        "closest_acceptor_distance_A": (
            closest["distance_A"]
            if closest else np.nan
        ),

        "closest_acceptor_angle_deg": (
            closest["angle_deg"]
            if closest else np.nan
        )
    }


# ============================================================
# MAIN
# ============================================================

def main():

    if not POSE_DIR.exists():
        raise FileNotFoundError(POSE_DIR)

    if not RECEPTOR.exists():
        raise FileNotFoundError(RECEPTOR)

    if not SCORES_CSV.exists():
        raise FileNotFoundError(SCORES_CSV)

    og, hg = read_receptor_serine(RECEPTOR)

    print("SER B303 coordinates loaded.")
    print("OG:", og)
    print("HG:", hg)

    pose_files = sorted(POSE_DIR.glob(PDBQT_PATTERN))

    print("PDBQT files found:", len(pose_files))

    pose_rows = []
    failures = []

    for i, path in enumerate(pose_files, start=1):

        compound_id = compound_id_from_filename(path)

        try:
            pose_entries = convert_all_poses(path)
            scores = parse_vina_scores(path)

            if not pose_entries:
                raise RuntimeError("No poses converted")

            if len(scores) != len(pose_entries):
                print(
                    f"WARNING {path.name}: "
                    f"{len(pose_entries)} converted poses, "
                    f"{len(scores)} Vina score records"
                )

            for pose_index, (mol, conformer_id) in enumerate(
                    pose_entries, start=1
            ):
                vina_score = (
                    scores[pose_index - 1]
                    if pose_index <= len(scores)
                    else np.nan
                )

                row = analyze_pose(
                    mol=mol,
                    og=og,
                    hg=hg,
                    compound_id=compound_id,
                    filename=path.name,
                    pose_index=pose_index,
                    vina_score=vina_score,
                    conformer_id=conformer_id
                )

                pose_rows.append(row)

        except Exception as exc:
            failures.append({
                "compound_id": compound_id,
                "pose_file": path.name,
                "error": repr(exc)
            })

            if len(failures) <= 10:
                print(
                    f"\nFAILED: {path.name}\n"
                    f"ERROR: {type(exc).__name__}: {exc}\n"
                )

        if i % 100 == 0:
            print(f"Processed {i}/{len(pose_files)} files")

    poses = pd.DataFrame(pose_rows)
    failure_df = pd.DataFrame(failures)

    if poses.empty:
        raise RuntimeError("No poses were successfully analyzed")

    # --------------------------------------------------------
    # Save per-pose report
    # --------------------------------------------------------

    poses.to_csv(POSE_OUT, index=False)

    # --------------------------------------------------------
    # Compound-level summary
    # --------------------------------------------------------

    def summarize(group):

        qualifying = group[group.has_SER_B303_hbond == 1]

        best = (
            qualifying.sort_values(
                ["best_qualifying_distance_A", "vina_score"],
                ascending=[True, True],
                na_position="last"
            ).iloc[0]
            if len(qualifying) else None
        )

        scores = group["vina_score"].dropna()

        return pd.Series({
            "n_poses": len(group),
            "n_hbond_poses": int(group.has_SER_B303_hbond.sum()),
            "hbond_pose_fraction": float(
                group.has_SER_B303_hbond.mean()
            ),
            "best_vina_score": (
                float(scores.min()) if len(scores) else np.nan
            ),
            "best_hbond_distance_A": (
                best.best_qualifying_distance_A
                if best is not None else np.nan
            ),
            "best_hbond_angle_deg": (
                best.best_qualifying_angle_deg
                if best is not None else np.nan
            ),
            "best_hbond_pose_index": (
                int(best.pose_index)
                if best is not None else np.nan
            ),
            "best_hbond_vina_score": (
                best.vina_score
                if best is not None else np.nan
            )
        })

    compounds = (
        poses.groupby("compound_id")
        .apply(summarize, include_groups=False)
        .reset_index()
    )

    # --------------------------------------------------------
    # Join authoritative benchmark labels
    # --------------------------------------------------------

    scores = pd.read_csv(SCORES_CSV)

    required = {"compound_id", "kind", "fold", "status"}

    missing_columns = required - set(scores.columns)

    if missing_columns:
        raise RuntimeError(
            f"Benchmark CSV missing columns: {missing_columns}"
        )

    # Only successful benchmark docking compounds.
    scores = scores[scores.status == "ok"].copy()

    # Ensure benchmark has one row per compound.
    if scores.compound_id.duplicated().any():
        raise RuntimeError(
            "Duplicate compound IDs in benchmark score file"
        )

    compounds = compounds.merge(
        scores[["compound_id", "kind", "fold"]],
        on="compound_id",
        how="left",
        indicator=True
    )

    unmatched = compounds[
        compounds["_merge"] != "both"
    ].copy()

    matched = compounds[
        compounds["_merge"] == "both"
    ].copy()

    unmatched.to_csv(UNMATCHED_OUT, index=False)

    matched = matched.drop(columns=["_merge"])
    matched.to_csv(COMPOUND_OUT, index=False)

    failure_df.to_csv(FAILURE_OUT, index=False)

    # --------------------------------------------------------
    # Summary
    # --------------------------------------------------------

    print("\nMULTI-POSE SER B303 ANALYSIS")
    print("--------------------------------")
    print("Files:", len(pose_files))
    print("Successfully analyzed poses:", len(poses))
    print("Compounds with analyzed poses:", len(compounds))
    print("Matched benchmark compounds:", len(matched))
    print("Unmatched compounds:", len(unmatched))
    print("Failed files:", len(failure_df))

    print("\nBy benchmark class:")

    print(
        matched[
            matched.kind.isin(["active", "decoy"])
        ].groupby("kind").agg(
            compounds=("compound_id", "nunique"),
            compounds_with_hbond=(
                "n_hbond_poses",
                lambda x: int((x > 0).sum())
            ),
            mean_pose_fraction=(
                "hbond_pose_fraction",
                "mean"
            )
        ).to_string()
    )

    print("\nBy fold and class:")

    print(
        matched[
            matched.kind.isin(["active", "decoy"])
        ].groupby(["fold", "kind"]).agg(
            compounds=("compound_id", "nunique"),
            compounds_with_hbond=(
                "n_hbond_poses",
                lambda x: int((x > 0).sum())
            ),
            mean_pose_fraction=(
                "hbond_pose_fraction",
                "mean"
            )
        ).to_string()
    )

    print("\nOutput files:")
    print(POSE_OUT)
    print(COMPOUND_OUT)
    print(FAILURE_OUT)
    print(UNMATCHED_OUT)


if __name__ == "__main__":
    main()
