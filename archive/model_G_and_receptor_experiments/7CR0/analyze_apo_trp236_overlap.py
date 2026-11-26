
from pathlib import Path
from itertools import permutations
import json

import numpy as np
import pandas as pd
from Bio.PDB import MMCIFParser
from Bio.SVDSuperimposer import SVDSuperimposer
from rdkit import Chem
from scipy.spatial.distance import cdist
from sklearn.metrics import roc_auc_score


# ------------------------------------------------------------
# Fixed, predeclared experiment settings
# ------------------------------------------------------------

FOLDS = [3, 4]
TOLERANCE_A = 0.4
N_PERM = 5000
N_BOOT = 2000
SEED = 236

ROOT = Path("../Validation Scripts/scripts")
APO_CIF = ROOT / "data/raw/pdb/7CR0.cif"
BOUND_CIF = ROOT / "data/raw/pdb/7CR2.cif"

POSE_DIR = ROOT / "docking/results/pore_7CR2/poses"
POSE_TABLE = ROOT / "reports/pose_analysis_pore_7CR2_compounds.csv"

BENCH_FILE = ROOT / "data/processed/kv7_benchmark_compounds.csv"
DECOY_FILE = ROOT / "data/processed/kv7_decoys_uncapped.csv"

OUT_CSV = ROOT / "reports/apo_TRP236_overlap_pore_7CR2_compounds.csv"
OUT_JSON = ROOT / "reports/apo_TRP236_overlap_pore_7CR2_summary.json"

TRP_SIDECHAIN = [
    "CB", "CG", "CD1", "CD2", "NE1",
    "CE2", "CE3", "CZ2", "CZ3", "CH2"
]

PERIODIC = Chem.GetPeriodicTable()


# ------------------------------------------------------------
# Coordinate alignment: same whole-tetramer method as the
# existing align_7CR0_tetramer.py script.
# ------------------------------------------------------------

def get_ca(chain):
    return {
        residue.id: residue["CA"]
        for residue in chain
        if residue.id[0] == " " and "CA" in residue
    }


def align_apo_to_bound():
    parser = MMCIFParser(QUIET=True)

    apo = parser.get_structure("7CR0", str(APO_CIF))[0]
    bound = parser.get_structure("7CR2", str(BOUND_CIF))[0]

    chain_names = ["A", "B", "C", "D"]
    best = None

    for perm in permutations(chain_names):
        fixed = []
        moving = []

        for chain2, chain0 in zip(chain_names, perm):
            ca2 = get_ca(bound[chain2])
            ca0 = get_ca(apo[chain0])

            common = sorted(set(ca2) & set(ca0))

            for residue in common:
                fixed.append(ca2[residue].coord)
                moving.append(ca0[residue].coord)

        sup = SVDSuperimposer()
        sup.set(np.asarray(fixed), np.asarray(moving))
        sup.run()

        rmsd = sup.get_rms()

        if best is None or rmsd < best[0]:
            best = (rmsd, perm, sup.get_rotran())

    rmsd, perm, (rotation, translation) = best

    print("Tetramer alignment:")
    print("  7CR2 A,B,C,D -> 7CR0", perm)
    print(f"  Whole-tetramer RMSD: {rmsd:.3f} A")

    # 7CR2 chain A corresponds to perm[0] in 7CR0.
    apo_chain = apo[perm[0]]

    trp = [
        residue for residue in apo_chain
        if residue.id[0] == " "
        and residue.id[1] == 236
        and residue.resname == "TRP"
    ]

    if len(trp) != 1:
        raise RuntimeError(
            f"Expected one TRP236 in 7CR0 chain {perm[0]}, "
            f"found {len(trp)}"
        )

    residue = trp[0]
    coords = []
    elements = []

    for atom_name in TRP_SIDECHAIN:
        if atom_name not in residue:
            raise RuntimeError(f"Missing TRP236 atom: {atom_name}")

        atom = residue[atom_name]
        element = atom.element.strip().upper()

        if element == "H":
            continue

        # Exact row-vector convention used in the alignment script.
        xyz = atom.coord @ rotation + translation

        coords.append(xyz)
        elements.append(element)

    print(f"  Apo TRP236 side-chain heavy atoms: {len(coords)}")

    return np.asarray(coords), elements


# ------------------------------------------------------------
# PDBQT parsing: first MODEL is the best-ranked pose.
# Retain ligand heavy-atom coordinates and elements.
# ------------------------------------------------------------

def pdbqt_element(atom_type, atom_name=None):
    # Exclude Meeko-generated nonphysical closure/helper atoms.
    if atom_type in ("CG0", "G0"):
        return None

    # Standard hydrogen types
    if atom_type in ("H", "HD"):
        return None

    # Standard AutoDock types
    standard = {
        "A": "C",
        "C": "C",
        "N": "N",
        "NA": "N",
        "NS": "N",
        "O": "O",
        "OA": "O",
        "OS": "O",
        "S": "S",
        "SA": "S",
        "P": "P",
        "F": "F",
        "I": "I",
        "CL": "CL",
        "BR": "BR",
    }

    if atom_type in standard:
        return standard[atom_type]

    # Fallback: infer the element from the PDBQT atom-name field.
    if atom_name is not None:
        name = "".join(
            ch for ch in atom_name.strip().upper()
            if ch.isalpha()
        )

        if name.startswith("CL"):
            return "CL"

        if name.startswith("BR"):
            return "BR"

        if name:
            first = name[0]

            if first in ("C", "N", "O", "S", "P", "F", "I"):
                return first

    raise ValueError(
        f"Cannot identify element: atom_type={atom_type!r}, "
        f"atom_name={atom_name!r}"
    )


def parse_first_pose(path):
    coords = []
    elements = []
    in_model = False
    saw_model = False

    with path.open(errors="replace") as handle:
        for line in handle:
            if line.startswith("MODEL"):
                if saw_model:
                    break
                saw_model = True
                in_model = True
                continue

            if line.startswith("ENDMDL"):
                if in_model:
                    break

            if not line.startswith(("ATOM", "HETATM")):
                continue

            if saw_model and not in_model:
                continue

            fields = line.split()

            if len(fields) < 2:
            	raise RuntimeError(f"Malformed PDBQT atom record: {line!r}")

            try:
                atom_name = line[12:16].strip()
                element = pdbqt_element(fields[-1], atom_name)
            except ValueError as exc:
                raise ValueError(
                    f"{exc}\n"
                    f"File: {path}\n"
                    f"Full atom record: {line.rstrip()!r}\n"
                    f"Split fields: {fields!r}\n"
                    f"Fixed-column atom type [77:79]: {line[77:79]!r}"
                ) from exc

            if element is None:
                continue

            coords.append([
                float(line[30:38]),
                float(line[38:46]),
                float(line[46:54])
            ])
            elements.append(element)

    if not coords:
        raise RuntimeError(f"No ligand heavy atoms found in {path}")

    return np.asarray(coords), elements


# ------------------------------------------------------------
# Predeclared overlap descriptor:
#
# sum(max(0, r_ligand + r_TRP - distance - 0.4))
#
# Larger values indicate more steric overlap with the apo
# TRP236 rotamer.
# ------------------------------------------------------------

def vdw_radius(element):
    atomic_number = PERIODIC.GetAtomicNumber(element.capitalize())

    if atomic_number <= 0:
        raise ValueError(f"Unknown element: {element}")

    return float(PERIODIC.GetRvdw(atomic_number))


def overlap_descriptor(lig_xyz, lig_elements, trp_xyz, trp_elements):
    distances = cdist(lig_xyz, trp_xyz)

    lig_radii = np.asarray([vdw_radius(e) for e in lig_elements])
    trp_radii = np.asarray([vdw_radius(e) for e in trp_elements])

    required = lig_radii[:, None] + trp_radii[None, :]

    overlaps = np.maximum(
        0.0,
        required - distances - TOLERANCE_A
    )

    return {
        "apo_trp236_overlap": float(overlaps.sum()),
        "apo_trp236_clash_pairs": int((overlaps > 0).sum()),
        "apo_trp236_min_distance_A": float(distances.min())
    }


# ------------------------------------------------------------
# Build compound -> scaffold cluster mapping.
# Each decoy inherits its matched active's cluster.
# ------------------------------------------------------------

def build_cluster_map():
    bench = pd.read_csv(BENCH_FILE)
    decoys = pd.read_csv(DECOY_FILE)

    active_map = bench[
        ["inchikey", "cluster_id"]
    ].rename(columns={"inchikey": "compound_id"})

    decoy_map = decoys.merge(
        bench[["inchikey", "cluster_id"]],
        left_on="decoy_for",
        right_on="inchikey",
        how="left",
        validate="many_to_one"
    )

    decoy_map = decoy_map[
        ["decoy_id", "cluster_id"]
    ].rename(columns={"decoy_id": "compound_id"})

    mapping = pd.concat(
        [active_map, decoy_map],
        ignore_index=True
    )

    return mapping.drop_duplicates("compound_id")


# ------------------------------------------------------------
# Statistical helpers
# ------------------------------------------------------------

def auc(y, score):
    if len(np.unique(y)) != 2:
        return np.nan
    return float(roc_auc_score(y, score))


def cluster_statistics(df):
    # Higher -overlap means more active-like.
    y = (df["group"] == "active").astype(int).to_numpy()
    score = -df["apo_trp236_overlap"].to_numpy()

    observed = auc(y, score)

    clusters = sorted(df["cluster_id"].unique())
    rng = np.random.default_rng(SEED)

    # Two-sided permutation test:
    # shuffle labels within clusters, preserving each
    # cluster's number of actives and decoys.
    cluster_indices = [
        np.flatnonzero(df["cluster_id"].to_numpy() == c)
        for c in clusters
    ]

    null = []

    for _ in range(N_PERM):
        yp = y.copy()

        for idx in cluster_indices:
            yp[idx] = rng.permutation(yp[idx])

        value = auc(yp, score)

        if np.isfinite(value):
            null.append(value)

    null = np.asarray(null)

    p_two_sided = (
        1 + np.sum(np.abs(null - 0.5) >= abs(observed - 0.5))
    ) / (len(null) + 1)

    # Cluster bootstrap: sample entire scaffold clusters,
    # not individual compounds.
    by_cluster = {
        c: df[df["cluster_id"] == c]
        for c in clusters
    }

    boot = []

    for _ in range(N_BOOT):
        sampled = rng.choice(clusters, size=len(clusters), replace=True)

        pieces = [by_cluster[c] for c in sampled]
        sample = pd.concat(pieces, ignore_index=True)

        value = auc(
            (sample["group"] == "active").astype(int).to_numpy(),
            -sample["apo_trp236_overlap"].to_numpy()
        )

        if np.isfinite(value):
            boot.append(value)

    boot = np.asarray(boot)

    return {
        "auc_active_vs_decoy": observed,
        "auc_interpretation": (
            "Higher means actives tend to have less apo-TRP236 overlap."
        ),
        "two_sided_cluster_permutation_p": float(p_two_sided),
        "cluster_bootstrap_ci95": [
            float(np.percentile(boot, 2.5)),
            float(np.percentile(boot, 97.5))
        ],
        "n_clusters": len(clusters),
        "n_permutations": len(null),
        "n_bootstrap_valid": len(boot)
    }


# ------------------------------------------------------------
# Main
# ------------------------------------------------------------

def main():
    for path in [
        APO_CIF, BOUND_CIF, POSE_TABLE,
        BENCH_FILE, DECOY_FILE
    ]:
        if not path.exists():
            raise FileNotFoundError(path)

    trp_xyz, trp_elements = align_apo_to_bound()

    pose_table = pd.read_csv(POSE_TABLE)

    required = {"compound_id", "group", "fold", "status"}
    missing_columns = required - set(pose_table.columns)

    if missing_columns:
        raise RuntimeError(f"Missing pose-table columns: {missing_columns}")

    # Use only the pre-existing successful development-fold poses.
    df = pose_table[
        pose_table["fold"].isin(FOLDS)
        & pose_table["group"].isin(["active", "decoy"])
        & (pose_table["status"] == "ok")
    ].copy()

    cluster_map = build_cluster_map()

    # Remove any cluster_id inherited from the pose-analysis CSV.
    # Use only the explicit benchmark-derived cluster mapping.
    df = df.drop(columns=["cluster_id"], errors="ignore")

    df = df.merge(
        cluster_map,
        on="compound_id",
        how="left",
        validate="one_to_one"
    )

    if df["cluster_id"].isna().any():
        missing = df.loc[
            df["cluster_id"].isna(), "compound_id"
        ].head(10).tolist()

        raise RuntimeError(
            f"Missing scaffold cluster mapping. Examples: {missing}"
        )

    if df["compound_id"].duplicated().any():
        raise RuntimeError("Duplicate compound IDs in selected pose table.")

    print("\nSelected compounds:")
    print(df.groupby(["group", "fold"]).size().to_string())

    print(f"\nTotal primary compounds: {len(df)}")

    results = []

    missing_poses = []

    for i, row in enumerate(df.itertuples(index=False), start=1):
        pose_path = POSE_DIR / f"{row.compound_id}.pdbqt"

        if not pose_path.exists():
            missing_poses.append(row.compound_id)
            continue

        lig_xyz, lig_elements = parse_first_pose(pose_path)

        features = overlap_descriptor(
            lig_xyz,
            lig_elements,
            trp_xyz,
            trp_elements
        )

        results.append({
            "compound_id": row.compound_id,
            "group": row.group,
            "fold": int(row.fold),
            "cluster_id": row.cluster_id,
            **features
        })

        if i % 100 == 0:
            print(f"Processed {i}/{len(df)} compounds")

    if missing_poses:
        raise RuntimeError(
            f"{len(missing_poses)} pose files missing. "
            f"Examples: {missing_poses[:10]}"
        )

    out = pd.DataFrame(results)

    if len(out) != len(df):
        raise RuntimeError("Output row count does not match input compound count.")

    out.to_csv(OUT_CSV, index=False)

    stats = cluster_statistics(out)

    summary = {
        "experiment": "Apo TRP236 steric overlap against existing 7CR2 poses",
        "folds": FOLDS,
        "descriptor": (
            "Sum over ligand/TRP236 heavy-atom pairs of "
            "max(0, r_vdw_ligand + r_vdw_TRP236 - distance - 0.4 A)"
        ),
        "tolerance_A": TOLERANCE_A,
        "pose_selection": "First-ranked pose in each existing Vina PDBQT file",
        "apo_structure": "7CR0",
        "reference_frame": "7CR2 whole-tetramer alignment",
        "n_compounds": len(out),
        "n_actives": int((out["group"] == "active").sum()),
        "n_decoys": int((out["group"] == "decoy").sum()),
        "mean_overlap_active": float(
            out.loc[out.group == "active", "apo_trp236_overlap"].mean()
        ),
        "mean_overlap_decoy": float(
            out.loc[out.group == "decoy", "apo_trp236_overlap"].mean()
        ),
        **stats
    }

    OUT_JSON.write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8"
    )

    print("\n=== APO TRP236 OVERLAP RESULTS ===")
    print(f"Compounds: {len(out)}")
    print(f"Actives: {summary['n_actives']}")
    print(f"Decoys: {summary['n_decoys']}")
    print(f"Scaffold clusters: {stats['n_clusters']}")
    print(
        f"Mean overlap: active {summary['mean_overlap_active']:.3f}; "
        f"decoy {summary['mean_overlap_decoy']:.3f}"
    )
    print(f"AUC (active vs decoy): {stats['auc_active_vs_decoy']:.4f}")
    print(
        "95% scaffold-cluster bootstrap CI: "
        f"{stats['cluster_bootstrap_ci95']}"
    )
    print(
        "Two-sided scaffold-stratified permutation p: "
        f"{stats['two_sided_cluster_permutation_p']:.6g}"
    )

    print("\nSaved:")
    print(OUT_CSV)
    print(OUT_JSON)


if __name__ == "__main__":
    main()
