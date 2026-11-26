
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score

from common import DIRS, ensure_directories, find_vina
from dock_utils import prepare_ligand_pdbqt


SITE = "pore_7CR2"
FLEX_CHAIN = "A"
FLEX_RESNUM = 236
FLEX_RESNAME = "TRP"

SEED = 1
EXHAUSTIVENESS = 8
NUM_MODES = 9
ENERGY_RANGE = 3

OUT_DIR = DIRS["docking_results"] / "test3_TRP236"
LIGAND_DIR = OUT_DIR / "ligands"
POSE_DIR = OUT_DIR / "poses"
RESULTS_FILE = DIRS["reports"] / "test3_TRP236_flexible_vs_rigid.csv"
SUMMARY_FILE = DIRS["reports"] / "test3_TRP236_summary.json"
METRICS_FILE = DIRS["reports"] / "test3_TRP236_metrics.csv"

ATOM_RE = re.compile(r"^(ATOM  |HETATM)")


def is_atom(line):
    return bool(ATOM_RE.match(line))


def pdb_element(line):
    symbol = line[76:78].strip().upper()
    if symbol:
        return symbol
    name = line[12:16].strip().upper()
    return re.sub(r"[^A-Z]", "", name)[:1]


def is_hydrogen(element):
    return element in {"H", "D"}


def pdb_heavy_atoms(path):
    records = {}
    for line in Path(path).read_text(errors="replace").splitlines():
        if not is_atom(line):
            continue
        element = pdb_element(line)
        if is_hydrogen(element):
            continue
        key = (
            line[21],
            int(line[22:26]),
            line[26],
            line[17:20].strip(),
            line[12:16].strip(),
        )
        if key in records:
            raise ValueError(f"Duplicate PDB heavy atom identity: {key}")
        records[key] = np.array([
            float(line[30:38]),
            float(line[38:46]),
            float(line[46:54]),
        ])
    return records


def pdbqt_heavy_atoms(path):
    records = {}
    for line in Path(path).read_text(errors="replace").splitlines():
        if not is_atom(line):
            continue
        atom_type = line[77:79].strip().upper()
        if atom_type in {"H", "HD", "D"}:
            continue
        key = (
            line[21],
            int(line[22:26]),
            line[26],
            line[17:20].strip(),
            line[12:16].strip(),
        )
        if key in records:
            raise ValueError(f"Duplicate PDBQT heavy atom identity: {key}")
        records[key] = {
            "coord": np.array([
                float(line[30:38]),
                float(line[38:46]),
                float(line[46:54]),
            ]),
            "type": atom_type,
        }
    return records


def strip_hydrogens(source, destination):
    lines = Path(source).read_text(errors="replace").splitlines()
    cleaned = [
        line for line in lines
        if not (is_atom(line) and is_hydrogen(pdb_element(line)))
    ]
    Path(destination).write_text("\n".join(cleaned) + "\n")


def validate_flexible_receptor(source_pdb, rigid_pdbqt, flex_pdbqt,
                               original_rigid_pdbqt):
    expected = pdb_heavy_atoms(source_pdb)
    rigid = pdbqt_heavy_atoms(rigid_pdbqt)
    flex = pdbqt_heavy_atoms(flex_pdbqt)
    original = pdbqt_heavy_atoms(original_rigid_pdbqt)

    combined = dict(rigid)
    overlap = set(combined) & set(flex)
    if overlap:
        raise RuntimeError(
            f"Atoms occur in both rigid and flexible outputs: {list(overlap)[:5]}"
        )
    combined.update(flex)

    if set(combined) != set(expected):
        missing = set(expected) - set(combined)
        extra = set(combined) - set(expected)
        raise RuntimeError(
            f"Flexible receptor atom inventory mismatch. "
            f"Missing={list(missing)[:8]}, extra={list(extra)[:8]}"
        )

    # Verify that the prepared structure matches the existing rigid receptor.
    if set(original) != set(expected):
        raise RuntimeError(
            "Existing rigid receptor heavy-atom inventory does not match "
            "the hydrogen-free receptor input. Do not run this comparison "
            "until the receptor preparations are reconciled."
        )

    max_displacement = 0.0
    for key, expected_coord in expected.items():
        coord = combined[key]["coord"]
        max_displacement = max(
            max_displacement,
            float(np.linalg.norm(coord - expected_coord))
        )

        old_coord = original[key]["coord"]
        if np.linalg.norm(coord - old_coord) > 0.02:
            raise RuntimeError(
                f"Structure mismatch versus existing rigid receptor at {key}: "
                f"{np.linalg.norm(coord - old_coord):.3f} A"
            )

    flex_keys = set(flex)
    if not flex_keys:
        raise RuntimeError("Meeko produced an empty flexible-residue file.")

    wrong_residues = [
        key for key in flex_keys
        if key[0] != FLEX_CHAIN or key[1] != FLEX_RESNUM
        or key[3] != FLEX_RESNAME
    ]
    if wrong_residues:
        raise RuntimeError(
            "Flexible PDBQT contains atoms outside chain A TRP236: "
            f"{wrong_residues[:8]}"
        )

    print("\nFlexible receptor validation passed.")
    print(f"  Input heavy atoms: {len(expected)}")
    print(f"  Rigid output heavy atoms: {len(rigid)}")
    print(f"  Flexible output heavy atoms: {len(flex)}")
    print(f"  Maximum coordinate difference from input: {max_displacement:.4f} A")
    print("  Flexible residue: chain A TRP236 only")


def prepare_flexible_receptor():
    receptor_dir = DIRS["docking_receptors"]
    box_path = receptor_dir / f"{SITE}_box.json"
    box = json.loads(box_path.read_text(encoding="utf-8"))

    hydrogenated = receptor_dir / f"{SITE}_receptor_H.pdb"
    meeko_input = receptor_dir / f"{SITE}_receptor_meeko.pdb"
    original_rigid = receptor_dir / f"{SITE}_receptor.pdbqt"

    if not original_rigid.exists():
        raise FileNotFoundError(original_rigid)
    if not hydrogenated.exists():
        raise FileNotFoundError(hydrogenated)

    # Reuse the hydrogen-free Meeko input created by the existing
    # receptor-preparation workflow. Otherwise create a separate copy.
    if not meeko_input.exists():
        meeko_input = receptor_dir / f"{SITE}_TRP236flex_input.pdb"
        strip_hydrogens(hydrogenated, meeko_input)

    # Ensure the selected flexible residue is actually present.
    source_atoms = pdb_heavy_atoms(meeko_input)
    trp_keys = [
        key for key in source_atoms
        if key[0] == FLEX_CHAIN and key[1] == FLEX_RESNUM
        and key[3] == FLEX_RESNAME
    ]
    if not trp_keys:
        raise RuntimeError(
            "TRP236 chain A was not found in the Meeko input receptor."
        )

    base = receptor_dir / f"{SITE}_TRP236flex"
    rigid_out = receptor_dir / f"{SITE}_TRP236flex_rigid.pdbqt"
    flex_out = receptor_dir / f"{SITE}_TRP236flex_flex.pdbqt"

    # Remove old outputs so a failed preparation cannot be mistaken for success.
    rigid_out.unlink(missing_ok=True)
    flex_out.unlink(missing_ok=True)

    command = [
        sys.executable, "-m", "meeko.cli.mk_prepare_receptor",
        "--read_pdb", str(meeko_input),
        "-o", str(base),
        "-p",
        "-f", f"{FLEX_CHAIN}:{FLEX_RESNUM}",
        "--box_center", *map(str, box["center"]),
        "--box_size", *map(str, box["size"]),
        "--delete_bad_res_from_box_radius", "5",
    ]

    print("Preparing flexible TRP236 receptor:")
    print(" ", " ".join(command))
    result = subprocess.run(command, capture_output=True, text=True)

    if result.returncode != 0:
        raise RuntimeError(
            "Meeko flexible receptor preparation failed:\n"
            + (result.stderr or result.stdout)[-4000:]
        )

    print(result.stdout[-2500:])

    if not rigid_out.exists() or not flex_out.exists():
        raise RuntimeError(
            "Meeko did not create both expected files:\n"
            f"  {rigid_out}\n  {flex_out}\n"
            "Check the Meeko output above."
        )

    validate_flexible_receptor(
        meeko_input, rigid_out, flex_out, original_rigid
    )

    return {
        "box": box,
        "rigid": original_rigid,
        "flex_rigid": rigid_out,
        "flex": flex_out,
    }


def build_jobs():
    bench = pd.read_csv(
        DIRS["processed"] / "kv7_benchmark_compounds.csv"
    )
    decoys = pd.read_csv(
        DIRS["processed"] / "kv7_decoys_uncapped.csv"
    )

    active = bench[bench["class"] == "opener_potent"].copy()
    active["compound_id"] = active["inchikey"]
    active["kind"] = "active"

    cluster_map = dict(zip(bench["inchikey"], bench["cluster_id"]))

    decoys["cluster_id"] = decoys["decoy_for"].map(cluster_map)
    if decoys["cluster_id"].isna().any():
        missing = decoys.loc[
            decoys["cluster_id"].isna(), "decoy_for"
        ].drop_duplicates().tolist()[:10]
        raise RuntimeError(
            f"Could not map decoys to active scaffold clusters: {missing}"
        )

    decoys["compound_id"] = decoys["decoy_id"]
    decoys["kind"] = "decoy"

    columns = [
        "compound_id", "kind", "fold", "smiles", "cluster_id"
    ]
    jobs = pd.concat(
        [active[columns], decoys[columns]],
        ignore_index=True
    )

    # This experiment is locked to development folds 3 and 4.
    jobs = jobs[jobs["fold"].isin([3, 4])].copy()
    jobs["fold"] = jobs["fold"].astype(int)

    if set(jobs["fold"].unique()) - {3, 4}:
        raise RuntimeError("Unexpected fold entered Test 3.")

    if jobs["compound_id"].duplicated().any():
        raise RuntimeError("Duplicate compound IDs in Test 3 job list.")

    print("\nTest 3 compound set:")
    print(jobs.groupby(["kind", "fold"]).size().to_string())
    print(f"Total: {len(jobs)}")
    print(f"Scaffold clusters: {jobs['cluster_id'].nunique()}")

    return jobs.reset_index(drop=True)


def run_vina_pair(vina, ligand, receptor, flex_file, box, out_path,
                  seed=SEED, exhaustiveness=EXHAUSTIVENESS):
    cx, cy, cz = box["center"]
    sx, sy, sz = box["size"]

    command = [
        str(vina),
        "--receptor", str(receptor),
        "--ligand", str(ligand),
        "--center_x", str(cx),
        "--center_y", str(cy),
        "--center_z", str(cz),
        "--size_x", str(sx),
        "--size_y", str(sy),
        "--size_z", str(sz),
        "--exhaustiveness", str(exhaustiveness),
        "--cpu", "1",
        "--seed", str(seed),
        "--num_modes", str(NUM_MODES),
        "--energy_range", str(ENERGY_RANGE),
        "--out", str(out_path),
    ]

    if flex_file is not None:
        command.extend(["--flex", str(flex_file)])

    started = time.time()
    try:
        result = subprocess.run(
            command, capture_output=True, text=True, timeout=3600
        )
    except subprocess.TimeoutExpired:
        return {
            "ok": False, "score": None, "n_poses": 0,
            "seconds": time.time() - started, "message": "timeout"
        }

    output_text = ""
    if out_path.exists():
        output_text = out_path.read_text(errors="replace")

    scores = [
        float(value) for value in re.findall(
            r"REMARK VINA RESULT:\s+(-?\d+(?:\.\d+)?)", output_text
        )
    ]

    ok = result.returncode == 0 and bool(scores)
    message = "" if ok else (
        result.stderr or result.stdout or "No Vina poses"
    )[-500:].replace("\n", " ")

    return {
        "ok": ok,
        "score": min(scores) if scores else None,
        "n_poses": len(scores),
        "seconds": round(time.time() - started, 2),
        "message": message,
    }


def stratified_limit(jobs, limit, seed):
    if limit is None or limit >= len(jobs):
        return jobs
    if limit < 2:
        raise ValueError("--limit must be at least 2.")

    rng = np.random.default_rng(seed)
    selected = []
    groups = list(jobs.groupby("kind"))

    # Allocate the requested sample proportionally, preserving both classes.
    remaining = limit
    for i, (_, part) in enumerate(groups):
        if i == len(groups) - 1:
            n = min(len(part), remaining)
        else:
            n = min(
                len(part),
                max(1, round(limit * len(part) / len(jobs))),
                remaining - (len(groups) - i - 1)
            )
        indices = rng.choice(part.index.to_numpy(), size=n, replace=False)
        selected.extend(indices.tolist())
        remaining -= n

    return jobs.loc[selected].sample(frac=1, random_state=seed).reset_index(drop=True)


def append_result(row):
    RESULTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([row]).to_csv(
        RESULTS_FILE,
        mode="a",
        header=not RESULTS_FILE.exists(),
        index=False,
    )


def analyse_results(n_boot=2000, seed=20261111):
    if not RESULTS_FILE.exists():
        raise FileNotFoundError(RESULTS_FILE)

    raw = pd.read_csv(RESULTS_FILE)
    raw = raw[raw["status"] == "ok"].copy()

    # Keep the latest successful record per compound and condition.
    raw = raw.drop_duplicates(
        ["compound_id", "condition"], keep="last"
    )

    score_table = raw.pivot(
        index=["compound_id", "kind", "fold", "cluster_id"],
        columns="condition",
        values="vina_score",
    ).reset_index()

    score_table = score_table.dropna(
        subset=["rigid", "flexible"]
    ).copy()

    if score_table.empty:
        raise RuntimeError("No compounds have successful paired docking results.")

    score_table["label"] = (score_table["kind"] == "active").astype(int)
    score_table["rigid_score"] = -score_table["rigid"]
    score_table["flexible_score"] = -score_table["flexible"]

    def metrics(frame):
        y = frame["label"].to_numpy()
        if len(np.unique(y)) != 2:
            return None
        return {
            "n": int(len(frame)),
            "actives": int(y.sum()),
            "decoys": int((1 - y).sum()),
            "rigid_auc": float(
                roc_auc_score(y, frame["rigid_score"])
            ),
            "flexible_auc": float(
                roc_auc_score(y, frame["flexible_score"])
            ),
            "delta_auc_flex_minus_rigid": float(
                roc_auc_score(y, frame["flexible_score"])
                - roc_auc_score(y, frame["rigid_score"])
            ),
            "rigid_pr_auc": float(
                average_precision_score(y, frame["rigid_score"])
            ),
            "flexible_pr_auc": float(
                average_precision_score(y, frame["flexible_score"])
            ),
        }

    rows = []
    pooled = metrics(score_table)
    rows.append({"subset": "pooled_folds_3_4", **pooled})

    for fold in [3, 4]:
        part = score_table[score_table["fold"] == fold]
        result = metrics(part)
        if result:
            rows.append({"subset": f"fold_{fold}", **result})

    # Scaffold-cluster bootstrap: resample whole clusters, not individual
    # compounds. This preserves the matched active/decoy cluster structure.
    rng = np.random.default_rng(seed)
    clusters = score_table["cluster_id"].dropna().unique().tolist()
    bootstrap_deltas = []

    if len(clusters) < 2:
        raise RuntimeError(
            "Too few scaffold clusters for cluster bootstrap."
        )

    by_cluster = {
        cluster: score_table[
            score_table["cluster_id"] == cluster
        ]
        for cluster in clusters
    }

    for _ in range(n_boot):
        sampled = rng.choice(clusters, size=len(clusters), replace=True)
        pieces = [by_cluster[c] for c in sampled]
        sample = pd.concat(pieces, ignore_index=True)
        result = metrics(sample)
        if result:
            bootstrap_deltas.append(
                result["delta_auc_flex_minus_rigid"]
            )

    if len(bootstrap_deltas) < n_boot * 0.8:
        print(
            f"WARNING: only {len(bootstrap_deltas)}/{n_boot} "
            "bootstrap samples contained both classes."
        )

    ci = np.percentile(bootstrap_deltas, [2.5, 97.5]).tolist()

    summary = {
        "experiment": "Test 3: flexible versus rigid TRP236",
        "site": SITE,
        "flexible_residue": "A:TRP236",
        "folds": [3, 4],
        "seed": SEED,
        "exhaustiveness": EXHAUSTIVENESS,
        "paired_compounds": int(len(score_table)),
        "scaffold_clusters": int(len(clusters)),
        "pooled_metrics": pooled,
        "delta_auc_cluster_bootstrap_95ci": ci,
        "bootstrap_replicates_requested": int(n_boot),
        "bootstrap_replicates_valid": int(len(bootstrap_deltas)),
        "interpretation_rule": (
            "Positive delta means flexible TRP236 improves ROC-AUC. "
            "Treat as exploratory development-fold evidence only."
        ),
    }

    pd.DataFrame(rows).to_csv(METRICS_FILE, index=False)
    SUMMARY_FILE.write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    print("\n=== TEST 3 RESULTS ===")
    print(pd.DataFrame(rows).to_string(index=False))
    print(
        "\nPaired delta AUC (flexible - rigid): "
        f"{pooled['delta_auc_flex_minus_rigid']:.4f}"
    )
    print(
        "95% scaffold-cluster bootstrap CI: "
        f"[{ci[0]:.4f}, {ci[1]:.4f}]"
    )
    print(f"\nSaved: {METRICS_FILE}")
    print(f"Saved: {SUMMARY_FILE}")


def main():
    parser = argparse.ArgumentParser(
        description="Test 3: paired rigid vs flexible TRP236 docking."
    )
    parser.add_argument(
        "--prepare-only", action="store_true",
        help="Prepare and validate the flexible receptor, then stop."
    )
    parser.add_argument(
        "--limit", type=int,
        help="Optional stratified pilot subset; omit for all folds 3 and 4."
    )
    parser.add_argument(
        "--force", action="store_true",
        help="Back up and start a fresh Test 3 results file."
    )
    parser.add_argument(
        "--analyze-only", action="store_true",
        help="Analyze existing Test 3 results without docking."
    )
    parser.add_argument(
        "--bootstrap", type=int, default=2000,
        help="Scaffold-cluster bootstrap replicates (default 2000)."
    )
    args = parser.parse_args()

    ensure_directories()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    LIGAND_DIR.mkdir(parents=True, exist_ok=True)
    POSE_DIR.mkdir(parents=True, exist_ok=True)

    if args.analyze_only:
        analyse_results(args.bootstrap)
        return

    vina = find_vina()
    if vina is None:
        raise SystemExit("Vina executable not found.")

    receptors = prepare_flexible_receptor()
    if args.prepare_only:
        print("\nPreparation complete. No docking was run.")
        return

    jobs = stratified_limit(
        build_jobs(), args.limit, SEED
    )

    if args.force and RESULTS_FILE.exists():
        backup = RESULTS_FILE.with_suffix(".csv.bak")
        shutil.copyfile(RESULTS_FILE, backup)
        RESULTS_FILE.unlink()
        print(f"Fresh run. Previous results backed up to {backup}")

    done = set()
    if RESULTS_FILE.exists():
        previous = pd.read_csv(RESULTS_FILE)
        done = set(
            zip(previous["compound_id"], previous["condition"])
        )

    print(f"\nCompounds selected: {len(jobs)}")
    print(f"Docking conditions: rigid and flexible")
    print(f"Jobs already completed: {len(done)}")
    print(f"New docking jobs: {2 * len(jobs) - len(done)}")
    print(f"Vina: {vina}")
    print(
        f"Settings: seed={SEED}, exhaustiveness={EXHAUSTIVENESS}, "
        f"modes={NUM_MODES}, CPU=1"
    )

    started = time.time()
    finished = 0

    for job in jobs.itertuples(index=False):
        ligand_file = LIGAND_DIR / f"{job.compound_id}.pdbqt"

        if not ligand_file.exists():
            ok, message = prepare_ligand_pdbqt(
                job.smiles, ligand_file, seed=SEED
            )
            if not ok:
                print(f"PREP FAILED {job.compound_id}: {message}")
                continue

        base = {
            "compound_id": job.compound_id,
            "kind": job.kind,
            "fold": int(job.fold),
            "cluster_id": job.cluster_id,
            "seed": SEED,
            "exhaustiveness": EXHAUSTIVENESS,
        }

        conditions = [
            ("rigid", receptors["rigid"], None),
            ("flexible", receptors["flex_rigid"], receptors["flex"]),
        ]

        for condition, receptor, flex_file in conditions:
            if (job.compound_id, condition) in done:
                continue

            out_path = (
                POSE_DIR / f"{job.compound_id}_{condition}.pdbqt"
            )

            result = run_vina_pair(
                vina, ligand_file, receptor, flex_file,
                receptors["box"], out_path
            )

            row = {
                **base,
                "condition": condition,
                "vina_score": result["score"],
                "n_poses": result["n_poses"],
                "seconds": result["seconds"],
                "status": "ok" if result["ok"] else (
                    f"failed: {result['message']}"
                ),
            }
            append_result(row)

            if result["ok"]:
                done.add((job.compound_id, condition))

            finished += 1
            if finished % 10 == 0:
                elapsed = (time.time() - started) / 60
                print(
                    f"  {finished} new jobs completed; "
                    f"{elapsed:.1f} min elapsed"
                )

    print("\nDocking stage finished.")
    print(f"Results: {RESULTS_FILE}")
    analyse_results(args.bootstrap)


if __name__ == "__main__":
    main()
