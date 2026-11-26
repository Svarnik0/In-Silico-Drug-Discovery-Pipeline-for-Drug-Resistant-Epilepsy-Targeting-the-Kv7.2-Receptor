
from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pandas as pd
from rdkit import Chem

from common import DIRS, find_vina
from dock_utils import (
    build_reference_mol,
    load_box,
    parse_vina_scores,
    pose_rmsds,
    prepare_ligand_pdbqt,
    receptor_pdbqt,
)

SITES = ["pore_7CR0", "pore_7CR0_rotamer"]
AFFINITY = re.compile(
    r"Estimated Free Energy of Binding\s*:\s*(-?\d+\.\d+)"
)

SEEDS = [1, 2, 3]
EXHAUSTIVENESS = 32
NUM_MODES = 20
ENERGY_RANGE = 5
CPU = 4


def run_command(exe, receptor, ligand, box, extra):
    cx, cy, cz = box["center"]
    sx, sy, sz = box["size"]

    command = [
        str(exe),
        "--receptor", str(receptor),
        "--ligand", str(ligand),
        "--center_x", str(cx),
        "--center_y", str(cy),
        "--center_z", str(cz),
        "--size_x", str(sx),
        "--size_y", str(sy),
        "--size_z", str(sz),
        *extra,
    ]

    return subprocess.run(
        command,
        capture_output=True,
        text=True,
        timeout=7200,
    )


def affinity_from_result(result):
    text = (result.stdout or "") + "\n" + (result.stderr or "")
    match = AFFINITY.search(text)
    return float(match.group(1)) if match else float("nan")


def main():
    exe = find_vina()
    if exe is None:
        raise SystemExit("Vina executable not found.")

    refs = pd.read_csv(
        DIRS["ligands"] / "reference_ligands.csv"
    ).dropna(subset=["smiles"])

    matches = refs[refs["name"] == "retigabine"]
    if len(matches) != 1:
        raise SystemExit("Could not uniquely identify retigabine in reference_ligands.csv.")

    smiles = matches.iloc[0]["smiles"]

    receptor_dir = DIRS["docking_receptors"]
    reference_path = receptor_dir / "pore_7CR0_ligand_ref.pdb"

    # One transferred crystal reference is shared by both receptor variants.
    reference = build_reference_mol(reference_path, smiles)

    output_dir = Path("docking/results/redocking/7CR0_variants")
    output_dir.mkdir(parents=True, exist_ok=True)

    report_path = Path("reports/redocking_7CR0_variants.csv")
    report_path.parent.mkdir(parents=True, exist_ok=True)

    crystal_pdbqt = output_dir / "retigabine_transferred_crystal.pdbqt"
    with_h = Chem.AddHs(reference, addCoords=True)

    from meeko import MoleculePreparation, PDBQTWriterLegacy

    pdbqt, ok, error = PDBQTWriterLegacy.write_string(
        MoleculePreparation().prepare(with_h)[0]
    )
    if not ok:
        raise RuntimeError(f"Crystal ligand preparation failed: {error}")

    crystal_pdbqt.write_text(pdbqt, encoding="utf-8")

    # Prepare each random-start ligand only once, then use the same
    # conformer against both receptor variants for a paired comparison.
    starts = {}
    for seed in SEEDS:
        start = output_dir / f"retigabine_random_start_seed{seed}.pdbqt"
        ok, message = prepare_ligand_pdbqt(smiles, start, seed=seed)
        if not ok:
            raise RuntimeError(f"Ligand preparation failed for seed {seed}: {message}")
        starts[seed] = start

    rows = []

    for site in SITES:
        print(f"\n================ {site} ================")

        box = load_box(site)
        receptor = receptor_pdbqt(site)

        # A. Score the transferred crystal pose without moving it.
        score_result = run_command(
            exe, receptor, crystal_pdbqt, box, ["--score_only"]
        )
        if score_result.returncode != 0:
            raise RuntimeError(
                f"{site} score-only failed:\n{score_result.stderr}"
            )

        crystal_score = affinity_from_result(score_result)
        print(f"A. Crystal score-only: {crystal_score:.3f} kcal/mol")

        # B. Locally relax the transferred crystal pose.
        local_out = output_dir / f"{site}_local.pdbqt"
        local_result = run_command(
            exe,
            receptor,
            crystal_pdbqt,
            box,
            ["--local_only", "--out", str(local_out)],
        )

        local_score = affinity_from_result(local_result)
        local_rmsd = float("nan")

        if local_result.returncode == 0 and local_out.exists():
            local_rmsds = pose_rmsds(local_out, reference)
            if local_rmsds:
                local_rmsd = local_rmsds[0]

        print(
            f"B. Local-only: {local_score:.3f} kcal/mol; "
            f"movement {local_rmsd:.2f} A"
        )

        if local_result.returncode != 0:
            print("WARNING: local-only docking failed:", local_result.stderr[-500:])

        # C. Global random-start docking.
        site_rows = []

        for seed in SEEDS:
            out = output_dir / f"{site}_seed{seed}_global.pdbqt"

            result = run_command(
                exe,
                receptor,
                starts[seed],
                box,
                [
                    "--exhaustiveness", str(EXHAUSTIVENESS),
                    "--cpu", str(CPU),
                    "--seed", str(seed),
                    "--num_modes", str(NUM_MODES),
                    "--energy_range", str(ENERGY_RANGE),
                    "--out", str(out),
                ],
            )

            if result.returncode != 0:
                print(f"Seed {seed}: Vina failed")
                print((result.stderr or result.stdout)[-1000:])
                continue

            scores = parse_vina_scores(out)
            rmsds = pose_rmsds(out, reference) if scores else []

            n = min(len(scores), len(rmsds))
            if n == 0:
                print(f"Seed {seed}: no valid poses")
                continue

            best_i = min(range(n), key=lambda i: rmsds[i])

            row = {
                "site": site,
                "seed": seed,
                "crystal_score_only": crystal_score,
                "crystal_local_only": local_score,
                "local_only_rmsd_moved": round(local_rmsd, 3),
                "top_mode_score": scores[0],
                "n_modes": n,
                "top1_rmsd": round(rmsds[0], 3),
                "best_top3_rmsd": round(min(rmsds[:3]), 3),
                "best_top20_rmsd": round(min(rmsds), 3),
                "rank_of_best_rmsd_mode": best_i + 1,
                "score_gap_top_minus_best_rmsd_mode": round(
                    scores[best_i] - scores[0], 3
                ),
            }

            rows.append(row)
            site_rows.append(row)

            print(
                f"Seed {seed}: score {scores[0]:.3f} | "
                f"top1 RMSD {row['top1_rmsd']:.2f} A | "
                f"top3 {row['best_top3_rmsd']:.2f} A | "
                f"top20 {row['best_top20_rmsd']:.2f} A | "
                f"best rank {best_i + 1}"
            )

        near_top3 = sum(r["best_top3_rmsd"] <= 3.0 for r in site_rows)
        near_top20 = sum(r["best_top20_rmsd"] <= 3.0 for r in site_rows)

        print(
            f"{site}: native-like pose in top 3: "
            f"{near_top3}/{len(SEEDS)}; in top 20: "
            f"{near_top20}/{len(SEEDS)}"
        )

    table = pd.DataFrame(rows)
    table.to_csv(report_path, index=False)

    print("\nSaved report:", report_path)
    print("Saved poses:", output_dir)

    if not table.empty:
        print("\nSummary:")
        print(
            table.groupby("site")[
                ["top1_rmsd", "best_top3_rmsd", "best_top20_rmsd"]
            ].agg(["mean", "min"]).round(3).to_string()
        )


if __name__ == "__main__":
    main()

