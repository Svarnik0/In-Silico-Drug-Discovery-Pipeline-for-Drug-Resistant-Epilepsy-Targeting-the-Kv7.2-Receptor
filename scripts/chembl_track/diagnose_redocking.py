"""
Diagnose a redocking failure (or confirm a pass) with controls, on one or more receptors.

For each site it measures, with the SAME ligand and box as redock.py:
  A. score-only         Vina's score of the crystal pose exactly as deposited (+ the raw term breakdown Vina prints)
  B. local-only         the crystal pose relaxed inside Vina's own scoring landscape: score and how far it moved (RMSD)
  C. global, wide       exhaustiveness 32, 20 modes, energy range 5, several seeds: for ALL modes the RMSD to the crystal
                        pose, the best RMSD and its rank, and the score gap between the top mode and that mode
Why the controls matter: an unrelaxed crystal pose usually scores several kcal/mol worse than the nearest Vina minimum
because Vina's contact terms are steep, so 'crystal -5.3 vs docked -8.1' on its own does NOT show a preferred alternative
orientation. Run the receptor that passes redocking (pore_7CR2) as the control next to the one that fails (pore_7CR7).

Reading the result (per site)
  local-only score within ~0.5 kcal/mol of the best global mode  -> the crystal basin is competitive
  local-only score >= 1.5 kcal/mol worse than the best global    -> the crystal pose is intrinsically disfavoured by this receptor
  best RMSD among all modes <= 3 A but rank > 3                    -> sampling is fine, ranking is the problem
  no mode <= 3 A                                                   -> the crystal-like basin is not found or not competitive

Usage: python scripts/chembl_track/diagnose_redocking.py --sites pore_7CR2 pore_7CR7 --ligand retigabine
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))  # scripts/ (common, metrics, stats_utils, chem_utils)

import argparse
import os
import re
import subprocess
import tempfile
from pathlib import Path

import pandas as pd
from rdkit import Chem

from common import DIRS, ensure_directories, find_vina
from dock_utils import build_reference_mol, load_box, parse_vina_scores, pose_rmsds, receptor_pdbqt

AFFINITY = re.compile(r"Estimated Free Energy of Binding\s*:\s*(-?\d+\.\d+)")
TERM_WORDS = ("gauss", "repulsion", "hydrophobic", "hydrogen")


def crystal_ligand_pdbqt(site, smiles, out_path):
    """Crystal ligand at its deposited coordinates (hydrogens added around fixed heavy atoms) -> PDBQT."""
    from meeko import MoleculePreparation, PDBQTWriterLegacy
    reference = build_reference_mol(DIRS["docking_receptors"] / f"{site}_ligand_ref.pdb", smiles)
    with_h = Chem.AddHs(reference, addCoords=True)
    pdbqt, ok, error = PDBQTWriterLegacy.write_string(MoleculePreparation().prepare(with_h)[0])
    if not ok:
        raise RuntimeError(f"Meeko failed for the crystal ligand of {site}: {error}")
    Path(out_path).write_text(pdbqt, encoding="utf-8")
    return reference


def vina_run(exe, receptor, ligand, box, extra, timeout=7200):
    cx, cy, cz = box["center"]
    sx, sy, sz = box["size"]
    command = [str(exe), "--receptor", str(receptor), "--ligand", str(ligand), "--center_x", str(cx), "--center_y", str(cy),
               "--center_z", str(cz), "--size_x", str(sx), "--size_y", str(sy), "--size_z", str(sz), *extra]
    return subprocess.run(command, capture_output=True, text=True, timeout=timeout)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sites", nargs="+", required=True)
    parser.add_argument("--ligand", default="retigabine", help="name in ligands/reference_ligands.csv")
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--exhaustiveness", type=int, default=32)
    parser.add_argument("--num-modes", type=int, default=20)
    parser.add_argument("--energy-range", type=float, default=5.0)
    parser.add_argument("--cpu", type=int, default=os.cpu_count() or 1)
    args = parser.parse_args()

    ensure_directories()
    exe = find_vina()
    if exe is None:
        raise SystemExit("Vina executable not found.")
    refs = pd.read_csv(DIRS["ligands"] / "reference_ligands.csv").dropna(subset=["smiles"])
    smiles = dict(zip(refs["name"], refs["smiles"]))[args.ligand]
    work = Path(tempfile.mkdtemp(prefix="rd_diag_"))
    rows = []

    for site in args.sites:
        print(f"\n================ {site} ================")
        box, receptor = load_box(site), receptor_pdbqt(site)
        crystal = work / f"{site}_crystal.pdbqt"
        reference = crystal_ligand_pdbqt(site, smiles, crystal)

        result = vina_run(exe, receptor, crystal, box, ["--score_only"])
        match = AFFINITY.search(result.stdout)
        score_only = float(match.group(1)) if match else float("nan")
        terms = [l.strip() for l in result.stdout.splitlines() if any(w in l.lower() for w in TERM_WORDS)]
        print(f"A. crystal pose, score-only: {score_only} kcal/mol")
        for line in terms[:10]:
            print("     ", line)


        local_out = work / f"{site}_local.pdbqt"
        local_result = vina_run(
            exe, receptor, crystal, box,
            ["--local_only", "--out", str(local_out)]
        )

        # Parse affinity from Vina's console output, not the PDBQT remarks.
        local_text = (local_result.stdout or "") + "\n" + (local_result.stderr or "")
        local_match = AFFINITY.search(local_text)
        local_score = float(local_match.group(1)) if local_match else float("nan")

        # Calculate movement independently of whether the score was parsed.
        local_rmsd = float("nan")
        if local_out.exists() and local_out.stat().st_size > 0:
            try:
                local_rmsds = pose_rmsds(local_out, reference)
                if local_rmsds:
                    local_rmsd = local_rmsds[0]
            except Exception as exc:
                print("   Local-only RMSD calculation failed:", exc)

        print(f"B. crystal pose, local-only: {local_score} kcal/mol, "
              f"moved {local_rmsd:.2f} A from the deposited coordinates")

        if local_result.returncode != 0:
            print("   Vina local-only return code:", local_result.returncode)
            print("   stdout:", local_result.stdout)
            print("   stderr:", local_result.stderr)

        if not local_out.exists():
            print("   WARNING: local-only output file was not created.")
        elif not local_match:
            print("   WARNING: no affinity value found in local-only Vina output.")
            print("   Vina output:", local_text)

        print(f"C. global search (exhaustiveness {args.exhaustiveness}, {args.num_modes} modes, energy range {args.energy_range}):")
        for seed in range(1, args.seeds + 1):
            # a random-start ligand, not the crystal conformer
            from dock_utils import prepare_ligand_pdbqt
            start = work / f"{site}_start{seed}.pdbqt"
            ok, message = prepare_ligand_pdbqt(smiles, start, seed=seed)
            if not ok:
                print("   ligand preparation failed:", message)
                continue
            out = work / f"{site}_global{seed}.pdbqt"
            vina_run(exe, receptor, start, box, ["--exhaustiveness", str(args.exhaustiveness), "--cpu", str(args.cpu), "--seed", str(seed),
                                                 "--num_modes", str(args.num_modes), "--energy_range", str(args.energy_range), "--out", str(out)])
            scores = parse_vina_scores(out)
            rmsds = pose_rmsds(out, reference) if scores else []
            n = min(len(scores), len(rmsds))
            if not n:
                print(f"   seed {seed}: no poses")
                continue
            best_i = int(min(range(n), key=lambda i: rmsds[i]))
            row = {"site": site, "seed": seed, "crystal_score_only": score_only, "crystal_local_only": local_score,
                   "local_only_rmsd_moved": round(local_rmsd, 2), "top_mode_score": scores[0], "n_modes": n,
                   "top1_rmsd": round(rmsds[0], 2), "best_top3_rmsd": round(min(rmsds[:3]), 2),
                   "best_rmsd_any_mode": round(rmsds[best_i], 2), "rank_of_best_rmsd_mode": best_i + 1,
                   "score_gap_top_minus_best_rmsd_mode": round(scores[best_i] - scores[0], 2)}
            rows.append(row)
            print(f"   seed {seed}: top score {scores[0]}, top1 RMSD {row['top1_rmsd']}, best of top3 {row['best_top3_rmsd']}, "
                  f"best RMSD over all {n} modes {row['best_rmsd_any_mode']} A (rank {best_i + 1}, {row['score_gap_top_minus_best_rmsd_mode']:+.2f} kcal/mol vs the top mode)")
        if rows and rows[-1]["site"] == site:
            top = min(r["top_mode_score"] for r in rows if r["site"] == site)

            gap = local_score - top
            near = [r for r in rows if r["site"] == site and r["best_rmsd_any_mode"] <= 3.0]

            if pd.notna(gap):
                interpretation = (
                    "competitive" if gap <= 0.5
                    else "disfavoured" if gap >= 1.5
                    else "in between"
                )
                gap_text = f"{gap:+.2f} kcal/mol ({interpretation})"
            else:
                gap_text = "unavailable (local-only score was not parsed)"

            print(f"   -> crystal basin (local-only) vs best global mode: {gap_text}; "
                  f"{len(near)}/{args.seeds} seeds sampled a mode within 3 A "
                  f"(best ranks: {[r['rank_of_best_rmsd_mode'] for r in near]})")


    table = pd.DataFrame(rows)
    out_csv = DIRS["reports"] / "redock_diagnostics.csv"
    table.to_csv(out_csv, index=False)
    print("\nSaved", out_csv)
    print("Compare the failing receptor with the passing control: if both show the same score-only vs local-only gap, "
          "the score-only gap is expected for any unrelaxed crystal pose and says nothing about 7CR7 in particular.")


if __name__ == "__main__":
    main()
