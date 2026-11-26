"""
Dock benchmark compounds into one site and save Vina scores (gates 2.2 / 2.3 / 2.4 need these).

Compounds: potent actives ('active'), generated decoys ('decoy'), and real ChEMBL negatives ('real_negative:<class>').
Results are appended to docking/results/<site>_scores.csv after EVERY ligand, so you can stop (Ctrl+C) and resume;
finished compounds are skipped. Poses go to docking/results/<site>/poses/.

Typical use
  1. time it:   python scripts/chembl_track/dock_benchmark.py --site pore_7CR2 --timing 20
  2. pilot:     python scripts/chembl_track/dock_benchmark.py --site pore_7CR2 --folds 3 4
  3. full:      python scripts/chembl_track/dock_benchmark.py --site pore_7CR2
Options: --workers N (parallel Vina jobs, default = CPU cores), --exhaustiveness 8, --limit N (stratified subset),
         --decoys-tag _uncapped (decoy set used for gate 2.3), --kinds active decoy real_negative
Run redock.py first and proceed only if gate 2.1 passed.
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))  # scripts/ (common, metrics, stats_utils, chem_utils)

import argparse
import os
import shutil
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

from common import DIRS, ensure_directories, find_vina
from dock_utils import load_box, prepare_ligand_pdbqt, receptor_pdbqt, run_vina

REAL_NEGATIVE_CLASSES = ["opener_weak", "opener_inactive", "blocker"]
COLUMNS = ["compound_id", "kind", "fold", "vina_score", "n_poses", "seconds", "status"]


def build_jobs(args):
    bench = pd.read_csv(DIRS["processed"] / "kv7_benchmark_compounds.csv")
    decoys = pd.read_csv(DIRS["processed"] / f"kv7_decoys{args.decoys_tag}.csv")
    act = bench[bench["class"] == "opener_potent"]
    neg = bench[bench["class"].isin(REAL_NEGATIVE_CLASSES)]
    jobs = pd.concat([
        pd.DataFrame({"compound_id": act["inchikey"], "kind": "active", "fold": act["fold"], "smiles": act["smiles"]}),
        pd.DataFrame({"compound_id": decoys["decoy_id"], "kind": "decoy", "fold": decoys["fold"], "smiles": decoys["smiles"]}),
        pd.DataFrame({"compound_id": neg["inchikey"], "kind": "real_negative:" + neg["class"], "fold": neg["fold"], "smiles": neg["smiles"]}),
    ], ignore_index=True)
    jobs["group"] = jobs["kind"].str.split(":").str[0]
    if args.folds:
        jobs = jobs[jobs["fold"].isin(args.folds)]
    jobs = jobs[jobs["group"].isin(args.kinds)]
    return jobs.reset_index(drop=True)


def stratified_sample(jobs, n, seed):
    if n is None or n >= len(jobs):
        return jobs.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    parts = []
    for _, part in jobs.groupby("group"):
        parts.append(part.sample(n=max(1, round(n * len(part) / len(jobs))), random_state=seed))
    return pd.concat(parts).sample(frac=1.0, random_state=seed).head(n).reset_index(drop=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--site", required=True)
    parser.add_argument("--folds", nargs="*", type=int)
    parser.add_argument("--kinds", nargs="+", default=["active", "decoy", "real_negative"], choices=["active", "decoy", "real_negative"])
    parser.add_argument("--decoys-tag", default="_uncapped")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--timing", type=int, help="dock N compounds only, report speed and estimated total time")
    parser.add_argument("--exhaustiveness", type=int, default=8)
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--cpu-per-job", type=int, default=1)
    parser.add_argument("--num-modes", type=int, default=9)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--force", action="store_true",
                        help="re-dock the selected compounds even if results exist (old rows for them are replaced, a .bak copy is kept)")
    args = parser.parse_args()

    ensure_directories()
    vina = find_vina()
    if vina is None:
        raise SystemExit("Vina executable not found (expected vina/vina.exe in the project or on PATH).")
    box, receptor = load_box(args.site), receptor_pdbqt(args.site)
    jobs_all = build_jobs(args)
    jobs_all = stratified_sample(jobs_all, args.limit if not args.timing else None, args.seed)

    results_dir = DIRS["docking_results"]
    pose_dir = results_dir / args.site / "poses"
    pose_dir.mkdir(parents=True, exist_ok=True)
    results_file = results_dir / (f"{args.site}_timing.csv" if args.timing else f"{args.site}_scores.csv")

    if args.timing:
        jobs = stratified_sample(jobs_all, args.timing, args.seed)
    else:
        done = set()
        if results_file.exists():
            previous = pd.read_csv(results_file)
            if args.force:
                shutil.copyfile(results_file, results_file.with_suffix(".csv.bak"))
                previous = previous[~previous["compound_id"].isin(set(jobs_all["compound_id"]))]  # drop old rows, no duplicates
                previous.to_csv(results_file, index=False)
                print("FORCE MODE: old rows for the selected compounds removed (backup: " + results_file.with_suffix(".csv.bak").name + ").")
            else:
                done = set(previous.loc[previous["status"] == "ok", "compound_id"])
        jobs = jobs_all[~jobs_all["compound_id"].isin(done)]
        print(f"{len(jobs_all)} compounds selected, {len(done & set(jobs_all['compound_id']))} already done, {len(jobs)} to dock.")
    if jobs.empty:
        print("Nothing to do.")
        return
    print(f"Docking {len(jobs)} compounds into {args.site}: {args.workers} workers x {args.cpu_per_job} CPU, exhaustiveness {args.exhaustiveness}")

    prep_lock = threading.Lock()
    temp_dir = Path(tempfile.mkdtemp(prefix="dock_"))

    def work(job):
        ligand_file = temp_dir / f"{job.compound_id}.pdbqt"
        with prep_lock:  # RDKit embedding + Meeko are fast; serialising them avoids thread-safety surprises
            ok, message = prepare_ligand_pdbqt(job.smiles, ligand_file, seed=args.seed)
        base = {"compound_id": job.compound_id, "kind": job.kind, "fold": int(job.fold)}
        if not ok:
            return {**base, "vina_score": None, "n_poses": 0, "seconds": 0.0, "status": f"prep failed: {message}"}
        result = run_vina(vina, receptor, ligand_file, box, pose_dir / f"{job.compound_id}.pdbqt",
                          args.exhaustiveness, args.cpu_per_job, args.seed, args.num_modes)
        ligand_file.unlink(missing_ok=True)
        return {**base, "vina_score": min(result["scores"]) if result["scores"] else None, "n_poses": len(result["scores"]),
                "seconds": round(result["seconds"], 1), "status": "ok" if result["ok"] else f"vina failed: {result['message']}"}

    started, finished, rows = time.time(), 0, []
    new_file = not results_file.exists() or bool(args.timing)
    if args.timing and results_file.exists():
        results_file.unlink()
    executor = ThreadPoolExecutor(max_workers=args.workers)
    try:
        futures = [executor.submit(work, job) for job in jobs.itertuples()]
        for future in as_completed(futures):
            row = future.result()
            rows.append(row)
            pd.DataFrame([row], columns=COLUMNS).to_csv(results_file, mode="a", header=new_file, index=False)
            new_file = False
            finished += 1
            if finished % 10 == 0 or finished == len(futures):
                elapsed = time.time() - started
                eta = elapsed / finished * (len(futures) - finished)
                print(f"  {finished}/{len(futures)} done, {elapsed / 60:.1f} min elapsed, about {eta / 60:.1f} min left")
    except KeyboardInterrupt:
        print("\nInterrupted: finished compounds are saved; rerun the same command to resume.")
        executor.shutdown(wait=False, cancel_futures=True)
    finally:
        executor.shutdown(wait=False, cancel_futures=True)
        shutil.rmtree(temp_dir, ignore_errors=True)

    table = pd.DataFrame(rows)
    if table.empty:
        return
    ok = table[table["status"] == "ok"]
    print(f"\n{len(ok)} of {len(table)} docked successfully. Failures: {table['status'][table['status'] != 'ok'].value_counts().to_dict()}")
    if args.timing and len(ok):
        mean_s = ok["seconds"].mean()
        remaining = len(jobs_all)
        print(f"Per ligand (1 job = {args.cpu_per_job} CPU): mean {mean_s:.1f} s, median {ok['seconds'].median():.1f} s")
        print(f"Estimated wall-clock for all {remaining} selected compounds with {args.workers} workers: "
              f"{remaining * mean_s / args.workers / 3600:.1f} hours")


if __name__ == "__main__":
    main()