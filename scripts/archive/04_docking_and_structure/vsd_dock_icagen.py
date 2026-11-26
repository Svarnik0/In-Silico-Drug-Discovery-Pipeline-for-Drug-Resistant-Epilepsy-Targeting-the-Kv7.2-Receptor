#!/usr/bin/env python
"""
E57 stage 2 (declared in docs/experiment_log.md before any run): does Vina docking into the voltage-sensor receptor (vsd_7CR1) rank the 80 Icagen positives above
property-matched decoys better than docking into the retigabine-pocket receptor (pore_7CR2), and better than the 8-property baseline B0?
Gate V1 (redocking) PASSED (redock.py: ztz240 -> vsd_7CR1 3/3 seeds, retigabine -> pore_7CR2 3/3). Settings as earlier work: Vina, exhaustiveness 8, seed 1, 9 modes, boxes from docking/receptors/<site>_box.json.
Test set: the 80 Icagen positives (same as E53d) and 5 property-matched decoys per positive (the 5 nearest of the 50 E53d would give; about 400), plus 4 reference compounds
(CHEMBL402146 ICA-type; CHEMBL41355, CHEMBL4457044, CHEMBL4545892 retigabine-pocket type, from E55c). Score = -(best Vina affinity), higher = better.
Matching check (declared): B0 AUC on this positives-vs-decoys set <= 0.58, else NO VERDICT.
Reading (cluster-weighted AUC over the 8 Butina series, series-level bootstrap):
  VSD-SITE SIGNAL : VSD >= 0.65 AND lower bound > 0.5 AND (VSD - pore) >= +0.10 AND (VSD - B0) >= +0.10
  NO SIGNAL       : VSD < 0.55
  otherwise INCONCLUSIVE.   Every statement: "2 source families, one programme"; pore docking AUC was 0.529 on the ChEMBL benchmark (E1).
Descriptive, no model feature, no HTS use. The reference compounds are n = 4 and carry no gate.

Usage (from the project root):
  python scripts/vsd_dock_icagen.py prepare                       # writes data/processed/e57_jobs.csv (about 1 min)
  python scripts/vsd_dock_icagen.py dock --site vsd_7CR1 --timing 16   # speed test first
  python scripts/vsd_dock_icagen.py dock --site vsd_7CR1          # about 15-30 min on 8 cores, resumable
  python scripts/vsd_dock_icagen.py dock --site pore_7CR2
  python scripts/vsd_dock_icagen.py evaluate
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.ML.Cluster import Butina
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from chem_utils import standardize
from common import DIRS, ensure_directories, find_vina
from company_eval import share
from dock_utils import load_box, prepare_ligand_pdbqt, receptor_pdbqt, run_vina
from gc_v2_decoys import props
from icagen_eval import MG, PASSED, boot, col, cw_mean

RDLogger.DisableLog("rdApp.*")
PER_POS = 5
REFS = {"CHEMBL402146": "ICA-type (W236L active, F168L inactive)", "CHEMBL41355": "retigabine-pocket type", "CHEMBL4457044": "retigabine-pocket type",
        "CHEMBL4545892": "retigabine-pocket type"}
JOBS = DIRS["processed"] / "e57_jobs.csv"


def prepare():
    P, R = DIRS["processed"], DIRS["reports"]
    c = pd.read_csv(R / "bindingdb_candidates.csv", dtype=str, keep_default_na=False)
    src, smi = col(c, "source"), col(c, "smiles", "bindingdb_smiles", "smiles_std")
    c = c[c[src].isin(PASSED)]
    if "new_positive" in c.columns:
        c = c[c["new_positive"].str.lower().isin(["true", "1", "yes"])]
    c = c[[Chem.MolFromSmiles(s) is not None for s in c[smi]]].drop_duplicates(smi).reset_index(drop=True)
    pos_smi, patent = list(c[smi]), c[src].to_numpy()
    fps = [MG.GetFingerprint(Chem.MolFromSmiles(s)) for s in pos_smi]
    dist = [1 - x for i in range(1, len(fps)) for x in DataStructs.BulkTanimotoSimilarity(fps[i], fps[:i])]
    groups = Butina.ClusterData(dist, len(fps), 0.5, isDistData=True)
    ncl = np.zeros(len(fps), int)
    for k_, g in enumerate(groups):
        ncl[list(g)] = k_
    print(f"positives {len(pos_smi)} (E53d: 80), series {len(groups)} (E53d: 8)")
    if len(pos_smi) != 80 or len(groups) != 8:
        raise SystemExit("The Icagen positives do not match E53d (80 / 8): stop and send me this line.")

    sp = pd.read_csv(P / "hts_split.csv")
    pool = []
    for s in pd.read_csv(P / "hts_unused_inactives.csv")["smiles"]:
        mol = standardize(s)
        if mol is not None:
            pool.append(Chem.MolToSmiles(mol))
    locked_neg = [x for x in sp.loc[(sp["split"] == "locked") & (sp["label"] == 0), "smiles_std"] if isinstance(x, str) and Chem.MolFromSmiles(x) is not None]
    pool = list(dict.fromkeys(pool + locked_neg))
    pp, pm_all = props(pos_smi), props(pool)
    sc = StandardScaler().fit(np.vstack([pp, pm_all]))
    zp, zm = sc.transform(pp), sc.transform(pm_all)
    used = np.zeros(len(pool), bool)
    k = min(50, max(1, len(pool) // (2 * len(pos_smi))))          # exactly the E53d rule
    nn = np.array([np.linalg.norm(zm - zp[i], axis=1).min() for i in range(len(pos_smi))])
    per = {}
    for i in np.argsort(-nn):                                      # hardest positives first, as E53d
        d = np.linalg.norm(zm - zp[i], axis=1)
        d[used] = np.inf
        idx = np.argsort(d)[:k]
        used[idx] = True
        per[int(i)] = idx[:PER_POS].tolist()                       # the nearest PER_POS of this positive's block
    rows = [{"compound_id": f"E57P{i:03d}", "kind": "active", "smiles": s, "series": int(ncl[i]), "patent": patent[i]} for i, s in enumerate(pos_smi)]
    n = 0
    for i, idxs in per.items():
        for j in idxs:
            rows.append({"compound_id": f"E57D{n:04d}", "kind": "decoy", "smiles": pool[j], "series": int(ncl[i]), "patent": ""})
            n += 1
    # reference compounds from E55c
    rec = pd.read_csv(R / "chembl_mutant_records.csv")
    bm = pd.read_csv(R / "chembl_audit_rows.csv")
    ik = "inchikey" if "inchikey" in bm.columns else "ik"
    for cid, note in REFS.items():
        key = rec.loc[rec["chembl_id"] == cid, "inchikey"].iloc[0]
        rows.append({"compound_id": cid, "kind": "reference", "smiles": bm.loc[bm[ik] == key, "smiles"].iloc[0], "series": -1, "patent": note})
    jobs = pd.DataFrame(rows)
    jobs["fold"] = 0
    jobs.to_csv(JOBS, index=False)
    print(f"wrote {JOBS}: {(jobs.kind == 'active').sum()} actives, {(jobs.kind == 'decoy').sum()} decoys, {(jobs.kind == 'reference').sum()} references")


def dock(args):
    ensure_directories()
    vina = find_vina()
    if vina is None:
        raise SystemExit("Vina executable not found (expected vina/vina.exe in the project or on PATH).")
    box, receptor = load_box(args.site), receptor_pdbqt(args.site)
    jobs_all = pd.read_csv(JOBS)
    out_dir = DIRS["docking_results"]
    pose_dir = out_dir / "e57" / args.site
    pose_dir.mkdir(parents=True, exist_ok=True)
    results_file = out_dir / (f"e57_{args.site}_timing.csv" if args.timing else f"e57_{args.site}_scores.csv")
    cols = ["compound_id", "kind", "vina_score", "n_poses", "seconds", "status"]
    if args.timing:
        jobs = jobs_all.sample(n=args.timing, random_state=1)
        if results_file.exists():
            results_file.unlink()
    else:
        done = set(pd.read_csv(results_file).query("status == 'ok'")["compound_id"]) if results_file.exists() else set()
        jobs = jobs_all[~jobs_all["compound_id"].isin(done)]
        print(f"{len(jobs_all)} compounds, {len(done)} already done, {len(jobs)} to dock into {args.site}")
    if jobs.empty:
        print("Nothing to do.")
        return
    lock, temp_dir = threading.Lock(), Path(tempfile.mkdtemp(prefix="e57_"))

    def work(job):
        lig = temp_dir / f"{job.compound_id}.pdbqt"
        with lock:
            ok, msg = prepare_ligand_pdbqt(job.smiles, lig, seed=1)
        base = {"compound_id": job.compound_id, "kind": job.kind}
        if not ok:
            return {**base, "vina_score": None, "n_poses": 0, "seconds": 0.0, "status": f"prep failed: {msg}"}
        r = run_vina(vina, receptor, lig, box, pose_dir / f"{job.compound_id}.pdbqt", 8, 1, 1, 9)
        lig.unlink(missing_ok=True)
        return {**base, "vina_score": min(r["scores"]) if r["scores"] else None, "n_poses": len(r["scores"]), "seconds": round(r["seconds"], 1),
                "status": "ok" if r["ok"] else f"vina failed: {r['message']}"}

    started, finished, rows, new_file = time.time(), 0, [], not results_file.exists()
    ex = ThreadPoolExecutor(max_workers=args.workers)
    try:
        futs = [ex.submit(work, j) for j in jobs.itertuples()]
        for f in as_completed(futs):
            row = f.result()
            rows.append(row)
            pd.DataFrame([row], columns=cols).to_csv(results_file, mode="a", header=new_file, index=False)
            new_file = False
            finished += 1
            if finished % 20 == 0 or finished == len(futs):
                el = time.time() - started
                print(f"  {finished}/{len(futs)} done, {el / 60:.1f} min, about {el / finished * (len(futs) - finished) / 60:.1f} min left")
    except KeyboardInterrupt:
        print("\nInterrupted: finished compounds are saved; rerun the same command to resume.")
    finally:
        ex.shutdown(wait=False, cancel_futures=True)
        shutil.rmtree(temp_dir, ignore_errors=True)
    t = pd.DataFrame(rows)
    ok = t[t["status"] == "ok"]
    print(f"\n{len(ok)} of {len(t)} docked. Failures: {t['status'][t['status'] != 'ok'].value_counts().to_dict()}")
    if args.timing and len(ok):
        print(f"mean {ok['seconds'].mean():.1f} s per ligand; estimate for all {len(jobs_all)}: {len(jobs_all) * ok['seconds'].mean() / args.workers / 3600:.2f} hours")


def evaluate(args):
    R, P = DIRS["reports"], DIRS["processed"]
    jobs = pd.read_csv(JOBS)
    sc = {}
    for site in ["vsd_7CR1", "pore_7CR2"]:
        f = DIRS["docking_results"] / f"e57_{site}_scores.csv"
        if not f.exists():
            raise SystemExit(f"{f} missing: dock {site} first.")
        t = pd.read_csv(f).query("status == 'ok'").drop_duplicates("compound_id").set_index("compound_id")["vina_score"]
        sc[site] = -t                                              # higher = better
    both = jobs[jobs["compound_id"].isin(set(sc["vsd_7CR1"].index) & set(sc["pore_7CR2"].index))]
    act, dec = both[both.kind == "active"].reset_index(drop=True), both[both.kind == "decoy"].reset_index(drop=True)
    print(f"docked in both receptors: {len(act)} of 80 actives, {len(dec)} of {(jobs.kind == 'decoy').sum()} decoys")
    if len(act) < 72 or len(dec) < 0.9 * (jobs.kind == "decoy").sum():
        print("WARNING: fewer than 90 % docked; the reading below is not valid until the failures are resolved.")
    ncl = act["series"].to_numpy()
    rng = np.random.default_rng(2026)

    sp = pd.read_csv(P / "hts_split.csv")
    dev = sp[sp["split"] == "dev"]
    scal = StandardScaler().fit(props(dev["smiles_std"]))
    b0 = LogisticRegression(max_iter=2000, class_weight="balanced").fit(scal.transform(props(dev["smiles_std"])), dev["label"].astype(int))
    b0v = share(b0.decision_function(scal.transform(props(act["smiles"]))), b0.decision_function(scal.transform(props(dec["smiles"]))))
    print(f"\nMatching check: B0 AUC on this set {b0v.mean():.3f} (must be <= 0.58)")
    out = {"b0_matching": float(b0v.mean())}
    per = {}
    for site in sc:
        per[site] = share(sc[site].loc[act["compound_id"]].to_numpy(), sc[site].loc[dec["compound_id"]].to_numpy())
    allx = np.arange(len(act))
    biggest = int(np.argmax(np.bincount(ncl)))
    print(f"\n{'':34s}{'n':>4s}{'series':>7s}{'cw-AUC':>9s}{'95% CI':>18s}")
    res = {}
    for site in sc:
        for name, idx in {"all series": allx, "without largest series": allx[ncl != biggest]}.items():
            m = cw_mean(per[site], ncl, idx)
            lo, hi = boot(per[site], ncl, idx, args.n_boot, rng)
            res[(site, name)] = (m, lo, hi)
            print(f"{site + ' / ' + name:34s}{len(idx):4d}{len(np.unique(ncl[idx])):7d}{m:9.3f}   [{lo:5.3f},{hi:5.3f}]")
    bb = cw_mean(b0v, ncl, allx)
    print(f"{'B0 / all series':34s}{len(allx):4d}{len(np.unique(ncl)):7d}{bb:9.3f}")
    vsd, pore = res[("vsd_7CR1", "all series")], res[("pore_7CR2", "all series")]
    dlo, dhi = boot(per["vsd_7CR1"], ncl, allx, args.n_boot, rng, w=per["pore_7CR2"])
    dif = vsd[0] - pore[0]
    print(f"\nVSD - pore {dif:+.3f} [{dlo:+.3f}, {dhi:+.3f}];  VSD - B0 {vsd[0] - bb:+.3f}")
    if b0v.mean() > 0.58:
        verdict = "NO VERDICT (matching check failed; the limit is not moved)"
    elif vsd[0] >= 0.65 and vsd[1] > 0.5 and dif >= 0.10 and vsd[0] - bb >= 0.10:
        verdict = "VSD-SITE SIGNAL"
    elif vsd[0] < 0.55:
        verdict = "NO SIGNAL"
    else:
        verdict = "INCONCLUSIVE"
    print(f"\n== PRE-DECLARED READING == {verdict}   (2 source families, one programme; pore docking AUC was 0.529 on the ChEMBL benchmark, E1)")
    out.update({"verdict": verdict, "vsd": vsd, "pore": pore, "b0": bb, "vsd_minus_pore": [dif, dlo, dhi]})

    print("\n== reference compounds (n = 4, descriptive; score = -Vina, so higher = better) ==")
    ref = jobs[jobs.kind == "reference"]
    dsc = {s: sc[s].loc[dec["compound_id"]].to_numpy() for s in sc}
    for r in ref.itertuples():
        if r.compound_id not in sc["vsd_7CR1"].index or r.compound_id not in sc["pore_7CR2"].index:
            print(f"  {r.compound_id}: not docked in both")
            continue
        v, p = sc["vsd_7CR1"][r.compound_id], sc["pore_7CR2"][r.compound_id]
        print(f"  {r.compound_id:14s} {r.patent:46s} vsd {v:5.2f} (beats {share(np.array([v]), dsc['vsd_7CR1'])[0]:.2f} of decoys)  "
              f"pore {p:5.2f} (beats {share(np.array([p]), dsc['pore_7CR2'])[0]:.2f})  vsd-pore {v - p:+.2f}")
    (R / "e57_vsd_docking.json").write_text(json.dumps(out, indent=2, default=float))
    print("\nSaved reports/e57_vsd_docking.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("prepare")
    d = sub.add_parser("dock")
    d.add_argument("--site", required=True, choices=["vsd_7CR1", "pore_7CR2", "ctrl_7CR2"])
    d.add_argument("--timing", type=int)
    d.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    e = sub.add_parser("evaluate")
    e.add_argument("--n-boot", type=int, default=5000)
    a = ap.parse_args()
    {"prepare": lambda: prepare(), "dock": lambda: dock(a), "evaluate": lambda: evaluate(a)}[a.cmd]()
