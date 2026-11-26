#!/usr/bin/env python
"""
E224 (declared in docs/experiment_log.md BEFORE any docking or evaluation is run): DOES A POCKET-SPECIFIC DOCKING SIGNAL ADD TO LOGP INSIDE A SERIES (active vs inactive)? Nothing enters production; no gate moves.
Prior record (read from the log before writing this, my correction: I proposed this without checking it first): Vina into pore_7CR2 gave AUC 0.529 on the ChEMBL benchmark (E1); on the Icagen positives vs MLSMR decoys the pore box gave 0.827 but a control box away from both sites gave 0.745 (E57 follow-up a: POCKET-INDEPENDENT), pore minus control +0.081 [-0.009, +0.169]; the pore and voltage-sensor scores rank actives differently (rho 0.49); raw Vina scores were not site-specific (E57 V1). The raw score therefore mostly measures size / style / generic hydrophobic fit. What is NEW here: (i) the question is asked INSIDE a series (labelled active vs inactive analogues of the same chemotype), where style is shared; (ii) the unit of signal is the POCKET-SPECIFIC part of the score (pore minus control box, and the pore score after regressing out the control score and heavy-atom count), which removes the generic part that E57 found.
Data (fixed): the A and I compounds of the 11 evaluation series of E216/E222 (same cleaning as E222: A/G/I labels, KNOPP_US9481653 excluded, merges, flat-structure dedup, conflicting structures dropped; series with >= 5 A and >= 5 I). To bound docking time at most 40 A and 40 I per series are drawn (random, seed 224); grey (G) compounds are not docked. Docking exactly as E57: Meeko ligand preparation (dock_utils.prepare_ligand_pdbqt, seed 1), Vina exhaustiveness 8, seed 1, 9 modes, boxes pore_7CR2 (retigabine pocket), ctrl_7CR2 (control box made in E57 follow-up a), vsd_7CR1 (voltage-sensor pocket; descriptive only). Score = -(best Vina affinity). Compounds with unassigned stereocentres are docked as one random enantiomer (the E1 caveat, not corrected).
Arms (all computed within each series, within-series AUC active vs inactive, equal-weight mean over series, series bootstrap 5,000; ranks are within-series percentile ranks):
  LOGP      Crippen logP (the reference, 0.72 in E216/E222)
  HA        heavy-atom count (size control)
  PORE      -Vina(pore)             PORE_LE  PORE / HA
  DIFF      Vina(ctrl) - Vina(pore) (positive = better in the pore box than in the control box)
  RESID     residual of -Vina(pore) after a linear fit on -Vina(ctrl) and HA inside the series (fit without labels)
  VSD       -Vina(vsd) if docked (descriptive)
  COMBO     mean of the within-series ranks of LOGP and RESID (equal weights, nothing fitted)
Reading 1 (primary, declared): POCKET SIGNAL ADDS TO LOGP if COMBO - LOGP >= +0.03 and the paired series-bootstrap lower bound > 0; WEAK GAIN if between +0.01 and +0.03; HARMS if <= -0.03 with the upper bound < 0; otherwise NO GAIN. Reading 2 (declared): SITE-SPECIFIC SIGNAL ALONE if the mean AUC of RESID or DIFF >= 0.60 with lower bound > 0.50; otherwise NOT SHOWN. Reading 3 (descriptive): series in which RESID or DIFF >= 0.65 are listed. EVALUABLE only if >= 80 % of the drawn compounds docked in both pore and ctrl boxes and >= 8 series have >= 5 A and >= 5 I docked; otherwise NOT EVALUABLE.
Predictions (mine, blind): PORE mean AUC 0.50-0.62 (65 %); DIFF 0.45-0.58 (70 %); RESID 0.47-0.60 (65 %); HA 0.55-0.68 (60 %); Reading 1: NO GAIN 70 %, WEAK GAIN 20 %, ADDS 10 %, HARMS 5-10 %; Reading 2 NOT SHOWN 80 %.
Caveats: docking is a rigid-receptor Vina score with a known weak record here; 7CR2 is a retigabine-type pore and not all series bind there (the sulfonylpyrimidine series is covalent: some series have a different site, so a null is a statement about the retigabine pore box, not about the series); labels compare actives with authors' chosen inactives; about 15 % of ligands have unassigned stereocentres; <= 80 compounds per series, so per-series AUCs have noise of about +/-0.1; the control box tests score pocket-dependence, not chemistry.
Usage (from the project root):
  python scripts\\e224_docking_within_series.py prepare
  python scripts\\e224_docking_within_series.py dock --site pore_7CR2 --timing 16      (speed test)
  python scripts\\e224_docking_within_series.py dock --site pore_7CR2                    (resumable)
  python scripts\\e224_docking_within_series.py dock --site ctrl_7CR2
  python scripts\\e224_docking_within_series.py dock --site vsd_7CR1                     (optional, descriptive)
  python scripts\\e224_docking_within_series.py evaluate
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
from rdkit import Chem, RDLogger
from rdkit.Chem import Crippen
from rdkit.Chem.inchi import MolToInchiKey

from chem_utils import standardize
from common import DIRS, ensure_directories, find_vina
from e214_series_trained_biohaven import auc2

RDLogger.DisableLog("rdApp.*")
ORD = {"I": 0, "G": 1, "A": 2}
MERGE = {"AMATO2011_T1": "AMATO2011", "AMATO2011_T2": "AMATO2011", "AMATO2011_T3": "AMATO2011", "ML213_2011_T1": "ML213_2011", "ML213_2011_T2": "ML213_2011", "BIOHAVEN_WO2023164538": "BIOHAVEN_WO2023164536"}
CAP = 40
JOBS = DIRS["processed"] / "e224_jobs.csv"


def prepare():
    R = DIRS["reports"]
    raw0 = pd.read_csv(R / "all_extractions_combined.csv", dtype=str, keep_default_na=False)
    raw0["series"] = raw0["source"].map(lambda s_: MERGE.get(s_, s_))
    raw = raw0[raw0["label"].isin(ORD) & (raw0["source"] != "KNOPP_US9481653")]
    recs = []
    for sr, lb, s_ in zip(raw["series"], raw["label"], raw["smiles"]):
        m_ = standardize(s_)
        if m_ is not None:
            recs.append((sr, lb, Chem.MolToSmiles(m_), MolToInchiKey(m_)[:14]))
    d = pd.DataFrame(recs, columns=["series", "label", "smiles", "key"])
    size = d.groupby("series").size()
    owner = d.assign(sz=d["series"].map(size)).sort_values("sz", ascending=False).drop_duplicates("key").set_index("key")["series"]
    d = d[d["series"] == d["key"].map(owner)]
    ls = d.groupby(["series", "key"])["label"].agg(lambda x: set(x))
    conf = {(s_, k_) for (s_, k_), v_ in ls.items() if len(v_) > 1}
    d = d[[(s_, k_) not in conf for s_, k_ in zip(d["series"], d["key"])]].drop_duplicates(["series", "key"]).reset_index(drop=True)
    cnt = d.pivot_table(index="series", columns="label", values="key", aggfunc="count", fill_value=0)
    for c_ in "AGI":
        if c_ not in cnt.columns:
            cnt[c_] = 0
    elig = [s_ for s_ in cnt.index if cnt.loc[s_, "A"] >= 5 and cnt.loc[s_, "I"] >= 5]
    print(f"evaluation series {len(elig)} (E222: 11)")
    rng = np.random.default_rng(224)
    parts = []
    for s_ in elig:
        for lb in ("A", "I"):
            g = d[(d["series"] == s_) & (d["label"] == lb)]
            if len(g) > CAP:
                g = g.iloc[np.sort(rng.choice(len(g), CAP, replace=False))]
            parts.append(g)
    jobs = pd.concat(parts, ignore_index=True)
    jobs["compound_id"] = [f"E224_{i:04d}" for i in range(len(jobs))]
    jobs["kind"] = jobs["label"]
    jobs[["compound_id", "kind", "series", "label", "smiles", "key"]].to_csv(JOBS, index=False)
    print(jobs.groupby(["series", "label"]).size().unstack(fill_value=0))
    print(f"wrote {JOBS}: {len(jobs)} compounds (A {int((jobs.label == 'A').sum())}, I {int((jobs.label == 'I').sum())})")


def dock(args):
    from dock_utils import load_box, prepare_ligand_pdbqt, receptor_pdbqt, run_vina
    ensure_directories()
    vina = find_vina()
    if vina is None:
        raise SystemExit("Vina executable not found (expected vina/vina.exe in the project or on PATH).")
    box, receptor = load_box(args.site), receptor_pdbqt(args.site)
    jobs_all = pd.read_csv(JOBS)
    out_dir = DIRS["docking_results"]
    pose_dir = out_dir / "e224" / args.site
    pose_dir.mkdir(parents=True, exist_ok=True)
    results_file = out_dir / (f"e224_{args.site}_timing.csv" if args.timing else f"e224_{args.site}_scores.csv")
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
    lock, temp_dir = threading.Lock(), Path(tempfile.mkdtemp(prefix="e224_"))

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


def rank_in(x, grp):
    out = np.full(len(x), np.nan)
    x = np.asarray(x, float)
    for g_ in np.unique(grp):
        ix = np.where(grp == g_)[0]
        out[ix] = pd.Series(x[ix]).rank(pct=True).to_numpy()
    return out


def boot_ci(v, rng, n):
    v = np.asarray([x for x in v if np.isfinite(x)], float)
    if len(v) == 0:
        return float("nan"), float("nan"), float("nan")
    bs = [rng.choice(v, len(v)).mean() for _ in range(n)]
    return float(v.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def evaluate(args):
    R, D = DIRS["reports"], DIRS["docking_results"]
    if (R / "e224_result.json").exists() and not args.force_rescore:
        raise SystemExit("reports\\e224_result.json exists: E224 already evaluated (--force-rescore needs a logged reason)")
    jobs = pd.read_csv(JOBS)
    for site in ("pore_7CR2", "ctrl_7CR2", "vsd_7CR1"):
        f = D / f"e224_{site}_scores.csv"
        if f.exists():
            t = pd.read_csv(f)
            t = t[t["status"] == "ok"].drop_duplicates("compound_id").set_index("compound_id")["vina_score"]
            jobs[site] = jobs["compound_id"].map(t)
    if "pore_7CR2" not in jobs or "ctrl_7CR2" not in jobs:
        raise SystemExit("pore_7CR2 and ctrl_7CR2 scores are both needed (run dock for both sites)")
    ok = jobs["pore_7CR2"].notna() & jobs["ctrl_7CR2"].notna()
    frac = float(ok.mean())
    print(f"docked in pore and ctrl: {int(ok.sum())} of {len(jobs)} ({frac:.2f})")
    d = jobs[ok].reset_index(drop=True)
    mols = [Chem.MolFromSmiles(s_) for s_ in d["smiles"]]
    ha = np.array([m_.GetNumHeavyAtoms() for m_ in mols], float)
    logp = np.array([Crippen.MolLogP(m_) for m_ in mols])
    ser, y = d["series"].to_numpy(), (d["label"] == "A").to_numpy().astype(int)
    lab_ai = d["label"].to_numpy()
    pore, ctrl = -d["pore_7CR2"].to_numpy(float), -d["ctrl_7CR2"].to_numpy(float)
    resid = np.zeros(len(d))
    for s_ in np.unique(ser):
        ix = ser == s_
        Xs = np.c_[np.ones(ix.sum()), ctrl[ix], ha[ix]]
        beta, *_ = np.linalg.lstsq(Xs, pore[ix], rcond=None)
        resid[ix] = pore[ix] - Xs @ beta
    arms = {"LOGP": logp, "HA": ha, "PORE": pore, "PORE_LE": pore / ha, "DIFF": pore - ctrl, "RESID": resid}
    if "vsd_7CR1" in d and d["vsd_7CR1"].notna().mean() >= 0.8:
        arms["VSD"] = -d["vsd_7CR1"].fillna(d["vsd_7CR1"].median()).to_numpy(float)
    arms["COMBO"] = (rank_in(logp, ser) + rank_in(resid, ser)) / 2
    elig = [s_ for s_ in np.unique(ser) if ((ser == s_) & (y == 1)).sum() >= 5 and ((ser == s_) & (y == 0)).sum() >= 5]
    evalble = frac >= 0.80 and len(elig) >= 8
    per = {k: {} for k in arms}
    for s_ in elig:
        ix = ser == s_
        for k, v in arms.items():
            per[k][s_] = float(auc2(v[ix], lab_ai[ix], ["A"], ["I"]))
    rng = np.random.default_rng(224)
    print(f"{'series':26s} " + "  ".join(f"{k:8s}" for k in arms))
    for s_ in elig:
        print(f"{s_:26s} " + "  ".join(f"{per[k][s_]:8.3f}" for k in arms))
    res = dict(docked_fraction=frac, n_series=len(elig), evaluable=bool(evalble), per_series=per)
    summ = {}
    for k in arms:
        m, lo, hi = boot_ci(list(per[k].values()), rng, args.n_boot)
        summ[k] = (m, lo, hi)
        print(f"{k:8s} mean {m:.3f} [{lo:.3f}, {hi:.3f}]")
    res["summary"] = {k: list(v) for k, v in summ.items()}
    dif = np.array([per["COMBO"][s_] - per["LOGP"][s_] for s_ in elig])
    dm, dl, dh = boot_ci(dif, rng, args.n_boot)
    if not evalble:
        r1 = f"NOT EVALUABLE (docked {frac:.2f}, series {len(elig)})"
    elif dm >= 0.03 and dl > 0:
        r1 = "POCKET SIGNAL ADDS TO LOGP"
    elif dm <= -0.03 and dh < 0:
        r1 = "HARMS"
    elif dm >= 0.01:
        r1 = "WEAK GAIN"
    else:
        r1 = "NO GAIN"
    site = [k for k in ("RESID", "DIFF") if summ[k][0] >= 0.60 and summ[k][1] > 0.50]
    r2 = ("SITE-SPECIFIC SIGNAL ALONE (" + ", ".join(site) + ")") if (site and evalble) else "NOT SHOWN"
    hi_series = [s_ for s_ in elig if per["RESID"][s_] >= 0.65 or per["DIFF"][s_] >= 0.65]
    print(f"\nREADING 1 (as declared): COMBO - LOGP per series mean {dm:+.3f} [{dl:+.3f}, {dh:+.3f}] -> {r1}")
    print(f"READING 2 (as declared): {r2}")
    print(f"READING 3 (descriptive): series with RESID or DIFF >= 0.65: {hi_series}")
    res.update(reading1=r1, reading2=r2, combo_minus_logp=[dm, dl, dh], series_ge65=hi_series)
    pd.DataFrame({k: pd.Series(v) for k, v in per.items()}).to_csv(R / "e224_per_series.csv")
    (R / "e224_result.json").write_text(json.dumps(res, indent=1, default=float))
    print("wrote reports\\e224_per_series.csv, e224_result.json")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("prepare")
    d = sub.add_parser("dock")
    d.add_argument("--site", required=True, choices=["vsd_7CR1", "pore_7CR2", "ctrl_7CR2"])
    d.add_argument("--timing", type=int)
    d.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    e = sub.add_parser("evaluate")
    e.add_argument("--n-boot", type=int, default=5000)
    e.add_argument("--force-rescore", action="store_true")
    a = ap.parse_args()
    if a.cmd == "prepare":
        prepare()
    elif a.cmd == "dock":
        dock(a)
    else:
        evaluate(a)


if __name__ == "__main__":
    main()
