#!/usr/bin/env python
"""
E39b: random-removal controls for the label-cleaned C2 (declared in the log first).
D2 = BASE trained without the positives active in AID 1511 or 2648 (E39 gave +0.075 on G-C). Controls, 5 draws each:
  R   remove the same NUMBER of positives, chosen at random from all dev positives
  RT  remove random positives with the same thiocarbonyl composition as D2 (same count with / without a thiocarbonyl)
Evaluation: G-C only (46 novel ChEMBL openers vs 2,420 decoys; models see no ChEMBL data). Accept D2 only if D2 - R >= +0.02 and D2 - RT >= +0.02 (paired cluster-bootstrap
95 % CI above 0) AND D2's AUC exceeds the best of the five draws of each control. Otherwise E39's ACCEPT is overturned and plain C2 stays.
Needs transfer_chembl_test.py in the same folder and data/processed/hts_cross_labels.csv.
Usage: python scripts/label_cleaned_control.py [--workers 4] [--n-boot 2000] [--draws 5] [--quick]     (about 8 min)
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger

from common import DIRS, ensure_directories
from train_hts_models import compute_features
from transfer_chembl_test import GEN, NOVEL_SIM, SEED, boot_mean_diff, dev_features, fit, matrix, percentile_among, scaffold

RDLogger.DisableLog("rdApp.*")
MIN_GAIN = 0.02
THIO = Chem.MolFromSmarts("[#6]=[SX1]")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--draws", type=int, default=5)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    ensure_directories()
    P, R = DIRS["processed"], DIRS["reports"]
    cand = json.loads((R / "hts_final_candidate.json").read_text())
    if cand["candidate"] != "C2":
        raise SystemExit(f"Final candidate is {cand['candidate']}; this control is defined against plain C2.")
    par = dict(cand["params"])
    if a.quick:
        par["iters"] = min(par["iters"], 30)
    rng = np.random.default_rng(SEED)
    t0 = time.time()

    sp = pd.read_csv(P / "hts_split.csv")
    lab = pd.read_csv(P / "hts_cross_labels.csv")
    dev = sp[sp["split"] == "dev"].assign(cid=lambda d: d["cid"].astype(int)).merge(lab, on="cid", how="left").reset_index(drop=True)
    y = dev["label"].to_numpy().astype(int)
    cross = (dev["act_1511"].fillna(False) | dev["act_2648"].fillna(False)).to_numpy().astype(bool)
    thio = np.array([bool(m is not None and m.HasSubstructMatch(THIO)) for m in (Chem.MolFromSmiles(s) for s in dev["smiles_std"])])
    d2 = (y == 1) & cross
    pos = np.where(y == 1)[0]
    n_drop, n_thio, n_non = int(d2.sum()), int((d2 & thio).sum()), int((d2 & ~thio).sum())
    print(f"D2 removes {n_drop} positives ({n_thio} with a thiocarbonyl, {n_non} without); dev positives {len(pos)} (thiocarbonyl {int(thio[pos].sum())})")
    counts, desc = dev_features(dev, a.workers)
    keep = np.where((counts > 0).sum(axis=0) >= 10)[0]
    X = matrix(counts, desc, keep)

    bm = pd.read_csv(P / "kv7_benchmark_compounds.csv")
    bm = bm[bm["class"] == "opener_potent"].reset_index(drop=True)
    bm = bm[[Chem.MolFromSmiles(s) is not None if isinstance(s, str) else False for s in bm["smiles"]]].reset_index(drop=True)
    pos_fps = [GEN.GetFingerprint(Chem.MolFromSmiles(s)) for s in sp.loc[sp["label"] == 1, "smiles_std"] if Chem.MolFromSmiles(s) is not None]
    hts_scaf = {scaffold(s) for s in sp["smiles_std"]}
    sim = np.array([max(DataStructs.BulkTanimotoSimilarity(GEN.GetFingerprint(Chem.MolFromSmiles(s)), pos_fps)) for s in bm["smiles"]])
    new_scaf = np.array([scaffold(s) not in hts_scaf for s in bm["smiles"]])
    novel = bm[(sim < NOVEL_SIM) & new_scaf].reset_index(drop=True)
    ncl = np.array([scaffold(s) for s in novel["smiles"]])
    dcy = pd.read_csv(P / "kv7_decoys.csv")
    scol = "smiles" if "smiles" in dcy else "smiles_std"
    dcy = dcy[[Chem.MolFromSmiles(s) is not None for s in dcy[scol]]].reset_index(drop=True)
    pc_, pd_ = compute_features(list(novel["smiles"]), a.workers)
    dc_, dd_ = compute_features(list(dcy[scol]), a.workers)
    Xp, Xd = matrix(pc_, pd_, keep), matrix(dc_, dd_, keep)
    print(f"G-C: {len(novel)} novel openers in {len(set(ncl))} clusters, {len(dcy)} decoys")

    def gc(drop, label):
        m = fit(X[~drop], y[~drop], par)
        p = percentile_among(m.predict_proba(Xp)[:, 1], m.predict_proba(Xd)[:, 1])
        print(f"  {label}: G-C AUC {p.mean():.3f}  [{(time.time() - t0) / 60:.1f} min]")
        return p

    p_base = gc(np.zeros(len(dev), bool), "BASE")
    p_d2 = gc(d2, "D2")
    ctrl = {"R": [], "RT": []}
    thio_pos, non_pos = pos[thio[pos]], pos[~thio[pos]]
    for k in range(a.draws):
        r = np.random.default_rng(SEED + k)
        drop = np.zeros(len(dev), bool)
        drop[r.choice(pos, min(n_drop, len(pos)), replace=False)] = True
        ctrl["R"].append(gc(drop, f"R draw {k + 1}"))
        drop = np.zeros(len(dev), bool)
        drop[r.choice(thio_pos, min(n_thio, len(thio_pos)), replace=False)] = True
        drop[r.choice(non_pos, min(n_non, len(non_pos)), replace=False)] = True
        ctrl["RT"].append(gc(drop, f"RT draw {k + 1}"))

    print("\n== Summary (G-C AUC) ==")
    print(f"BASE {p_base.mean():.3f}   D2 {p_d2.mean():.3f}")
    verdict_ok, out = True, {"base": float(p_base.mean()), "D2": float(p_d2.mean())}
    for name, arrs in ctrl.items():
        aucs = [p.mean() for p in arrs]
        mean_p = np.mean(arrs, axis=0)
        d, ci = boot_mean_diff(p_d2, mean_p, ncl, a.n_boot, rng)
        ok = d >= MIN_GAIN and ci[0] > 0 and p_d2.mean() > max(aucs)
        verdict_ok &= ok
        out[name] = {"aucs": [float(x) for x in aucs], "D2_minus_mean": [d, *ci], "passes": bool(ok)}
        print(f"{name}: draws {', '.join(f'{x:.3f}' for x in aucs)} (mean {np.mean(aucs):.3f}); D2 - {name} {d:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}]; "
              f"D2 above every draw: {'YES' if p_d2.mean() > max(aucs) else 'NO'} -> {'passes' if ok else 'FAILS'}")
    print("\n== PRE-DECLARED VERDICT ==")
    verdict = "D2 survives both controls: ACCEPT as a new candidate (no wet-lab validation)" if verdict_ok else "D2 FAILS a control: E39's ACCEPT is overturned, plain C2 stays"
    print(verdict)
    out["verdict"], out["quick"] = verdict, a.quick
    (R / "label_cleaned_control.json").write_text(json.dumps(out, indent=2))
    print("Saved reports/label_cleaned_control.json")


if __name__ == "__main__":
    main()
