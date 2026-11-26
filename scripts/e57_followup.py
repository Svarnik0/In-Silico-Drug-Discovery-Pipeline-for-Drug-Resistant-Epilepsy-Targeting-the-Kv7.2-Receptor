#!/usr/bin/env python
"""
E57 follow-ups (POST HOC: asked for after the E57 result; gates written in docs/experiment_log.md before any of this is run). Descriptive, no model, no HTS use.

 make-control-box   builds a CONTROL box on the pore_7CR2 receptor, away from both real sites, with a similar number of receptor atoms (+-20 %, widened to +-35 % if none),
                    and registers it as site 'ctrl_7CR2' (writes docking/receptors/ctrl_7CR2_box.json and copies pore_7CR2_receptor.pdbqt to ctrl_7CR2_receptor.pdbqt).
                    Then dock the same 484 compounds:  python scripts/vsd_dock_icagen.py dock --site ctrl_7CR2
 evaluate-control   cluster-weighted AUC in the control box and paired difference pore - control, with the declared reading (pocket-independence).
 existing-scores    no new docking. (1) Spearman correlation of the vsd and pore scores, (2) AUC of simple descriptors alone and of docking after removing them,
                    (3) is the positive-vs-decoy difference detectable from structure alone (library style), and does docking track it.

Declared readings (fixed before running):
 CONTROL   C = control-box cw-AUC:  POCKET-INDEPENDENT if C >= 0.70;  POCKET-DEPENDENT if C <= 0.60 AND pore - C >= 0.15 with the paired bootstrap lower bound > 0;  else INCONCLUSIVE.
 SCORES    SAME RANKING if Spearman(vsd, pore; all compounds) >= 0.85.
           DESCRIPTOR-REDUCIBLE if the best single-descriptor cw-AUC (either direction) >= 0.70 OR the cw-AUC of the docking score after regressing out the descriptor panel
           (fit on decoys only) is < 0.60 for BOTH receptors; else NOT REDUCIBLE (docking carries information beyond these descriptors).
 STYLE     leave-one-series-out classifier on Morgan counts + RDKit descriptors, positives vs decoys, cw-AUC: STRONG >= 0.90, MODERATE 0.75-0.90, WEAK < 0.75 (as D2b).
           STYLE-EXPLAINED if Spearman(style score, docking score) >= 0.5 for both receptors AND the docking cw-AUC after regressing out the style score (fit on decoys only) is < 0.60
           for both receptors; else NOT STYLE-EXPLAINED.
Every statement carries: 2 source families, one programme; 8 series, one holds 55 of 80 positives.
Usage:  python scripts/e57_followup.py make-control-box | evaluate-control | existing-scores
"""
from __future__ import annotations

import argparse
import json
import shutil

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdFingerprintGenerator, rdMolDescriptors
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler

from common import DIRS
from company_eval import share
from icagen_eval import boot, cw_mean

RDLogger.DisableLog("rdApp.*")
JOBS = DIRS["processed"] / "e57_jobs.csv"
RES = DIRS["docking_results"]
REC = DIRS["docking_receptors"]
HALO = Chem.MolFromSmarts("[F,Cl,Br,I]")
AMIDE = Chem.MolFromSmarts("C(=O)[NX3]")


def scores(site):
    f = RES / f"e57_{site}_scores.csv"
    if not f.exists():
        raise SystemExit(f"{f} missing: dock {site} first.")
    t = pd.read_csv(f).query("status == 'ok'").drop_duplicates("compound_id").set_index("compound_id")["vina_score"]
    return -t                                                      # higher = better


def simple_desc(smiles):
    rows = []
    for s in smiles:
        m = Chem.MolFromSmiles(s)
        rows.append({"heavy_atoms": m.GetNumHeavyAtoms(), "mol_wt": Descriptors.MolWt(m), "logP": Descriptors.MolLogP(m), "TPSA": rdMolDescriptors.CalcTPSA(m),
                     "HBD": rdMolDescriptors.CalcNumHBD(m), "HBA": rdMolDescriptors.CalcNumHBA(m), "rot_bonds": rdMolDescriptors.CalcNumRotatableBonds(m),
                     "aromatic_rings": rdMolDescriptors.CalcNumAromaticRings(m), "rings": rdMolDescriptors.CalcNumRings(m),
                     "halogens": len(m.GetSubstructMatches(HALO)), "fsp3": rdMolDescriptors.CalcFractionCSP3(m), "amides": len(m.GetSubstructMatches(AMIDE)),
                     "heteroatoms": rdMolDescriptors.CalcNumHeteroatoms(m)})
    return pd.DataFrame(rows)


def cw(act_scores, dec_scores, ncl, n_boot, rng):
    per = share(act_scores, dec_scores)
    idx = np.arange(len(per))
    lo, hi = boot(per, ncl, idx, n_boot, rng)
    return per, cw_mean(per, ncl, idx), lo, hi


def make_control_box():
    pdb = REC / "pore_7CR2_receptor.pdb"
    xyz = np.array([[float(ln[30:38]), float(ln[38:46]), float(ln[46:54])] for ln in pdb.read_text().splitlines()
                    if ln.startswith("ATOM") and ln[76:78].strip() not in ("H", "D")])
    real = json.loads((REC / "pore_7CR2_box.json").read_text())
    vsd = json.loads((REC / "vsd_7CR1_box.json").read_text())
    c_real, c_vsd, size = np.array(real["center"]), np.array(vsd["center"]), float(real["size"][0])
    half = size / 2

    def count(c):
        return int((np.abs(xyz - c) <= half).all(axis=1).sum())

    n_real = count(c_real)
    print(f"receptor heavy atoms {len(xyz)}; real pore box: {n_real} atoms; distance pore box - vsd box centre {np.linalg.norm(c_real - c_vsd):.1f} A")
    lo, hi = xyz.min(axis=0), xyz.max(axis=0)
    grid = np.array([[x, y, z] for x in np.arange(lo[0], hi[0], 3.0) for y in np.arange(lo[1], hi[1], 3.0) for z in np.arange(lo[2], hi[2], 3.0)])
    nearest = np.array([np.linalg.norm(xyz - g, axis=1).min() for g in grid])
    d_real, d_vsd = np.linalg.norm(grid - c_real, axis=1), np.linalg.norm(grid - c_vsd, axis=1)
    cnt = np.array([count(g) for g in grid])
    for tol in (0.20, 0.35):
        ok = (d_real >= 25) & (d_vsd >= 25) & (nearest >= 3.0) & (np.abs(cnt - n_real) <= tol * n_real)
        if ok.any():
            break
    else:
        raise SystemExit("No control box satisfies the criteria; send me this output.")
    cand = np.where(ok)[0]
    best = cand[np.lexsort((-np.minimum(d_real[cand], d_vsd[cand]), np.abs(cnt[cand] - n_real)))][0]
    c = grid[best]
    box = {"site": "ctrl_7CR2", "pdb_id": "7CR2", "ligand": "none (control)", "center": [round(float(v), 3) for v in c], "size": real["size"],
           "note": f"CONTROL box on the pore_7CR2 receptor: {cnt[best]} receptor atoms (real pore box {n_real}), {d_real[best]:.1f} A from the pore box, {d_vsd[best]:.1f} A from the vsd box, "
                   f"nearest receptor atom {nearest[best]:.1f} A, tolerance +-{int(tol * 100)} %"}
    (REC / "ctrl_7CR2_box.json").write_text(json.dumps(box, indent=2))
    shutil.copyfile(REC / "pore_7CR2_receptor.pdbqt", REC / "ctrl_7CR2_receptor.pdbqt")
    print(box["note"])
    print(f"candidates satisfying the criteria: {len(cand)}; wrote ctrl_7CR2_box.json and ctrl_7CR2_receptor.pdbqt")
    print("Next: python scripts/vsd_dock_icagen.py dock --site ctrl_7CR2")


def load_sets():
    jobs = pd.read_csv(JOBS)
    return jobs[jobs.kind == "active"].reset_index(drop=True), jobs[jobs.kind == "decoy"].reset_index(drop=True)


def evaluate_control(n_boot=5000):
    act, dec = load_sets()
    ncl, rng = act["series"].to_numpy(), np.random.default_rng(2026)
    s = {k: scores(k) for k in ["pore_7CR2", "ctrl_7CR2"]}
    miss = [k for k in s if not set(act.compound_id).issubset(s[k].index) or not set(dec.compound_id).issubset(s[k].index)]
    if miss:
        print(f"WARNING: not every compound docked in {miss}; reading is not valid until they are.")
    per, res = {}, {}
    for k in s:
        per[k], m, lo, hi = cw(s[k].reindex(act.compound_id).to_numpy(), s[k].reindex(dec.compound_id).dropna().to_numpy(), ncl, n_boot, rng)
        res[k] = (m, lo, hi)
        print(f"{k:12s} cw-AUC {m:.3f} [{lo:.3f}, {hi:.3f}]")
    idx = np.arange(len(act))
    dlo, dhi = boot(per["pore_7CR2"], ncl, idx, n_boot, rng, w=per["ctrl_7CR2"])
    diff = res["pore_7CR2"][0] - res["ctrl_7CR2"][0]
    print(f"pore - control {diff:+.3f} [{dlo:+.3f}, {dhi:+.3f}]")
    C = res["ctrl_7CR2"][0]
    reading = "POCKET-INDEPENDENT" if C >= 0.70 else "POCKET-DEPENDENT" if (C <= 0.60 and diff >= 0.15 and dlo > 0) else "INCONCLUSIVE"
    print(f"\n== DECLARED READING (control) == {reading}   (2 source families, one programme; 8 series, one holds 55 of 80)")
    (DIRS["reports"] / "e57_control.json").write_text(json.dumps({"reading": reading, "pore": res["pore_7CR2"], "control": res["ctrl_7CR2"], "diff": [diff, dlo, dhi]}, indent=2))


def existing_scores(n_boot=5000):
    act, dec = load_sets()
    allj = pd.concat([act, dec]).reset_index(drop=True)
    ncl, rng = act["series"].to_numpy(), np.random.default_rng(2026)
    s = {k: scores(k) for k in ["vsd_7CR1", "pore_7CR2"]}
    ids = allj.compound_id
    # (1) agreement of the two receptors
    rho_all = spearmanr(s["vsd_7CR1"].reindex(ids), s["pore_7CR2"].reindex(ids), nan_policy="omit")[0]
    rho_act = spearmanr(s["vsd_7CR1"].reindex(act.compound_id), s["pore_7CR2"].reindex(act.compound_id), nan_policy="omit")[0]
    rho_dec = spearmanr(s["vsd_7CR1"].reindex(dec.compound_id), s["pore_7CR2"].reindex(dec.compound_id), nan_policy="omit")[0]
    print(f"== (1) Spearman vsd vs pore score: all {rho_all:.3f}; actives {rho_act:.3f}; decoys {rho_dec:.3f}")
    print(f"   declared reading: {'SAME RANKING' if rho_all >= 0.85 else 'DIFFERENT RANKING'} (threshold 0.85)")

    # (2) simple descriptors
    D = simple_desc(allj["smiles"])
    Da, Dd = D.iloc[: len(act)].reset_index(drop=True), D.iloc[len(act):].reset_index(drop=True)
    print(f"\n== (2) cluster-weighted AUC of one simple descriptor alone (positives vs decoys; below 0.5 means LOWER in positives; the best-descriptor rule uses max(AUC, 1 - AUC))")
    best = 0.0
    for c in D.columns:
        per = share(Da[c].to_numpy(float), Dd[c].to_numpy(float))
        m = cw_mean(per, ncl, np.arange(len(per)))
        best = max(best, m, 1 - m)
        print(f"   {c:15s} {m:.3f}  ({'higher in positives' if m >= 0.5 else 'lower in positives'})")
    res = {}
    for k in s:
        a, d = s[k].reindex(act.compound_id).to_numpy(), s[k].reindex(dec.compound_id).to_numpy()
        z = StandardScaler().fit(Dd)
        lr = LinearRegression().fit(z.transform(Dd), d)
        ra, rd = a - lr.predict(z.transform(Da)), d - lr.predict(z.transform(Dd))
        raw = cw_mean(share(a, d), ncl, np.arange(len(a)))
        resid = cw_mean(share(ra, rd), ncl, np.arange(len(a)))
        le = cw_mean(share(a / Da["heavy_atoms"].to_numpy(), d / Dd["heavy_atoms"].to_numpy()), ncl, np.arange(len(a)))
        res[k] = resid
        print(f"   {k}: raw cw-AUC {raw:.3f}; per-heavy-atom (ligand efficiency) {le:.3f}; after regressing out the descriptor panel (fit on decoys) {resid:.3f}")
    red = best >= 0.70 or all(v < 0.60 for v in res.values())
    print(f"   best single descriptor {best:.3f}; declared reading: {'DESCRIPTOR-REDUCIBLE' if red else 'NOT REDUCIBLE (docking carries information beyond these descriptors)'}")

    # (3) library style
    print("\n== (3) is positive-vs-decoy detectable from structure alone (leave-one-series-out)")
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)
    feats = []
    for smi in allj["smiles"]:
        m = Chem.MolFromSmiles(smi)
        fp = np.array(list(gen.GetCountFingerprintAsNumPy(m)), float)
        dsc = np.array([f(m) for _, f in Descriptors._descList], float)
        feats.append(np.concatenate([fp, np.nan_to_num(dsc, nan=0.0, posinf=0.0, neginf=0.0).clip(-1e6, 1e6)]))
    X, y, grp = np.array(feats), (allj.kind == "active").astype(int).to_numpy(), allj["series"].to_numpy()
    oof = np.zeros(len(allj))
    for g in np.unique(grp):
        te = grp == g
        clf = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.08, random_state=1).fit(X[~te], y[~te])
        oof[te] = clf.predict_proba(X[te])[:, 1]
    sa, sd = oof[: len(act)], oof[len(act):]
    sty = cw_mean(share(sa, sd), ncl, np.arange(len(sa)))
    band = "STRONG" if sty >= 0.90 else "MODERATE" if sty >= 0.75 else "WEAK"
    print(f"   structure-only classifier cw-AUC {sty:.3f} -> {band} style signal (the 8 matched properties alone gave 0.545 on this set)")
    tracks, res2 = {}, {}
    for k in s:
        a, d = s[k].reindex(act.compound_id).to_numpy(), s[k].reindex(dec.compound_id).to_numpy()
        rho = spearmanr(np.concatenate([a, d]), oof, nan_policy="omit")[0]
        lr = LinearRegression().fit(sd.reshape(-1, 1), d)
        resid = cw_mean(share(a - lr.predict(sa.reshape(-1, 1)), d - lr.predict(sd.reshape(-1, 1))), ncl, np.arange(len(a)))
        tracks[k], res2[k] = rho, resid
        print(f"   {k}: Spearman(style score, docking score) {rho:.3f}; docking cw-AUC after regressing out the style score {resid:.3f}")
    expl = all(v >= 0.5 for v in tracks.values()) and all(v < 0.60 for v in res2.values())
    print(f"   declared reading: {'STYLE-EXPLAINED' if expl else 'NOT STYLE-EXPLAINED'}   (2 source families, one programme; 8 series, one holds 55 of 80)")
    (DIRS["reports"] / "e57_existing_scores.json").write_text(json.dumps({"spearman_all": rho_all, "best_descriptor": best, "descriptor_resid": res, "style_cwauc": sty,
                                                                       "style_tracks": tracks, "style_resid": res2}, indent=2, default=float))
    print("\nSaved reports/e57_existing_scores.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["make-control-box", "evaluate-control", "existing-scores"])
    ap.add_argument("--n-boot", type=int, default=5000)
    a = ap.parse_args()
    {"make-control-box": make_control_box, "evaluate-control": lambda: evaluate_control(a.n_boot), "existing-scores": lambda: existing_scores(a.n_boot)}[a.cmd]()
