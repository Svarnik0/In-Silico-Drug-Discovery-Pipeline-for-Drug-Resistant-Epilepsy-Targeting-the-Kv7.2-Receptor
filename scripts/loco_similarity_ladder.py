#!/usr/bin/env python
"""
E66b: similarity ladder for the E66 result. Declared in docs/experiment_log.md BEFORE this script was run.
Same L2 and CTRL as E66 (frozen C2, source column, style-balanced MEDCHEM negatives, CTRL pseudo-positives, --seeds draws), same M2 decoys on the MLSMR pool (drawn once per held-out set), same metric and gates.
Only the exclusion of external training positives changes: those with max Tanimoto >= t to any held-out positive are removed, t in 0.45, 0.35, 0.25 (E66: 0.60).
Cell PASS = L2 - BASE >= +0.03 (lower bound > 0) AND L2 - CTRL >= +0.02 (lower bound > 0), with the matching check B0 plain in [0.42, 0.58]. Cells with < 20 retained external positives: no reading (Biohaven exempt, descriptive).
Per company: ROBUST (all readable cells pass) / VANISHES (t = 0.45 passes, a lower t fails) / FAILS EARLY (t = 0.45 fails) / NO READING. Overall: both ROBUST -> gain survives removal of related chemotypes; otherwise related-chemotype transfer.
Usage: python scripts/loco_similarity_ladder.py [--workers 4] [--n-boot 5000] [--seeds 3] [--thresholds 0.45,0.35,0.25] [--quick]     (about 36 fits; allow roughly an hour)
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from chem_utils import standardize
from chembl_variant_eval import FILES, addcol, load_smiles, vstack
from common import DIRS, ensure_directories
from company_eval import butina, share
from gc_v2_decoys import props
from icagen_eval import MG, PASSED, boot, col, cw_mean
from train_hts_models import compute_features
from transfer_chembl_test import SEED, dev_features, fit, matrix

RDLogger.DisableLog("rdApp.*")


def match_idx(zp, zm, bm, bp, k, ncand, avail, rng=None, random_top=None):
    """for each positive (hardest first): among the ncand nearest AVAILABLE pool compounds in z-space, take the k closest in B0 value (or, if random_top, one random of the random_top nearest); disjoint."""
    avail = avail.copy()
    nn = np.array([np.linalg.norm(zm[avail] - zp[i], axis=1).min() for i in range(len(zp))])
    out = {}
    for i in np.argsort(-nn):
        d = np.linalg.norm(zm - zp[i], axis=1)
        d[~avail] = np.inf
        cand = np.argsort(d)[:max(ncand, k)]
        if random_top:
            idx = rng.choice(cand[:random_top], k, replace=False)
        else:
            idx = cand[np.argsort(np.abs(bm[cand] - bp[i]))[:k]]
        avail[idx] = False
        out[int(i)] = idx
    return out, avail


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--thresholds", default="0.45,0.35,0.25")
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    ensure_directories()
    P, R = DIRS["processed"], DIRS["reports"]
    par = dict(json.loads((R / "hts_final_candidate.json").read_text())["params"])
    if a.quick:
        par["iters"] = min(par["iters"], 30)
    rng = np.random.default_rng(SEED)
    sp = pd.read_csv(P / "hts_split.csv")
    dev = sp[sp["split"] == "dev"].reset_index(drop=True)
    y = dev["label"].to_numpy().astype(int)
    counts, desc = dev_features(dev, a.workers)
    keep = np.where((counts > 0).sum(axis=0) >= 10)[0]
    X = matrix(counts, desc, keep)
    scal = StandardScaler().fit(props(dev["smiles_std"]))
    b0 = LogisticRegression(max_iter=2000, class_weight="balanced").fit(scal.transform(props(dev["smiles_std"])), y)
    b0s = lambda smi: b0.decision_function(scal.transform(props(list(smi))))

    # ---------------- companies ----------------
    c = pd.read_csv(R / "bindingdb_candidates.csv", dtype=str, keep_default_na=False)
    src, smi = col(c, "source"), col(c, "smiles", "bindingdb_smiles", "smiles_std")
    c = c[c[src].isin(PASSED)]
    if "new_positive" in c.columns:
        c = c[c["new_positive"].str.lower().isin(["true", "1", "yes"])]
    icagen = list(c[c[smi].map(lambda s: Chem.MolFromSmiles(s) is not None)][smi].drop_duplicates())
    ang, ang_set = [], []
    for n_, f in FILES.items():
        lst = load_smiles(R / f)
        ang += lst
        ang_set += [n_] * len(lst)
    ang_set = np.array(ang_set)
    bh_path = R / "e54_s4_parsed_novel.csv"
    if bh_path.exists():
        bio = load_smiles(bh_path)
    else:
        d = pd.read_csv(R / "e54_s4_parsed.csv", dtype=str, keep_default_na=False)
        d = d[pd.to_numeric(d["ec50_uM"], errors="coerce") <= 1.0]
        bio = [s for s in d["smiles"] if Chem.MolFromSmiles(s) is not None]
    print(f"Companies: Icagen {len(icagen)}, Angelini {len(ang)} (" + ", ".join(f"{n} {int((ang_set == n).sum())}" for n in FILES) + f"), Biohaven {len(bio)}")

    # ---------------- pools ----------------
    mls = []
    for s in pd.read_csv(P / "hts_unused_inactives.csv")["smiles"]:
        m_ = standardize(s)
        if m_ is not None:
            mls.append(Chem.MolToSmiles(m_))
    locked = [x for x in sp.loc[(sp["split"] == "locked") & (sp["label"] == 0), "smiles_std"] if isinstance(x, str) and Chem.MolFromSmiles(x) is not None]
    mls = list(dict.fromkeys(mls + locked))
    raw = pd.read_csv(P / "e63_medchem_pool.csv")
    hts_fp = [MG.GetFingerprint(Chem.MolFromSmiles(s)) for s in sp.loc[sp["label"] == 1, "smiles_std"] if isinstance(s, str) and Chem.MolFromSmiles(s) is not None]
    bmk = pd.read_csv(P / "kv7_benchmark_compounds.csv")
    guard = hts_fp + [MG.GetFingerprint(Chem.MolFromSmiles(s)) for s in bmk["smiles"] if isinstance(s, str) and Chem.MolFromSmiles(s) is not None] + [MG.GetFingerprint(Chem.MolFromSmiles(s)) for s in icagen + ang + bio]
    med = []
    for s in raw["smiles"].dropna():
        m_ = standardize(s)
        if m_ is None or not (12 <= m_.GetNumHeavyAtoms() <= 50):
            continue
        if max(DataStructs.BulkTanimotoSimilarity(MG.GetFingerprint(m_), guard)) >= 0.50:
            continue
        med.append(Chem.MolToSmiles(m_))
    med = list(dict.fromkeys(med))
    print(f"MLSMR pool {len(mls)}, MEDCHEM pool {len(med)}")
    mls_props, med_props = props(mls), props(med)
    mls_b, med_b = b0s(mls), b0s(med)
    mc, md = compute_features(mls, a.workers)
    Xmls = matrix(mc, md, keep)
    mc, md = compute_features(med, a.workers)
    Xmed = matrix(mc, md, keep)
    sc_all = StandardScaler().fit(np.vstack([props(icagen + ang + bio), mls_props, med_props]))
    z_med, z_mls = sc_all.transform(med_props), sc_all.transform(mls_props)

    def feats(smiles):
        cc, dd = compute_features(list(smiles), a.workers)
        return matrix(cc, dd, keep)

    def block(ext_smiles, kind, seed=0):
        """external training block: returns (X_block, y_block). kind: 'L1' positives only, 'L2' positives + matched MEDCHEM negatives, 'CTRL' pseudo-positives + matched negatives"""
        zp, bp = sc_all.transform(props(ext_smiles)), b0s(ext_smiles)
        avail = np.ones(len(med), bool)
        if kind == "CTRL":
            r = np.random.default_rng(SEED + 7 * seed)
            pseudo, avail = match_idx(zp, z_med, med_b, bp, 1, 20, avail, rng=r, random_top=20)
            pidx = np.array([pseudo[i][0] for i in range(len(ext_smiles))])
            Xp, bz, bbp = Xmed[pidx], z_med[pidx], med_b[pidx]
        else:
            Xp, bz, bbp = feats(ext_smiles), zp, bp
        if kind == "L1":
            return Xp, np.ones(Xp.shape[0], int)
        negs, _ = match_idx(bz, z_med, med_b, bbp, 20, 200, avail)
        nidx = np.concatenate([negs[i] for i in range(len(bz))])
        Xb = vstack(Xp, Xmed[nidx])
        return Xb, np.r_[np.ones(Xp.shape[0], int), np.zeros(len(nidx), int)]

    def train(Xb, yb):
        Xa = vstack(addcol(X, np.zeros(len(y))), addcol(Xb, np.ones(Xb.shape[0])))
        m = fit(Xa, np.concatenate([y, yb]), par)
        return lambda Xm: m.predict_proba(addcol(Xm, np.zeros(Xm.shape[0])))[:, 1]

    thresholds = [float(x) for x in a.thresholds.split(",")]
    base = fit(X, y, par)
    base_pool = base.predict_proba(Xmls)[:, 1]
    lab_a, off = [], 0
    for n_ in FILES:
        lst = [s_ for s_, t_ in zip(ang, ang_set) if t_ == n_]
        if lst:
            lb, _ = butina(lst)
            lab_a += list(lb + off)
            off += int(lb.max()) + 1
    lab_a = np.array(lab_a)
    folds = {"Icagen": (icagen, butina(icagen)[0], ang, None, True), "Angelini": (ang, lab_a, icagen, ang_set, True), "Biohaven": (bio, butina(bio)[0], icagen + ang, None, False)}
    out, status = {}, {}
    for name, (held, labels, ext, setof, gated) in folds.items():
        hfp = [MG.GetFingerprint(Chem.MolFromSmiles(s_)) for s_ in held]
        efp = [MG.GetFingerprint(Chem.MolFromSmiles(s_)) for s_ in ext]
        hmax = np.array([max(DataStructs.BulkTanimotoSimilarity(f, efp)) for f in hfp])
        emax = np.array([max(DataStructs.BulkTanimotoSimilarity(f, hfp)) for f in efp])
        q = np.percentile(hmax, [25, 50, 75])
        print(f"\n== {name}: held out {len(held)} positives ({len(np.unique(labels))} series), external {len(ext)} ==")
        print(f"max Tanimoto of each held-out positive to the external positives: quartiles {q[0]:.2f} / {q[1]:.2f} / {q[2]:.2f}; share >= 0.60 {np.mean(hmax >= 0.60):.2f}, >= 0.45 {np.mean(hmax >= 0.45):.2f}, >= 0.35 {np.mean(hmax >= 0.35):.2f}, >= 0.25 {np.mean(hmax >= 0.25):.2f}")
        print("external positives retained: " + ", ".join(f"t {t:.2f}: {int(np.sum(emax < t))}" for t in [0.60] + thresholds))
        pb = b0s(held)
        own, _ = match_idx(sc_all.transform(props(held)), z_mls, mls_b, pb, 50, 300, np.ones(len(mls), bool))
        Xh = feats(held)
        idx_all = np.arange(len(held))
        shares = lambda sc_, ps_: np.array([share(sc_[i], ps_[own[i]]) for i in idx_all])
        per_base, per_b0 = shares(base.predict_proba(Xh)[:, 1], base_pool), shares(pb, mls_b)
        plain = float(per_b0.mean())
        ok = 0.42 <= plain <= 0.58
        unit, passing = idx_all, None
        if not ok and setof is not None:
            passing = [n_ for n_ in FILES if (setof == n_).any() and 0.42 <= per_b0[setof == n_].mean() <= 0.58]
            unit = np.where(np.isin(setof, passing))[0] if passing else None
        print(f"BASE cw-AUC {cw_mean(per_base, labels, idx_all):.3f}; matching B0 plain {plain:.3f} " + ("ok" if ok else f"FAILED; gated unit = sets {passing}" if setof is not None else "FAILED"))
        cells = {}
        for t in thresholds:
            keep_ext = [s_ for s_, e in zip(ext, emax) if e < t]
            cell = {"retained": len(keep_ext)}
            if len(keep_ext) < 20 and gated:
                print(f"t {t:.2f}: retained {len(keep_ext)} < 20: too few, no reading")
                cell["reading"] = "too few"
                cells[t] = cell
                continue
            if len(keep_ext) < 5:
                print(f"t {t:.2f}: retained {len(keep_ext)}: nothing to train on")
                cell["reading"] = "too few"
                cells[t] = cell
                continue
            f2 = train(*block(keep_ext, "L2"))
            per2 = shares(f2(Xh), f2(Xmls))
            cs = []
            for sd in range(a.seeds):
                fc = train(*block(keep_ext, "CTRL", sd))
                cs.append(shares(fc(Xh), fc(Xmls)))
            perc = np.mean(cs, axis=0)
            ix = unit if (gated and unit is not None) else (idx_all if not gated else None)
            if ix is None:
                cell["reading"] = "no verdict (matching)"
                cells[t] = cell
                continue
            r = {}
            for nm, v, w in (("L2-BASE", per2, per_base), ("L2-CTRL", per2, perc)):
                r[nm] = cw_mean(v - w, labels, ix)
                r[nm + "_ci"] = boot(v, labels, ix, a.n_boot, rng, w=w)
            ga = r["L2-BASE"] >= 0.03 and r["L2-BASE_ci"][0] > 0
            gb = r["L2-CTRL"] >= 0.02 and r["L2-CTRL_ci"][0] > 0
            cell.update(r)
            cell["L2"], cell["CTRL"], cell["BASE"] = cw_mean(per2, labels, ix), cw_mean(perc, labels, ix), cw_mean(per_base, labels, ix)
            cell["reading"] = ("PASS" if (ga and gb) else "FAIL") if gated else "descriptive"
            print(f"t {t:.2f}: retained {len(keep_ext)}  BASE {cell['BASE']:.3f}  L2 {cell['L2']:.3f}  CTRL {cell['CTRL']:.3f}   L2-BASE {r['L2-BASE']:+.3f} [{r['L2-BASE_ci'][0]:+.3f}, {r['L2-BASE_ci'][1]:+.3f}]   L2-CTRL {r['L2-CTRL']:+.3f} [{r['L2-CTRL_ci'][0]:+.3f}, {r['L2-CTRL_ci'][1]:+.3f}]   -> {cell['reading']}")
            cells[t] = cell
        out[name] = {"b0_plain": plain, "matching_ok": bool(ok), "passing_sets": passing, "cells": {str(k): v for k, v in cells.items()}, "hmax_quartiles": q.tolist()}
        if gated:
            readable = [cells[t] for t in thresholds if cells[t]["reading"] in ("PASS", "FAIL")]
            first = cells[thresholds[0]]["reading"] if thresholds else "too few"
            if unit is None:
                st = "NO READING (matching)"
            elif first not in ("PASS", "FAIL"):
                st = "NO READING (first cell not readable)"
            elif first == "FAIL":
                st = "FAILS EARLY"
            elif all(c["reading"] == "PASS" for c in readable):
                st = "ROBUST"
            else:
                st = "VANISHES"
            status[name] = st
            out[name]["status"] = st

    print("\n== PRE-DECLARED READINGS ==")
    for k_, v_ in status.items():
        print(f"{k_}: {v_}")
    vals = list(status.values())
    if vals and all(v_ == "ROBUST" for v_ in vals) and len(vals) == 2:
        ov = "the gain survives removal of related chemotypes (still not proof of novel-chemotype generalisation: Biohaven is descriptive and tiny)"
    elif any(v_ in ("VANISHES", "FAILS EARLY") for v_ in vals):
        ov = "the E66 gain is related-chemotype transfer and is not evidence of generalisation"
    else:
        ov = "inconclusive"
    print(f"Overall: {ov}")
    out["overall"] = ov
    (R / "loco_similarity_ladder.json").write_text(json.dumps(out, indent=2, default=float))
    print("Saved reports/loco_similarity_ladder.json")


if __name__ == "__main__":
    main()
