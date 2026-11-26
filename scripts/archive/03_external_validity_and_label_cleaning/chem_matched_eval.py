#!/usr/bin/env python
"""
E60 (declared in docs/experiment_log.md BEFORE this script is run): do the C2 results on patent positives survive decoys that are matched on CHEMISTRY as well as on the 8 properties?
E57 showed that the Icagen positives differ from the matched MLSMR decoys in amide, ring, sp3 and halogen content (single descriptors 0.69-0.75 cluster-weighted AUC, a structure-only classifier 1.000)
although the 8 matched properties give only 0.545. This script matches on the 8 properties PLUS those four counts and asks whether the earlier verdicts change.
Nothing is retrained beyond the E54d procedure (C2 fitted on the 60 % dev rows only; locked rows unused).
Sets, each scored against ITS OWN decoys (disjoint across sets): icagen (new positives of the 2 passed patents), s2 (Angelini amides), s3, s5a, s5b (*_parsed_novel.csv); a missing file is skipped and named.
Matching: z-scored 8 properties + amide count + ring count + fsp3 + halogen count; hardest positive first; each positive takes its 50 nearest unused pool molecules (pool = unused AID 2239 inactives
+ locked-split negatives); the rungs k = 50, 20, 10 use the nearest k of those.
Adequacy (declared, per set and rung): (A1) B0 plain AUC <= 0.58; (A2) each of 13 simple descriptors (heavy atoms, mol weight, logP, TPSA, HBD, HBA, rotatable bonds, aromatic rings, rings, halogens,
fsp3, amides, heteroatoms) has a cluster-weighted AUC positives-vs-set-decoys in [0.35, 0.65]. The FIRST rung that meets both is used for that set; if no rung does: NO VERDICT, 'the pool cannot supply chemistry-matched decoys'.
Verdict on an adequate set with >= 6 series (the earlier rule, unchanged): GENERALISES if C2 >= 0.65 AND lower bound > 0.5 AND lower bound without the largest series > 0.5 AND C2 - B0 >= 0.10;
FAILS if C2 < 0.55; otherwise INCONCLUSIVE. A set with < 6 series gets 'descriptive, no verdict'. Reported beside the earlier numbers (Icagen 0.678, E53d; Angelini amides 0.747, E54b; S3 0.613, E54d),
which are NOT directly comparable (different decoys); the comparison is of the verdict and of the direction, not of a difference.
Descriptive extras at the chosen rung: NN baseline (max Tanimoto to the dev HTS positives), structure-only leave-one-series-out classifier band (STRONG >= 0.90, MODERATE 0.75-0.90, WEAK < 0.75).
Writes reports/chem_matched_eval.json and data/processed/e60_jobs.csv (Icagen actives + chosen-rung decoys, for an optional docking re-run; docking is NOT run here).
Usage: python scripts/chem_matched_eval.py [--workers 4] [--n-boot 3000] [--quick]
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from rdkit.Chem import Descriptors, rdFingerprintGenerator

from angelini_eval import FILES, load
from chem_utils import standardize
from common import DIRS, ensure_directories
from company_eval import butina, share
from e57_followup import simple_desc
from gc_v2_decoys import props
from icagen_eval import MG, PASSED, boot, col, cw_mean
from train_hts_models import compute_features
from transfer_chembl_test import SEED, dev_features, fit, matrix

RDLogger.DisableLog("rdApp.*")
RUNGS = [50, 20, 10]
EXTRA = ["amides", "rings", "fsp3", "halogens"]
REF = {"icagen": "0.678 (E53d)", "s2": "0.747 (E54b)", "s3": "0.613 (E54d)"}


def audit(Dpos, Ddec, ncl):
    """cluster-weighted AUC of every simple descriptor, positives vs decoys"""
    out = {}
    for c in Dpos.columns:
        out[c] = cw_mean(share(Dpos[c].to_numpy(float), Ddec[c].to_numpy(float)), ncl, np.arange(len(Dpos)))
    return out


def style_band(feats_pos, feats_dec, ncl):
    X = np.vstack([feats_pos, feats_dec])
    y = np.r_[np.ones(len(feats_pos)), np.zeros(len(feats_dec))]
    grp = np.r_[ncl, np.resize(np.unique(ncl), len(feats_dec))]       # decoys spread over the series for the grouping
    oof = np.zeros(len(y))
    for g in np.unique(grp):
        te = grp == g
        if y[~te].sum() < 2 or (1 - y[~te]).sum() < 2:
            continue
        oof[te] = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.08, random_state=1).fit(X[~te], y[~te]).predict_proba(X[te])[:, 1]
    a = cw_mean(share(oof[: len(feats_pos)], oof[len(feats_pos):]), ncl, np.arange(len(feats_pos)))
    return a, "STRONG" if a >= 0.90 else "MODERATE" if a >= 0.75 else "WEAK"


def features_for_style(smiles):
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)
    rows = []
    for s in smiles:
        m = Chem.MolFromSmiles(s)
        d = np.array([f(m) for _, f in Descriptors._descList], float)
        rows.append(np.concatenate([np.array(list(gen.GetCountFingerprintAsNumPy(m)), float), np.nan_to_num(d, nan=0, posinf=0, neginf=0).clip(-1e6, 1e6)]))
    return np.array(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--n-boot", type=int, default=3000)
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

    sets = {}
    ic = pd.read_csv(R / "bindingdb_candidates.csv", dtype=str, keep_default_na=False)
    src, smi = col(ic, "source"), col(ic, "smiles", "bindingdb_smiles", "smiles_std")
    ic = ic[ic[src].isin(PASSED)]
    if "new_positive" in ic.columns:
        ic = ic[ic["new_positive"].str.lower().isin(["true", "1", "yes"])]
    sets["icagen"] = list(ic[ic[smi].map(lambda s: Chem.MolFromSmiles(s) is not None)][smi].drop_duplicates())
    for n, f in [("s2", "e54_source2_parsed_novel.csv")] + list(FILES.items()):
        if (R / f).exists():
            sets[n] = load(R / f)
        else:
            print(f"SKIPPED set {n}: {f} not found")
    pos, setof = [], []
    for n, lst in sets.items():
        pos += lst
        setof += [n] * len(lst)
    setof = np.array(setof)
    print("Positives per set: " + ", ".join(f"{n} {int((setof == n).sum())}" for n in sets))
    labels, off = np.zeros(len(pos), int), 0
    for n in sets:
        idx = np.where(setof == n)[0]
        lab, _ = butina([pos[i] for i in idx])
        labels[idx] = lab + off
        off += int(lab.max()) + 1

    pool = []
    for s in pd.read_csv(P / "hts_unused_inactives.csv")["smiles"]:
        mol = standardize(s)
        if mol is not None:
            pool.append(Chem.MolToSmiles(mol))
    locked = [x for x in sp.loc[(sp["split"] == "locked") & (sp["label"] == 0), "smiles_std"] if isinstance(x, str) and Chem.MolFromSmiles(x) is not None]
    pool = list(dict.fromkeys(pool + locked))
    Dpos, Dpool = simple_desc(pos), simple_desc(pool)
    zpos = np.hstack([props(pos), Dpos[EXTRA].to_numpy(float)])
    zpool = np.hstack([props(pool), Dpool[EXTRA].to_numpy(float)])
    sc = StandardScaler().fit(np.vstack([zpos, zpool]))
    zp, zm = sc.transform(zpos), sc.transform(zpool)
    kmax = min(50, max(1, len(pool) // (2 * len(pos))))
    used = np.zeros(len(pool), bool)
    nnd = np.array([np.linalg.norm(zm - zp[i], axis=1).min() for i in range(len(pos))])
    own = {}
    for i in np.argsort(-nnd):
        d = np.linalg.norm(zm - zp[i], axis=1)
        d[used] = np.inf
        idx = np.argsort(d)[:kmax]
        used[idx] = True
        own[int(i)] = idx
    print(f"Decoy pool {len(pool)}; up to {kmax} chemistry-matched decoys per positive")

    scal = StandardScaler().fit(props(dev["smiles_std"]))
    b0m = LogisticRegression(max_iter=2000, class_weight="balanced").fit(scal.transform(props(dev["smiles_std"])), y)
    b_pos, b_dec = b0m.decision_function(scal.transform(props(pos))), b0m.decision_function(scal.transform(props(pool)))
    pc_, pd_ = compute_features(pos, a.workers)
    mc_, md_ = compute_features(pool, a.workers)
    model = fit(X, y, par)
    c_pos, c_dec = model.predict_proba(matrix(pc_, pd_, keep))[:, 1], model.predict_proba(matrix(mc_, md_, keep))[:, 1]
    hfp = [MG.GetFingerprint(Chem.MolFromSmiles(s)) for s in dev.loc[dev["label"] == 1, "smiles_std"] if isinstance(s, str) and Chem.MolFromSmiles(s) is not None]
    n_pos = np.array([max(DataStructs.BulkTanimotoSimilarity(MG.GetFingerprint(Chem.MolFromSmiles(s)), hfp)) for s in pos])
    n_dec = np.array([max(DataStructs.BulkTanimotoSimilarity(MG.GetFingerprint(Chem.MolFromSmiles(s)), hfp)) for s in pool])

    out, chosen = {}, {}
    print(f"\n{'set':7s}{'k':>4s}{'n':>4s}{'ser':>4s}{'B0 plain':>9s}{'worst desc AUC':>15s}{'adequate':>9s}{'C2 cw-AUC':>11s}{'95% CI':>17s}{'C2-B0':>8s}{'NN':>7s}")
    for n in sets:
        idx = np.where(setof == n)[0]
        ncl = labels[idx]
        nser = len(np.unique(ncl))
        for k in RUNGS:
            dec_idx = np.concatenate([own[int(i)][:k] for i in idx])

            def per(sp_, sd_):
                return np.array([share(sp_[i], sd_[own[int(i)][:k]]) for i in idx])

            bb = per(b_pos, b_dec)
            au = audit(Dpos.iloc[idx], Dpool.iloc[dec_idx], ncl)
            dev_max = max(abs(v - 0.5) for v in au.values())
            ok = bb.mean() <= 0.58 and dev_max <= 0.15
            c2 = per(c_pos, c_dec)
            nn = per(n_pos, n_dec)
            full_c, full_b = np.zeros(len(pos)), np.zeros(len(pos))
            full_c[idx], full_b[idx] = c2, bb
            m, bm = cw_mean(full_c, labels, idx), cw_mean(full_b, labels, idx)
            lo, hi = boot(full_c, labels, idx, a.n_boot, rng)
            print(f"{n:7s}{k:4d}{len(idx):4d}{nser:4d}{bb.mean():9.3f}{dev_max + 0.5:15.3f}{'YES' if ok else 'no':>9s}{m:11.3f}   [{lo:5.3f},{hi:5.3f}]{m - bm:+8.3f}{cw_mean(np.pad(nn, (0, 0)), ncl, np.arange(len(nn))):7.3f}")
            out[f"{n}_k{k}"] = {"n": int(len(idx)), "series": nser, "b0_plain": float(bb.mean()), "max_desc_auc_dev": float(dev_max), "adequate": bool(ok), "c2": m, "ci": [lo, hi], "b0": bm,
                                "audit": au}
            if ok and n not in chosen:
                big = np.argmax(np.bincount(ncl - ncl.min()))
                sub = idx[(labels[idx] - ncl.min()) != big]
                lo_wo = boot(full_c, labels, sub, a.n_boot, rng)[0] if len(sub) > 2 and nser > 1 else float("nan")
                chosen[n] = {"k": k, "c2": m, "ci": [lo, hi], "lo_wo": lo_wo, "b0": bm, "series": nser, "dec_idx": dec_idx, "idx": idx}
    print("\n== DECLARED READINGS (first adequate rung per set) ==")
    for n in sets:
        if n not in chosen:
            print(f"{n}: NO VERDICT (no rung met the adequacy checks: the pool cannot supply chemistry-matched decoys at k = 50/20/10); earlier value {REF.get(n, 'n/a')}")
            out[f"{n}_verdict"] = "NO VERDICT (adequacy)"
            continue
        c = chosen[n]
        if c["series"] < 6:
            v = "descriptive, no verdict (< 6 series)"
        else:
            v = "GENERALISES" if (c["c2"] >= 0.65 and c["ci"][0] > 0.5 and c["lo_wo"] > 0.5 and c["c2"] - c["b0"] >= 0.10) else "FAILS" if c["c2"] < 0.55 else "INCONCLUSIVE"
        out[f"{n}_verdict"] = v
        print(f"{n}: {v}   (k = {c['k']}; C2 {c['c2']:.3f} [{c['ci'][0]:.3f}, {c['ci'][1]:.3f}], without largest series lower {c['lo_wo']:.3f}, C2-B0 {c['c2'] - c['b0']:+.3f}; earlier value {REF.get(n, 'n/a')} on non-chemistry-matched decoys)")
    print("\nStructure-only classifier on the chosen rung (descriptive; STRONG >= 0.90, MODERATE 0.75-0.90, WEAK < 0.75):")
    for n, c in chosen.items():
        if c["series"] < 6:
            continue
        fa = features_for_style([pos[i] for i in c["idx"]])
        fd = features_for_style([pool[j] for j in c["dec_idx"]])
        v, band = style_band(fa, fd, labels[c["idx"]])
        out[f"{n}_style"] = [v, band]
        print(f"   {n}: {v:.3f} {band}")
    if "icagen" in chosen:
        c = chosen["icagen"]
        rows = [{"compound_id": f"E60P{j:03d}", "kind": "active", "smiles": pos[i], "series": int(labels[i]), "patent": "", "fold": 0} for j, i in enumerate(c["idx"])]
        rows += [{"compound_id": f"E60D{j:04d}", "kind": "decoy", "smiles": pool[d], "series": -1, "patent": "", "fold": 0} for j, d in enumerate(c["dec_idx"])]
        pd.DataFrame(rows).to_csv(P / "e60_jobs.csv", index=False)
        print(f"wrote data/processed/e60_jobs.csv: {len(c['idx'])} actives, {len(c['dec_idx'])} decoys (k = {c['k']}); no docking was run")
    (R / "chem_matched_eval.json").write_text(json.dumps(out, indent=2, default=float))
    print("Saved reports/chem_matched_eval.json   (Statement: patents from a few companies; analogues are correlated; not a cross-company statement.)")


if __name__ == "__main__":
    main()
