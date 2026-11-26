#!/usr/bin/env python
"""
E49: G-C against PROPERTY-MATCHED unused-MLSMR decoys (G-C3), and a re-read of the E47 'fewer negatives' trend on it. Declared AFTER the E48 result (post hoc, flagged).
Why: E48 showed C2 scores 0.540 against ZINC decoys but 0.736 against random unused-MLSMR inactives, and a size/polarity-only baseline (B0) scores 0.679 on the latter. The ZINC decoys
are property-matched to the positives (logP 4.04 vs 4.02, B0 0.406); the random MLSMR decoys are not (logP 2.93, TPSA 75 vs 62). So the 0.736 mostly reflects properties and library style,
and the E48 rule 'M becomes the primary metric' is withdrawn. The realistic use case is screening a vendor library, so MLSMR-style negatives ARE the right population, but they must be property-matched.
Matching (amended after the first run failed the check, see log): each G-C positive gets its 50 nearest inactives from a pool of the unused AID 2239 inactives plus the locked-split negatives (never seen by dev-trained models), hardest-to-match positives first;   (z-scored heavy atoms, MolWt, logP, TPSA, HBD, HBA, rotatable bonds, aromatic rings; no decoy used twice).
Matching check (declared): B0 AUC on the matched set must be <= 0.58, otherwise the matching is inadequate and there is no verdict.
Models (dev rows only, C2 settings): C2_100 (all negatives) and C2_25 (25 % of negatives, 5 draws, mean score). Reported on the matched set (G-C3) and on ZINC (G-C): AUC with paired cluster-bootstrap CIs
for C2_100 - B0, and C2_25 - C2_100. The E47 trend counts as reproduced only if C2_25 - C2_100 >= +0.02 with CI above 0 on BOTH decoy sets. Nothing is accepted here.
Needs data/processed/hts_unused_inactives.csv (E48 step 1). Usage: python scripts/gc_v3_matched.py [--workers 4] [--n-boot 2000] [--draws 5] [--per-pos 50] [--quick]     (about 8 min)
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
from common import DIRS, ensure_directories
from gc_v2_decoys import props
from train_hts_models import compute_features
from transfer_chembl_test import GEN, NOVEL_SIM, SEED, boot_mean_diff, dev_features, fit, matrix, percentile_among, scaffold

RDLogger.DisableLog("rdApp.*")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--draws", type=int, default=5)
    ap.add_argument("--per-pos", type=int, default=50)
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

    bm = pd.read_csv(P / "kv7_benchmark_compounds.csv")
    bm = bm[bm["class"] == "opener_potent"].reset_index(drop=True)
    bm = bm[[isinstance(s, str) and Chem.MolFromSmiles(s) is not None for s in bm["smiles"]]].reset_index(drop=True)
    pos_fps = [GEN.GetFingerprint(Chem.MolFromSmiles(s)) for s in sp.loc[sp["label"] == 1, "smiles_std"] if Chem.MolFromSmiles(s) is not None]
    hts_scaf = {scaffold(s) for s in sp["smiles_std"]}
    sim = np.array([max(DataStructs.BulkTanimotoSimilarity(GEN.GetFingerprint(Chem.MolFromSmiles(s)), pos_fps)) for s in bm["smiles"]])
    new_scaf = np.array([scaffold(s) not in hts_scaf for s in bm["smiles"]])
    novel = bm[(sim < NOVEL_SIM) & new_scaf].reset_index(drop=True)
    ncl = np.array([scaffold(s) for s in novel["smiles"]])
    pos_smi = list(novel["smiles"])
    z = pd.read_csv(P / "kv7_decoys.csv")
    zs = [s for s in z["smiles" if "smiles" in z else "smiles_std"] if Chem.MolFromSmiles(s) is not None]
    pool = []
    for s in pd.read_csv(P / "hts_unused_inactives.csv")["smiles"]:
        mol = standardize(s)
        if mol is not None:
            pool.append(Chem.MolToSmiles(mol))
    n_unused = len(pool)
    locked_neg = [x for x in sp.loc[(sp["split"] == "locked") & (sp["label"] == 0), "smiles_std"] if isinstance(x, str) and Chem.MolFromSmiles(x) is not None]
    pool = list(dict.fromkeys(pool + locked_neg))
    print(f"Decoy pool: {n_unused} unused AID 2239 inactives + {len(locked_neg)} locked-split negatives (unseen by dev-trained models) = {len(pool)} unique")

    pp, pz, pm = props(pos_smi), props(zs), props(pool)
    sc = StandardScaler().fit(np.vstack([pp, pm]))
    zp, zm = sc.transform(pp), sc.transform(pm)
    used, chosen = np.zeros(len(pool), bool), []
    k = min(a.per_pos, max(1, len(pool) // (2 * len(pos_smi))))
    nn = np.array([np.linalg.norm(zm - zp[i], axis=1).min() for i in range(len(pos_smi))])
    for i in np.argsort(-nn):                      # hardest-to-match positives first
        d = np.linalg.norm(zm - zp[i], axis=1)
        d[used] = np.inf
        idx = np.argsort(d)[:k]
        used[idx] = True
        chosen.extend(idx.tolist())
    ms = [pool[i] for i in chosen]
    mp = props(ms)
    print(f"G-C positives {len(pos_smi)} in {len(set(ncl))} clusters; matched MLSMR decoys {len(ms)} ({k} per positive, from a pool of {len(pool)}); ZINC {len(zs)}")
    print("Property means positives / matched-MLSMR / ZINC / random-pool:")
    for j, n in enumerate(["heavy atoms", "MolWt", "logP", "TPSA", "HBD", "HBA", "rotatable", "aromatic rings"]):
        print(f"  {n:15s} {pp[:, j].mean():7.2f} / {mp[:, j].mean():7.2f} / {pz[:, j].mean():7.2f} / {pm[:, j].mean():7.2f}")

    scal = StandardScaler().fit(props(dev["smiles_std"]))
    b0 = LogisticRegression(max_iter=2000, class_weight="balanced").fit(scal.transform(props(dev["smiles_std"])), y)
    b0_m = percentile_among(b0.decision_function(scal.transform(pp)), b0.decision_function(scal.transform(mp)))
    b0_z = percentile_among(b0.decision_function(scal.transform(pp)), b0.decision_function(scal.transform(pz)))
    print(f"\nMatching check: B0 AUC on matched decoys {b0_m.mean():.3f} (must be <= 0.58); on ZINC {b0_z.mean():.3f}")
    if b0_m.mean() > 0.58 and not a.quick:
        raise SystemExit("Matching inadequate (B0 > 0.58): no verdict.")

    pc_, pd_ = compute_features(pos_smi, a.workers)
    zc_, zd_ = compute_features(zs, a.workers)
    mc_, md_ = compute_features(ms, a.workers)
    Xp, Xz, Xm = matrix(pc_, pd_, keep), matrix(zc_, zd_, keep), matrix(mc_, md_, keep)

    def score(model):
        return model.predict_proba(Xp)[:, 1], model.predict_proba(Xz)[:, 1], model.predict_proba(Xm)[:, 1]

    m100 = fit(X, y, par)
    p100, z100, m100s = score(m100)
    neg = np.where(y == 0)[0]
    posi = np.where(y == 1)[0]
    s25 = []
    for d in range(a.draws):
        sub = np.concatenate([posi, np.random.default_rng(SEED + 17 * d).choice(neg, int(round(0.25 * len(neg))), replace=False)])
        s25.append(score(fit(X[sub], y[sub], par)))
        print(f"  C2_25 draw {d + 1} done")
    p25, z25, m25 = (np.mean([s[i] for s in s25], axis=0) for i in range(3))
    res = {"C2_100": {"ZINC": percentile_among(p100, z100), "matched": percentile_among(p100, m100s)},
           "C2_25": {"ZINC": percentile_among(p25, z25), "matched": percentile_among(p25, m25)}}
    print("\n== G-C AUC ==")
    print(f"{'':8s}{'ZINC (G-C)':>12s}{'matched MLSMR (G-C3)':>24s}")
    for n in ("C2_100", "C2_25"):
        print(f"{n:8s}{res[n]['ZINC'].mean():12.3f}{res[n]['matched'].mean():24.3f}")
    print(f"{'B0':8s}{b0_z.mean():12.3f}{b0_m.mean():24.3f}")
    out, reproduced = {"b0": {"ZINC": float(b0_z.mean()), "matched": float(b0_m.mean())}}, True
    for dec in ("ZINC", "matched"):
        out[f"C2_100_{dec}"], out[f"C2_25_{dec}"] = float(res["C2_100"][dec].mean()), float(res["C2_25"][dec].mean())
        d1, ci1 = boot_mean_diff(res["C2_100"][dec], b0_z if dec == "ZINC" else b0_m, ncl, a.n_boot, rng)
        d2, ci2 = boot_mean_diff(res["C2_25"][dec], res["C2_100"][dec], ncl, a.n_boot, rng)
        print(f"{dec:8s} C2_100 - B0 {d1:+.3f} [{ci1[0]:+.3f}, {ci1[1]:+.3f}];  C2_25 - C2_100 {d2:+.3f} [{ci2[0]:+.3f}, {ci2[1]:+.3f}]")
        out[f"{dec}_C2_100_minus_B0"], out[f"{dec}_C2_25_minus_C2_100"] = [d1, *ci1], [d2, *ci2]
        reproduced &= bool(d2 >= 0.02 and ci2[0] > 0)
    print("\n== PRE-DECLARED READING ==")
    print("E47 trend REPRODUCED on both decoy sets: a declared acceptance test of negative subsampling (E51) is justified." if reproduced
          else "E47 trend NOT reproduced on both decoy sets: treat it as noise or decoy artefact; no subsampling fork.")
    out["reproduced"] = reproduced
    (R / "gc_v3_matched.json").write_text(json.dumps(out, indent=2))
    print("Saved reports/gc_v3_matched.json")


if __name__ == "__main__":
    main()
