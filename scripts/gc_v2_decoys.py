#!/usr/bin/env python
"""
E48 step 2: G-C with a second decoy set (declared before the real run; no new model).
Question: how much of the G-C result is 'ChEMBL-like versus ZINC-like'? G-C positives = 46 novel ChEMBL openers (E32). Decoy sets:
  Z  the 2,420 ZINC decoys used so far
  M  random AID 2239 primary inactives never used in training or validation (data/processed/hts_unused_inactives.csv, from fetch_unused_inactives.py)
Models (trained on dev rows only, C2 settings): C2, and B0 = logistic regression on 8 simple properties (heavy atoms, MolWt, logP, TPSA, HBD, HBA, rotatable bonds, aromatic rings),
a 'library style' baseline that knows nothing about chemistry beyond size and polarity.
Reported: AUC (mean over positives of the share of decoys outscored) of C2 and B0 against Z and against M, property means of the three groups, paired cluster-bootstrap CIs for
  (i) C2 on M minus C2 on Z, (ii) C2 minus B0 on M, (iii) C2 minus B0 on Z.
Declared reading: if |C2(M) - C2(Z)| >= 0.05 with CI excluding 0, the ZINC decoys bias G-C and the M-decoy AUC becomes the primary novelty metric (G-C2) for later decisions; otherwise ZINC stays.
If B0 on Z is >= 0.60 but B0 on M is within 0.05 of 0.5, the ZINC set rewards library style. M needs >= 2,000 valid compounds, otherwise NOT USABLE.
Usage: python scripts/gc_v2_decoys.py [--workers 4] [--n-boot 2000] [--quick]         (about 6 min)
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Descriptors, Lipinski, rdMolDescriptors
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from chem_utils import standardize
from common import DIRS, ensure_directories
from train_hts_models import compute_features
from transfer_chembl_test import GEN, NOVEL_SIM, SEED, boot_mean_diff, dev_features, fit, matrix, percentile_among, scaffold

RDLogger.DisableLog("rdApp.*")


def props(smiles):
    out = []
    for s in smiles:
        m = Chem.MolFromSmiles(s)
        out.append([m.GetNumHeavyAtoms(), Descriptors.MolWt(m), Descriptors.MolLogP(m), rdMolDescriptors.CalcTPSA(m), Lipinski.NumHDonors(m),
                    Lipinski.NumHAcceptors(m), Lipinski.NumRotatableBonds(m), rdMolDescriptors.CalcNumAromaticRings(m)])
    return np.array(out, float)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    ensure_directories()
    P, R = DIRS["processed"], DIRS["reports"]
    import json as _j
    cand = _j.loads((R / "hts_final_candidate.json").read_text())
    par = dict(cand["params"])
    if a.quick:
        par["iters"] = min(par["iters"], 30)
    rng = np.random.default_rng(SEED)
    sp = pd.read_csv(P / "hts_split.csv")
    dev = sp[sp["split"] == "dev"].reset_index(drop=True)
    y = dev["label"].to_numpy().astype(int)
    counts, desc = dev_features(dev, a.workers)
    keep = np.where((counts > 0).sum(axis=0) >= 10)[0]
    X = matrix(counts, desc, keep)
    m = fit(X, y, par)

    bm = pd.read_csv(P / "kv7_benchmark_compounds.csv")
    bm = bm[bm["class"] == "opener_potent"].reset_index(drop=True)
    bm = bm[[isinstance(s, str) and Chem.MolFromSmiles(s) is not None for s in bm["smiles"]]].reset_index(drop=True)
    pos_fps = [GEN.GetFingerprint(Chem.MolFromSmiles(s)) for s in sp.loc[sp["label"] == 1, "smiles_std"] if Chem.MolFromSmiles(s) is not None]
    hts_scaf = {scaffold(s) for s in sp["smiles_std"]}
    sim = np.array([max(DataStructs.BulkTanimotoSimilarity(GEN.GetFingerprint(Chem.MolFromSmiles(s)), pos_fps)) for s in bm["smiles"]])
    new_scaf = np.array([scaffold(s) not in hts_scaf for s in bm["smiles"]])
    novel = bm[(sim < NOVEL_SIM) & new_scaf].reset_index(drop=True)
    ncl = np.array([scaffold(s) for s in novel["smiles"]])
    z = pd.read_csv(P / "kv7_decoys.csv")
    zc = "smiles" if "smiles" in z else "smiles_std"
    zs = [s for s in z[zc] if Chem.MolFromSmiles(s) is not None]
    mm = pd.read_csv(P / "hts_unused_inactives.csv")
    ms = []
    for s in mm["smiles"]:
        mol = standardize(s)
        if mol is not None:
            ms.append(Chem.MolToSmiles(mol))
    print(f"G-C positives {len(novel)} in {len(set(ncl))} clusters; ZINC decoys {len(zs)}; unused-MLSMR decoys {len(ms)} (of {len(mm)} fetched)")
    if len(ms) < 2000 and not a.quick:
        raise SystemExit("M set NOT USABLE (< 2,000 valid compounds).")

    pc_, pd_ = compute_features(list(novel["smiles"]), a.workers)
    zc_, zd_ = compute_features(zs, a.workers)
    mc_, md_ = compute_features(ms, a.workers)
    sc_p, sc_z, sc_m = (m.predict_proba(matrix(c, d, keep))[:, 1] for c, d in [(pc_, pd_), (zc_, zd_), (mc_, md_)])
    c2_z, c2_m = percentile_among(sc_p, sc_z), percentile_among(sc_p, sc_m)

    scal = StandardScaler().fit(props(dev["smiles_std"]))
    b0 = LogisticRegression(max_iter=2000, class_weight="balanced").fit(scal.transform(props(dev["smiles_std"])), y)
    bp, bz, bmm = (b0.decision_function(scal.transform(props(s))) for s in [list(novel["smiles"]), zs, ms])
    b0_z, b0_m = percentile_among(bp, bz), percentile_among(bp, bmm)

    print("\nProperty means (heavy atoms / logP / TPSA): positives {:.1f} / {:.2f} / {:.0f};  ZINC {:.1f} / {:.2f} / {:.0f};  MLSMR-unused {:.1f} / {:.2f} / {:.0f}".format(
        *[v for arr in (props(list(novel["smiles"])), props(zs), props(ms)) for v in (arr[:, 0].mean(), arr[:, 2].mean(), arr[:, 3].mean())]))
    print("\n== G-C AUC ==")
    print(f"C2  vs ZINC decoys {c2_z.mean():.3f}   vs unused-MLSMR decoys {c2_m.mean():.3f}")
    print(f"B0  vs ZINC decoys {b0_z.mean():.3f}   vs unused-MLSMR decoys {b0_m.mean():.3f}   (B0 = 8-property library-style baseline)")
    out = {"c2_zinc": float(c2_z.mean()), "c2_mlsmr": float(c2_m.mean()), "b0_zinc": float(b0_z.mean()), "b0_mlsmr": float(b0_m.mean()), "n_pos": len(novel), "n_zinc": len(zs), "n_mlsmr": len(ms)}
    tests = {"C2(M) - C2(Z)": (c2_m, c2_z), "C2 - B0 on M": (c2_m, b0_m), "C2 - B0 on Z": (c2_z, b0_z)}
    for name, (u, v) in tests.items():
        d, ci = boot_mean_diff(u, v, ncl, a.n_boot, rng)
        out[name] = [d, *ci]
        print(f"{name}: {d:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}]")
    d, ci = out["C2(M) - C2(Z)"][0], out["C2(M) - C2(Z)"][1:]
    bias = abs(d) >= 0.05 and (ci[0] > 0 or ci[1] < 0)
    style = out["b0_zinc"] >= 0.60 and abs(out["b0_mlsmr"] - 0.5) <= 0.05
    print("\n== PRE-DECLARED READING ==")
    print("ZINC decoys bias G-C: the unused-MLSMR AUC becomes the primary novelty metric (G-C2) for later decisions." if bias else "No material decoy bias by the declared rule: ZINC stays the G-C decoy set.")
    print("B0 pattern: the ZINC set rewards library style (size/polarity alone separates positives from ZINC but not from MLSMR)." if style else "B0 pattern: not the 'library style' signature.")
    out["zinc_biases_gc"], out["library_style"] = bool(bias), bool(style)
    (R / "gc_v2_decoys.json").write_text(json.dumps(out, indent=2))
    print("Saved reports/gc_v2_decoys.json")


if __name__ == "__main__":
    main()
