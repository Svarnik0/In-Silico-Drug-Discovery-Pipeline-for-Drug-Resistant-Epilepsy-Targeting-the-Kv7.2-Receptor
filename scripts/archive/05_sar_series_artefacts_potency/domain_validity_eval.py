#!/usr/bin/env python
"""
E111b: is similarity to the training positives a valid reliability indicator, and how much of the external literature chemistry lies inside the domain? Declared in docs/experiment_log.md BEFORE it is run. Nothing is trained; no Angelini compound is scored (Angelini sets are only counted for coverage).
Domain indicator: NN = maximum Tanimoto (Morgan r2, 2048 bits) to the dev HTS positives (476). In domain = NN >= 0.50 (the E23 ANALOG_SUPPORTED threshold, fixed before any count here); out of domain = NN < 0.50.
  G1 (screen side, non-dev E78 P vs R): BAG8 AUC in the in-domain stratum minus BAG8 AUC in the out-of-domain stratum >= +0.05 with Butina-0.50 cluster-bootstrap lower bound > 0, each stratum with >= 25 P. (Stratum membership is defined from structure only, not from labels.)
  Descriptive: the same for C2 and B0 and for P vs H_art; the share of P / H_art / R in domain; coverage (share with NN >= 0.50) of Icagen (BindingDB candidates), the ChEMBL benchmark rows (kv7_benchmark_compounds.csv, by class) and the four Angelini sets (counted, not scored).
Reading (fixed now): G1 true = similarity to training positives marks where BAG8 is more reliable on the screen side (the flag is informative there); G1 false = the flag carries no reliability information beyond the dev set and the shortlist must not describe domain tiers as reliability. Coverage numbers say how much of the literature is outside the domain whatever G1 says.
Usage: python scripts/domain_validity_eval.py [--n-boot 3000]
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator as G
from sklearn.metrics import roc_auc_score

from artefact_rules_eval import butina_labels
from chembl_variant_eval import FILES, load_smiles
from common import DIRS, ensure_directories
from icagen_eval import PASSED, col
from transfer_chembl_test import SEED

RDLogger.DisableLog("rdApp.*")
MG = G.GetMorganGenerator(radius=2, fpSize=2048)
T_DOM, G1_MIN, MIN_P = 0.50, 0.05, 25


def auc(y, s):
    return float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else np.nan


def nn_to(smiles, ref_fps):
    out = []
    for s in smiles:
        m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
        out.append(max(DataStructs.BulkTanimotoSimilarity(MG.GetFingerprint(m), ref_fps)) if m is not None else np.nan)
    return np.array(out, float)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-boot", type=int, default=3000)
    a = ap.parse_args()
    ensure_directories()
    P_, R = DIRS["processed"], DIRS["reports"]
    rng = np.random.default_rng(SEED)
    sp = pd.read_csv(P_ / "hts_split.csv")
    smi_col = "smiles_std" if "smiles_std" in sp.columns else "smiles"
    pos = sp[(sp["split"] == "dev") & (sp["label"] == 1)][smi_col]
    ref = [MG.GetFingerprint(m) for m in (Chem.MolFromSmiles(s) for s in pos) if m is not None]
    print(f"reference: {len(ref)} dev HTS positives")

    s = pd.read_csv(R / "e78_scores.csv")
    s = s[s["group"].isin(["P", "H_art", "R"])].reset_index(drop=True)
    s["nn"] = nn_to(s["smi"], ref)
    if "NN" in s.columns:
        print(f"check: correlation of the computed NN with the NN column of e78_scores {np.corrcoef(s['nn'].fillna(0), s['NN'].astype(float).fillna(0))[0, 1]:.3f}")
    s["dom"] = s["nn"] >= T_DOM
    grp = s["group"].to_numpy()
    print(f"\nshare in domain (NN >= {T_DOM}): P {100 * s.loc[grp == 'P', 'dom'].mean():.1f} % (n {int((grp == 'P').sum())}), H_art {100 * s.loc[grp == 'H_art', 'dom'].mean():.1f} %, R {100 * s.loc[grp == 'R', 'dom'].mean():.1f} %")
    mols = [Chem.MolFromSmiles(x) for x in s["smi"]]
    lab = butina_labels(mols)
    ids = np.unique(lab)
    mem = {c: np.where(lab == c)[0] for c in ids}
    models = [m for m in ("BAG8", "C2", "B0") if m in s.columns]
    sc = {m: s[m].to_numpy(float) for m in models}
    dom = s["dom"].to_numpy()

    def stat(ix, g1, g0, m):
        d = ix[dom[ix] & np.isin(grp[ix], [g1, g0])]
        o = ix[~dom[ix] & np.isin(grp[ix], [g1, g0])]
        return auc((grp[d] == g1).astype(int), sc[m][d]), auc((grp[o] == g1).astype(int), sc[m][o]), int((grp[d] == g1).sum()), int((grp[o] == g1).sum())

    allix = np.arange(len(s))
    res = {}
    for nm, g0 in (("P vs R", "R"), ("P vs H_art", "H_art")):
        for m in models:
            ad, ao, nd, no = stat(allix, "P", g0, m)
            bs = []
            for _ in range(a.n_boot):
                ix = np.concatenate([mem[c] for c in rng.choice(ids, len(ids))])
                x, y_, _, _ = stat(ix, "P", g0, m)
                bs.append(x - y_)
            lo, hi = np.nanpercentile(bs, [2.5, 97.5])
            res[(nm, m)] = (ad, ao, ad - ao, lo, hi, nd, no)
            print(f"   {nm:11s} {m:5s} in-domain {ad:.3f} (P {nd}), out-of-domain {ao:.3f} (P {no}), difference {ad - ao:+.3f} [{lo:+.3f}, {hi:+.3f}]")
    r = res[("P vs R", "BAG8")]
    g1 = r[2] >= G1_MIN and r[3] > 0 and r[5] >= MIN_P and r[6] >= MIN_P
    print(f"\nGATE G1 (BAG8, P vs R: in-domain minus out-of-domain >= +{G1_MIN} with lower bound > 0, each stratum >= {MIN_P} P): {g1}")

    print("\ncoverage of external sets (share with NN >= %.2f to the dev HTS positives; counted only):" % T_DOM)
    rows = []
    c_ = pd.read_csv(R / "bindingdb_candidates.csv", dtype=str, keep_default_na=False)
    src_, smi_ = col(c_, "source"), col(c_, "smiles", "bindingdb_smiles", "smiles_std")
    c_ = c_[c_[src_].isin(PASSED)]
    if "new_positive" in c_.columns:
        c_ = c_[c_["new_positive"].str.lower().isin(["true", "1", "yes"])]
    ic = list(c_[smi_].drop_duplicates())
    sets = {"Icagen (BindingDB candidates)": ic}
    bm = pd.read_csv(P_ / "kv7_benchmark_compounds.csv")
    bcol = [c for c in bm.columns if "smiles" in c.lower()][0]
    for cl, d in bm.groupby("class"):
        sets[f"ChEMBL benchmark, class {cl}"] = list(d[bcol].astype(str))
    for n_, f in FILES.items():
        sets[f"Angelini {n_}"] = load_smiles(R / f)
    for nm, lst in sets.items():
        v = nn_to(lst, ref)
        v = v[~np.isnan(v)]
        if len(v):
            print(f"   {nm:44s} n {len(v):4d}  in domain {100 * (v >= T_DOM).mean():5.1f} %  median NN {np.median(v):.2f}")
            rows.append({"set": nm, "n": len(v), "in_domain_pct": 100 * (v >= T_DOM).mean(), "median_nn": float(np.median(v))})
    pd.DataFrame(rows).to_csv(R / "e111b_domain_coverage.csv", index=False)
    print("\n== PRE-DECLARED READING (E111b), descriptive; nothing adopted ==")
    print(f"   G1 {g1}")


if __name__ == "__main__":
    main()
