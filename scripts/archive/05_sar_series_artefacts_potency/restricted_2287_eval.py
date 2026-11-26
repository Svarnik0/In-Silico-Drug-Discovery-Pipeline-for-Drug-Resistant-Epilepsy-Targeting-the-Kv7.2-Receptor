#!/usr/bin/env python
"""
E98: restricted AID 2287 comparison. E90 stage 3 found 2287 'Percentage' separating P from H_art (AUC 0.661) but P is active in 2287 by definition while H_art is not required to be, so the groups differ by selection. Here H_art is restricted to compounds that are ALSO active in 2287, so both groups passed the same confirmation. Declared in docs/experiment_log.md BEFORE it is run. No model is trained; the 2287 percentage is used as a univariate score.
Score: AID 2287 'Percentage' (mean per CID), P is the positive class (AUC > 0.5 = clean openers respond more strongly). Compounds: reports/e78_pubchem_groups.csv (cid, group, smiles), P and H_art, standardised and de-duplicated as in E84a/E90; Butina-0.50 clusters; dev compounds kept (nothing is trained).
Usage: python scripts/restricted_2287_eval.py [--n-boot 3000]
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from sklearn.metrics import roc_auc_score

from artefact_rules_eval import butina_labels, cl_boot, SEED
from chem_utils import standardize
from common import DIRS, ensure_directories
from potency_graded_eval import load_screen

RDLogger.DisableLog("rdApp.*")
GATE_AUC, GATE_LB = 0.60, 0.55


def auc_p(is_p, s):
    return float(roc_auc_score(is_p, s))


def report(name, is_p, s, lab, n_boot, rng):
    ok = np.isfinite(s)
    a = auc_p(is_p[ok], s[ok])
    lo, hi = cl_boot(is_p[ok], s[ok], lab[ok], n_boot, rng)
    print(f"   {name:58s} n {int(ok.sum()):4d} (P {int(is_p[ok].sum())}, H_art {int((1 - is_p[ok]).sum())})  AUC {a:.3f} [{lo:.3f}, {hi:.3f}]")
    return a, lo, hi


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-boot", type=int, default=3000)
    a = ap.parse_args()
    ensure_directories()
    R = DIRS["reports"]
    ext = R.parent / "data" / "external" / "pubchem"
    rng = np.random.default_rng(SEED)
    raw, _ = load_screen(ext)
    cols = ["cid", "out", "r87", "r82", "pct87", "ratio"]
    sc = [c for c in raw.columns if c.upper() == "PUBCHEM_ACTIVITY_SCORE"]
    info = raw[cols + sc].set_index("cid")
    g = pd.read_csv(R / "e78_pubchem_groups.csv")
    g = g[g["group"].isin(["P", "H_art"])].copy()
    g["m"] = [standardize(s) for s in g["smiles"]]
    g = g[[m is not None for m in g["m"]]].copy()
    g["smi"] = [Chem.MolToSmiles(m) for m in g["m"]]
    g = g.drop_duplicates(["group", "smi"]).reset_index(drop=True)
    g["cid"] = g["cid"].astype(int)
    for c in cols[1:] + sc:
        g[c] = g["cid"].map(info[c])
    print(f"P {int((g['group'] == 'P').sum())}, H_art {int((g['group'] == 'H_art').sum())} (unique standardised structures)")
    h = g[g["group"] == "H_art"]
    print(f"H_art by 2287 outcome: active {int(h['r87'].eq('active').sum())}, inactive {int(h['r87'].eq('inactive').sum())}, not tested {int(h['r87'].isna().sum())}")
    keep = (g["group"] == "P") | (g["r87"].eq("active"))
    r = g[keep].reset_index(drop=True)
    is_p = (r["group"] == "P").astype(int).to_numpy()
    lab = butina_labels(list(r["m"]))
    print(f"restricted set: P {int(is_p.sum())}, H_art (2287-active) {int((1 - is_p).sum())}; Butina-0.50 clusters {len(np.unique(lab))}")
    if is_p.sum() < 30 or (1 - is_p).sum() < 30:
        raise SystemExit("fewer than 30 in a class: no verdict (stop)")
    print("\n== restricted comparison, 2287 Percentage (P positive)")
    A, lo, hi = report("2287 Percentage, P vs H_art that are 2287-active", is_p, r["pct87"].to_numpy(float), lab, a.n_boot, rng)
    print("\n== descriptive: columns not selected on (both groups are primary actives)")
    for c in ["ratio"] + sc:
        report(f"AID 2239 {c}", is_p, r[c].to_numpy(float), lab, a.n_boot, rng)
    print("\n== descriptive: E90 unrestricted comparison reproduced (all H_art), expected about 0.661")
    isp_all = (g["group"] == "P").astype(int).to_numpy()
    lab_all = butina_labels(list(g["m"]))
    report("2287 Percentage, P vs all H_art", isp_all, g["pct87"].to_numpy(float), lab_all, a.n_boot, rng)
    print("\n== descriptive: medians (P vs restricted H_art)")
    print(f"   2287 Percentage: P {np.nanmedian(r.loc[is_p == 1, 'pct87']):.1f}, H_art {np.nanmedian(r.loc[is_p == 0, 'pct87']):.1f}")
    print("\n== PRE-DECLARED READING (E98), descriptive; nothing adopted ==")
    print(f"   gate: AUC >= {GATE_AUC} and cluster-bootstrap lower bound > {GATE_LB}: {A >= GATE_AUC and lo > GATE_LB} (AUC {A:.3f}, lower {lo:.3f})")
    print("   scope: diagnostic only; the 461 unretested actives and all virtual compounds have no 2287 value, so this cannot become a filter")


if __name__ == "__main__":
    main()
