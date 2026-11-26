#!/usr/bin/env python
"""
E43 follow-up (descriptive, no gate changed): is the P-gp SUBSTRATE model (PGPSUB, trained on NCI-60 compounds) applicable to our chemistry?
Reads models/admet/PGPSUB.joblib (from external_filter_check.py). Reports for three groups - the known-drug panel (never in training), the 26 anti-seizure drugs,
and our HTS positives (reports/evidence_ranked_actives.csv) - the max Tanimoto to the PGPSUB training set and the substrate probability.
Declared reading rules (written before the run):
  - Applicability: if the median max-Tanimoto of the HTS positives is < 0.40 (the E27 'far from training' value) the model is OUT OF DOMAIN for them and its output is not shown as a filter.
  - Known-drug panel (7 substrates, 4 non-substrates, too small for a claim, MIN_PANEL_FOR_CLAIM = 15): reported as counts only.
  - Nothing here counts a flag. Usage: python scripts/pgp_applicability.py [--table reports/evidence_ranked_actives.csv] [--smiles-col smiles]
"""
import argparse

import joblib
import numpy as np
import pandas as pd

from admet_common import PGP_PANEL, featurize, max_tanimoto, std_mol, tree_matrix
from common import PROJECT_DIR

ap = argparse.ArgumentParser()
ap.add_argument("--table", default=str(PROJECT_DIR / "reports" / "evidence_ranked_actives.csv"))
ap.add_argument("--smiles-col", default="smiles")
ap.add_argument("--asd", default=str(PROJECT_DIR / "data" / "reference" / "asd_reference.csv"))
a = ap.parse_args()
d = joblib.load(PROJECT_DIR / "models" / "admet" / "PGPSUB.joblib")


def score(smiles):
    mols = [std_mol(s) for s in smiles]
    ok = np.array([m is not None for m in mols])
    c, de, b = featurize([m for m in mols if m is not None])
    p, s = np.full(len(mols), np.nan), np.full(len(mols), np.nan)
    p[ok] = d["model"].predict_proba(tree_matrix(c, de, d["keep"]))[:, 1]
    s[ok] = max_tanimoto(b, d["train_bits"])
    return p, s


pan = PGP_PANEL.copy()
pan["p"], pan["sim"] = score(pan["smiles"])
print("== Known-drug panel (label 1 = substrate; these drugs were removed from training) ==")
print(pan[["name", "label", "p", "sim"]].round(3).to_string(index=False))
sub, non = pan[pan.label == 1], pan[pan.label == 0]
print(f"substrates called (p>=0.5): {int((sub.p >= .5).sum())}/{len(sub)}; non-substrates called: {int((non.p >= .5).sum())}/{len(non)} (counts only, panel too small for a claim)")
asd = pd.read_csv(a.asd)
asd["p"], asd["sim"] = score(asd["smiles"])
print(f"\n== 26 anti-seizure drugs ==\nmedian max Tanimoto to PGPSUB training set {asd.sim.median():.2f}; called substrate (p>=0.5): {int((asd.p >= .5).sum())}/{len(asd)}")
print(asd.sort_values("p", ascending=False)[["name", "p", "sim"]].head(8).round(3).to_string(index=False))
t = pd.read_csv(a.table)
t["p"], t["sim"] = score(t[a.smiles_col])
med = float(t.sim.median())
print(f"\n== Our HTS positives ({len(t)}) ==\nmedian max Tanimoto {med:.2f}; share below 0.40: {100 * (t.sim < 0.40).mean():.0f} %; called substrate (p>=0.5): {int((t.p >= .5).sum())} ({100 * (t.p >= .5).mean():.0f} %)")
print("\n== DECLARED READING ==")
print("OUT OF DOMAIN for our compounds: PGPSUB output must not be used as a filter." if med < 0.40
      else "In domain by the similarity rule; still shown only (same-source validation).")
