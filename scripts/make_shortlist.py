#!/usr/bin/env python
"""
Apply the shortlist rule declared in E30 (docs/experiment_log.md) to reports/phase3_table.csv. The rule was written BEFORE this script was run on real data.

Rule (frozen):
  Universe     reports/phase3_table.csv (top-ranked compounds by C2 score, with flags).
  List A       n_flags == 0 AND flux_artefact_risk == False      -> "clean on every counted filter, no thiocarbonyl"
  List B       n_flags == 0 AND flux_artefact_risk == True       -> "sulfur class: clean on the filters, but the flux-artefact question (E24) is open"
  Order        C2 score, highest first (the tier is shown, never used to reorder).
  Diversity    walking down the order, skip a compound whose Morgan (r2, 2048 bit) Tanimoto to an already chosen compound of the same list is >= 0.70.
  Size         at most 50 per list.
E35 (declared before this re-run): n_flags now also counts cross_active_1511 (measured activity in AID 1511) for compounds that are in the HTS library; the rule above is otherwise unchanged.
Not used on purpose: BBB, DILI, BCRP, CYP (failed validation or uninformative, E27/E28/E29), availability (unverified), the score of any
filter that failed. Nothing here proves a compound opens Kv7.2; it only says which compounds survive the in-silico filters we trust.

Usage: python scripts/make_shortlist.py [--max 50] [--sim 0.70]      (the defaults ARE the declared values; changing them makes it a new, logged run)
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator

from common import PROJECT_DIR

RDLogger.DisableLog("rdApp.*")


def pick(df, max_n, sim):
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    chosen, fps = [], []
    for i, r in df.iterrows():
        m = Chem.MolFromSmiles(r["smiles"])
        if m is None:
            continue
        fp = gen.GetFingerprint(m)
        if fps and max(DataStructs.BulkTanimotoSimilarity(fp, fps)) >= sim:
            continue
        chosen.append(i)
        fps.append(fp)
        if len(chosen) >= max_n:
            break
    return df.loc[chosen]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--max", type=int, default=50)
    ap.add_argument("--sim", type=float, default=0.70)
    ap.add_argument("--tag", default="", help="e.g. new: reads phase3_table_new.csv, writes shortlist_new.csv")
    a = ap.parse_args()
    sfx = f"_{a.tag}" if a.tag else ""
    t = pd.read_csv(PROJECT_DIR / "reports" / f"phase3_table{sfx}.csv").sort_values("score_C2", ascending=False)
    base = t[t["n_flags"] == 0]
    risk = base["flux_artefact_risk"].astype(bool)
    out = []
    for name, sub in (("A", base[~risk]), ("B", base[risk])):
        chosen = pick(sub, a.max, a.sim).copy()
        chosen.insert(0, "list", name)
        print(f"List {name}: {len(sub)} eligible -> {len(chosen)} after the diversity rule")
        out.append(chosen)
    res = pd.concat(out)
    cols = [c for c in ["list", "rank", "cid", "smiles", "score_C2", "tier", "flux_artefact_risk", "cross_active_1511", "cross_active_2648", "n_flags", "bbb_caution", "dili_flag", "abcg2_flag", "cyp_n_inhib", "avail_status", "est_precision_hts", "source"] if c in res]
    res[cols].to_csv(PROJECT_DIR / "reports" / f"shortlist{sfx}.csv", index=False)
    print(res[cols].groupby("list").head(8).to_string(index=False))
    print(f"\nSaved reports/shortlist{sfx}.csv. Read List B as a hypothesis group, not as confirmed openers.")


if __name__ == "__main__":
    main()
