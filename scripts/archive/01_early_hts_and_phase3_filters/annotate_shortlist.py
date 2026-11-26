#!/usr/bin/env python
"""
Add what is ALREADY KNOWN about each shortlisted compound: its HTS label and the confirmatory results (conf_* columns of data/processed/hts_split.csv,
e.g. the AID 2558 W236L assay and the AID 2603 patch-clamp assay). The shortlist compounds come from the HTS library, so many were already tested;
this shows which entries are old news and which have no confirmatory data.

Usage: python scripts/annotate_shortlist.py
Output: reports/shortlist_annotated.csv and a summary per list. Descriptive only (no gate).
"""
from __future__ import annotations

import pandas as pd

from common import DIRS, PROJECT_DIR


def main():
    sl = pd.read_csv(PROJECT_DIR / "reports" / "shortlist.csv")
    sp = pd.read_csv(DIRS["processed"] / "hts_split.csv")
    conf = [c for c in sp.columns if c.startswith("conf_")]
    sl["cid"], sp["cid"] = sl["cid"].astype(str), sp["cid"].astype(str)
    t = sl.merge(sp[["cid", "label"] + conf], on="cid", how="left", validate="one_to_one").rename(columns={"label": "hts_label"})
    t.to_csv(PROJECT_DIR / "reports" / "shortlist_annotated.csv", index=False)
    for name, g in t.groupby("list"):
        print(f"\nList {name} (n = {len(g)}): HTS-positive {int((g['hts_label'] == 1).sum())}, HTS-inactive {int((g['hts_label'] == 0).sum())}, unknown {int(g['hts_label'].isna().sum())}")
        for c in conf:
            print(f"  {c}: " + ", ".join(f"{k}={v}" for k, v in g[c].fillna('NA').astype(str).str.lower().value_counts().items()))
    show = [c for c in ["list", "cid", "smiles", "score_C2", "hts_label"] + conf if c in t.columns]
    print("\n" + t[show].groupby("list").head(10).to_string(index=False))
    print("\nSaved reports/shortlist_annotated.csv. A compound that is HTS-positive and confirmed is a known active, not a new finding.")


if __name__ == "__main__":
    main()
