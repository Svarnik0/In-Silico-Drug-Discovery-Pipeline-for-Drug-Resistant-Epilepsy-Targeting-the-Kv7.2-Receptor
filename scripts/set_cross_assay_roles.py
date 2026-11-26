#!/usr/bin/env python
"""
Fills the 'role' column of data/processed/cross_assay_aids.csv with the roles declared in log entry E32 (decided from the assay names, before any outcome).
Every assay not listed below becomes 'ignore'. Run once: python scripts/set_cross_assay_roles.py
"""
import pandas as pd

from common import DIRS

ROLES = {
    # unrelated channels, ~300k compounds tested each: counted towards artefact / frequent-hitter
    1511: "unrelated",    # hERG, 'protect from block' (signal-increasing mode, the closest in mode to a potentiator readout)
    1672: "unrelated",    # Kir2.1 inhibitors
    602410: "unrelated",  # KCNK3 inhibitors
    488922: "unrelated",  # KCNK9 inhibitors
    720551: "unrelated",  # hERG (KCHN2) qHTS wild type, NCGC
    # KCNQ family: never held against a compound
    2648: "kcnq_family",  # KCNQ1 potentiators
    2156: "kcnq_family",  # KCNQ2 inhibitors
    2642: "kcnq_family",  # KCNQ1 inhibitors
    # 2239 is the label source itself; 720553 is the same hERG screen as 720551 (would double count)
    2239: "ignore", 720553: "ignore",
}

p = DIRS["processed"] / "cross_assay_aids.csv"
d = pd.read_csv(p)
d["role"] = d["aid"].map(ROLES).fillna("ignore")
d.to_csv(p, index=False)
print(d[d["role"] != "ignore"].to_string(index=False, max_colwidth=70))
missing = set(ROLES) - set(d["aid"])
if missing:
    print("WARNING: not found in the template:", sorted(missing))
