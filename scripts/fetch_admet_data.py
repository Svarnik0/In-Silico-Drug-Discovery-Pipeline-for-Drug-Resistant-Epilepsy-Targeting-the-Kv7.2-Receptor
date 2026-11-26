#!/usr/bin/env python
"""
Phase 3 step 3.2/3.6 data: download the BBB and five CYP-inhibition datasets from the Therapeutics Data Commons (TDC) once, save plain CSVs.
Needs internet. Install PyTDC WITHOUT its dependencies (its normal install fails on the unneeded single-cell package tiledbsoma):
    pip install PyTDC --no-deps
    pip install fuzzywuzzy openpyxl "setuptools<81"      (PyTDC still imports pkg_resources, which newer setuptools no longer ships)
Output: data/admet/<TASK>.csv with columns smiles, y.

Usage: python scripts/fetch_admet_data.py [--set core|safety]   (safety = Pgp_Broccatelli, hERG_Karim, DILI from TDC; the two ChEMBL efflux sets come from fetch_efflux_chembl.py)
Sources: BBB_Martins (Martins 2012, ~1,975 compounds), CYP*_Veith (Veith 2009 PubChem qHTS, ~12,000 compounds each).
Both are public literature data; TDC licence/citation terms apply (cite TDC, Huang et al. 2021).
"""
from __future__ import annotations

import sys

import pandas as pd

from admet_common import SAFETY_TASKS, TASKS
from common import PROJECT_DIR


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=["core", "safety"], default="core")
    a = ap.parse_args()
    try:
        from tdc.single_pred import ADME, Tox
    except Exception as e:  # noqa: BLE001  (ModuleNotFoundError for a missing helper package, or pkg_resources)
        raise SystemExit(f"PyTDC could not be imported ({e}).\nInstall:  pip install PyTDC --no-deps   then   pip install fuzzywuzzy openpyxl \"setuptools<81\"")
    out = PROJECT_DIR / "data" / "admet"
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(k, "ADME", n) for k, n in TASKS.items()] if a.set == "core" else [(k, g, n) for k, (g, n) in SAFETY_TASKS.items() if g in ("ADME", "Tox")]
    for key, group, name in jobs:
        try:
            df = (ADME if group == "ADME" else Tox)(name=name, path=str(out / "_tdc_cache")).get_data()
        except Exception as e:  # noqa: BLE001
            print(f"{name}: download failed ({e}); rerun later or fetch the file by hand.", file=sys.stderr)
            continue
        df = df.rename(columns={"Drug": "smiles", "Y": "y"})[["smiles", "y"]].dropna()
        df.to_csv(out / f"{key}.csv", index=False)
        print(f"{key}: {len(df)} rows, positive share {df['y'].mean():.2f} -> data/admet/{key}.csv")


if __name__ == "__main__":
    main()
