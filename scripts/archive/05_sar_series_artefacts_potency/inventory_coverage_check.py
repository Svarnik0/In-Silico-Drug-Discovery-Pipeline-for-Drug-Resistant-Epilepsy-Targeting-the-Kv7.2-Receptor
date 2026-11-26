#!/usr/bin/env python
"""
E74a (diagnostic, counts only, no gate): does the stage 1 inventory (chembl_sar_inventory.py) cover what the ChEMBL benchmark already holds?
Compares the ChEMBL targets and documents behind the benchmark's opener_potent rows (reports/chembl_audit_rows.csv + reports/chembl_assays.csv, both written by earlier scripts) with the four targets queried by the inventory and the 13 documents it found (reports/chembl_sar_inventory.csv).
No network needed. Usage: python scripts/inventory_coverage_check.py
"""
import pandas as pd

from common import DIRS

R = DIRS["reports"]
QUERIED = {"CHEMBL2476", "CHEMBL2221348", "CHEMBL2362996", "CHEMBL2363063"}
bm = pd.read_csv(R / "chembl_audit_rows.csv")
ass = pd.read_csv(R / "chembl_assays.csv")
inv = pd.read_csv(R / "chembl_sar_inventory.csv")
ex = bm.assign(assay=bm["assays"].astype(str).str.split(";")).explode("assay").merge(ass, on="assay", how="left")
pot = ex[ex["class"] == "opener_potent"]
print(f"Benchmark opener_potent: {pot['inchikey'].nunique()} compounds, {pot['assay'].nunique()} assays, {pot['doc'].nunique()} documents")
t = pot.groupby(["target", "target_name"], dropna=False)["inchikey"].nunique().sort_values(ascending=False).reset_index().rename(columns={"inchikey": "compounds"})
t["queried_by_inventory"] = t["target"].isin(QUERIED)
print("\nBy ChEMBL target of the benchmark assays:")
print(t.to_string(index=False))
docs_inv = set(inv["document"])
pot = pot.assign(in_inventory=pot["doc"].isin(docs_inv))
print(f"\nBenchmark opener_potent compounds whose assay's document IS in the inventory: {pot[pot['in_inventory']]['inchikey'].nunique()}; NOT in it: {pot[~pot['in_inventory']]['inchikey'].nunique()}")
d = pot.groupby(["doc", "in_inventory"])["inchikey"].nunique().sort_values(ascending=False).reset_index().rename(columns={"inchikey": "compounds"})
print("\nBenchmark documents (top 20 by compounds):")
print(d.head(20).to_string(index=False))
print("\nInventory documents:", ", ".join(inv["document"]))
print("The inventory's labelled rows: 66 positives; benchmark opener_potent compounds: " + str(pot["inchikey"].nunique()))
