"""
Inspect the raw ChEMBL Kv7 download and prepare files for Phase 2 labeling.

Reads : data/raw/chembl/kv7_activity_raw.csv
Writes: data/raw/chembl/activity_summary_by_target.csv
        data/raw/chembl/kv7_activity_review.csv
        data/raw/chembl/kv7_assay_review_template.csv   <- label opener/blocker here

Key ideas
- 'kcnq2_specific' = record belongs to a KCNQ2 single-protein or KCNQ2-containing complex target.
  PROTEIN FAMILY targets (e.g. "KCNQ (Kv7) potassium channel") also list a KCNQ2 component, but their
  records are not subtype-specific, so they are kept separate.
- ChEMBL mixes channel OPENERS (wanted) with BLOCKERS and KCNQ1 cardiac data. Each assay must be
  labeled before any record is treated as an "active" in a benchmark.
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))  # scripts/ (common, metrics, stats_utils, chem_utils)

import re

import pandas as pd

from common import DIRS

CHEMBL_DIR = DIRS["chembl_raw"]
ACTIVITY_FILE = CHEMBL_DIR / "kv7_activity_raw.csv"

if not ACTIVITY_FILE.exists():
    raise FileNotFoundError(f"{ACTIVITY_FILE} not found. Run download_chembl.py first.")

df = pd.read_csv(ACTIVITY_FILE, low_memory=False)


def has(column):
    return column in df.columns


def numeric(column):
    return pd.to_numeric(df[column], errors="coerce") if has(column) else pd.Series(float("nan"), index=df.index)


df["contains_kcnq2"] = df["contains_kcnq2"].astype(str).str.lower().eq("true") if has("contains_kcnq2") else False
df["target_type"] = df["target_type_download"] if has("target_type_download") else "UNKNOWN"
df["is_family_target"] = df["target_type"].eq("PROTEIN FAMILY")
df["kcnq2_specific"] = df["contains_kcnq2"] & ~df["is_family_target"]
df["pchembl_numeric"] = numeric("pchembl_value")
df["standard_value_numeric"] = numeric("standard_value")

spec = df[df["kcnq2_specific"]]

print("\n========== DOWNLOAD SUMMARY ==========")
print("Total activity records:", len(df))
for label, column in [("Unique compounds", "molecule_chembl_id"),
                      ("Unique targets with data", "target_chembl_id"),
                      ("Unique assays", "assay_chembl_id")]:
    print(f"{label}:", df[column].nunique() if has(column) else "unavailable")

print("\n========== COMPOUNDS PER TARGET GROUP ==========")
if has("matched_kcnq_genes") and has("molecule_chembl_id"):
    print(df.groupby(["target_type", "matched_kcnq_genes"])["molecule_chembl_id"].nunique()
            .sort_values(ascending=False).to_string())

print("\n========== KCNQ2-SPECIFIC (family-level targets excluded) ==========")
print("Records:", len(spec), "| unique compounds:", spec["molecule_chembl_id"].nunique())
print("Family-level KCNQ2-containing records set aside:", int((df["contains_kcnq2"] & df["is_family_target"]).sum()))
print("KCNQ2-specific records with pChEMBL:", int(spec["pchembl_numeric"].notna().sum()),
      "| unique compounds with pChEMBL:", spec.loc[spec["pchembl_numeric"].notna(), "molecule_chembl_id"].nunique())
print("KCNQ2-specific unique compounds, KCNQ2 single protein only:",
      spec.loc[spec["target_type"] == "SINGLE PROTEIN", "molecule_chembl_id"].nunique())

for title, column, frame in [
    ("ACTIVITY TYPES (KCNQ2-specific, top 20)", "standard_type", spec),
    ("RELATIONS (all records)", "standard_relation", df),
    ("UNITS (all records)", "standard_units", df),
    ("ASSAY TYPES (all records; see note in README: B may include electrophysiology)", "assay_type", df),
]:
    if has(column):
        print(f"\n========== {title} ==========")
        print(frame[column].value_counts(dropna=False).head(20).to_string())

print("\n========== DATA QUALITY ==========")
for column in ["molecule_chembl_id", "canonical_smiles", "standard_type", "standard_value",
               "standard_units", "standard_relation", "pchembl_value", "assay_chembl_id",
               "assay_type", "target_chembl_id", "data_validity_comment"]:
    if has(column):
        missing = int(df[column].isna().sum())
        print(f"{column}: {missing} missing ({100 * missing / max(len(df), 1):.1f}%)")
if has("data_validity_comment"):
    print("Records with a data_validity_comment (review these):", int(df["data_validity_comment"].notna().sum()))
dup_cols = [c for c in ["molecule_chembl_id", "assay_chembl_id", "standard_type", "standard_value"] if has(c)]
print("Exact duplicate (molecule, assay, type, value) rows:", int(df.duplicated(subset=dup_cols).sum()))
print("Records with censored values (relation not '='):",
      int(df["standard_relation"].notna().sum() - (df["standard_relation"] == "=").sum()) if has("standard_relation") else "n/a")

print("\n========== pChEMBL SUMMARY (all) ==========")
print(df["pchembl_numeric"].describe().to_string())

# ---- Output files ----
if has("target_pref_name_download"):
    summary = (df.groupby(["target_chembl_id", "target_pref_name_download", "target_type", "matched_kcnq_genes"],
                          dropna=False).size().reset_index(name="activity_count")
                 .sort_values("activity_count", ascending=False))
    summary.to_csv(CHEMBL_DIR / "activity_summary_by_target.csv", index=False)

review_cols = [c for c in ["molecule_chembl_id", "target_chembl_id", "target_pref_name_download", "target_type",
                           "matched_kcnq_genes", "kcnq2_specific", "assay_chembl_id", "assay_type",
                           "assay_description", "standard_type", "standard_relation", "standard_value",
                           "standard_units", "pchembl_value", "canonical_smiles",
                           "data_validity_comment", "activity_comment"] if has(c)]
df[review_cols].to_csv(CHEMBL_DIR / "kv7_activity_review.csv", index=False)

# ---- Assay-level template for manual opener/blocker labeling ----
from labeling import MUTANT, SHIFT, review_reasons, suggest_label


if has("assay_chembl_id") and has("assay_description"):
    assays = (df.groupby(["assay_chembl_id", "assay_type", "assay_description", "target_chembl_id",
                          "target_type", "matched_kcnq_genes", "kcnq2_specific"], dropna=False)
                .agg(n_records=("molecule_chembl_id", "size"),
                     n_compounds=("molecule_chembl_id", "nunique"),
                     standard_types=("standard_type", lambda s: ";".join(sorted(s.dropna().astype(str).unique()))))
                .reset_index()
                .sort_values(["kcnq2_specific", "n_records"], ascending=[False, False])
                .reset_index(drop=True))
    assays["suggested_label_HINT_ONLY"] = assays["assay_description"].map(suggest_label)
    reasons = [review_reasons(d, t) for d, t in zip(assays["assay_description"], assays["standard_types"])]
    assays["needs_review"] = [bool(r) for r in reasons]
    assays["review_reasons"] = ["; ".join(r) for r in reasons]
    assays["mentions_mutant_or_W236"] = assays["assay_description"].astype(str).map(lambda t: bool(MUTANT.search(t)))
    assays["mentions_voltage_shift"] = assays["assay_description"].astype(str).map(lambda t: bool(SHIFT.search(t)))
    spec_assays = assays["kcnq2_specific"]
    cum = assays.loc[spec_assays, "n_records"].cumsum() / assays.loc[spec_assays, "n_records"].sum()
    assays["cum_share_of_kcnq2_records"] = cum.round(3)
    assays["manual_label"] = ""  # fill in: opener / blocker / unclear / binding
    assays.to_csv(CHEMBL_DIR / "kv7_assay_review_template.csv", index=False)

    n80 = int((cum < 0.8).sum()) + 1 if len(cum) else 0
    print(f"\nAssay template saved: {len(assays)} assays; {int(spec_assays.sum())} are KCNQ2-specific.")
    print(f"Labeling the top {n80} KCNQ2-specific assays (file is sorted) covers ~80% of KCNQ2-specific records.")

print("\nInspection completed.")