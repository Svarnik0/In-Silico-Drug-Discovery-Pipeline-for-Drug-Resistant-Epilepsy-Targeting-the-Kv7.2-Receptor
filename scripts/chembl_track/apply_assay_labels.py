"""
Create data/processed/kv7_assay_labels.csv from the assay review template.

Labels for KCNQ2-specific assays come from (1) the keyword hint when the wording is explicit and
the record type agrees, or (2) individual judgments recorded in OVERRIDES below, each with a
confidence level and a note. NOTHING here was verified against the source papers; low/medium
confidence rows are the ones to double-check on the ChEMBL website.

Safe by design: refuses to overwrite an existing labels file (so your edits are never lost)
unless you pass --force.

Usage:
  python scripts/chembl_track/apply_assay_labels.py
  python scripts/chembl_track/apply_assay_labels.py --input kv7_assay_review_template_v2.csv
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))  # scripts/ (common, metrics, stats_utils, chem_utils)

import argparse
from pathlib import Path

import pandas as pd

from common import DIRS, PROJECT_DIR

# assay_id: (label, confidence, note)
OVERRIDES = {
    "CHEMBL5738174": ("opener", "medium",
        "FluxOR protocol text with EC50 plus kon/k_off records. Direction inferred from design "
        "(compound pre-incubation, flux readout), not verified. Keep only EC50 records as potency."),
    "CHEMBL2328836": ("opener", "medium",
        "Fluorescence assay in CHO-K1 KCNQ2/3 cells (same 8 compounds as CHEMBL2328837). Assay format "
        "matches KCNQ2/3 agonist patents that report efficacy vs retigabine; source not verified."),
    "CHEMBL2328837": ("opener", "medium",
        "Efficacy relative to retigabine implies openers; source not verified."),
    "CHEMBL926131": ("opener", "medium",
        "[86Rb] efflux with an EC50 readout; this format is normally used for activators. Not verified."),
    "CHEMBL5130134": ("opener", "medium",
        "Derived potency ratio (retigabine EC50 / compound EC50), not a primary potency value."),
    "CHEMBL768693": ("unclear", "low", "'Effective concentration' with no readout or direction stated."),
    "CHEMBL768694": ("unclear", "low", "'Effective concentration' with no readout or direction stated."),
    "CHEMBL702365": ("unclear", "low",
        "Resting membrane potential in SH-SY5Y cells; direction not stated. May be hyperpolarizing openers."),
    "CHEMBL2169530": ("unclear", "low",
        "Wording says 'Agonist activity' but the record type is 'Inhibition'; contradictory."),
    "CHEMBL4403821": ("opener", "high",
        "W236L mutant. Loss of activity vs wild type (CHEMBL4403811/12) suggests the pore / retigabine site."),
    "CHEMBL4403822": ("opener", "high",
        "F168L 'ICA-insensitive' mutant. F168 lines the ztz240 voltage-sensor pocket in 7CR1; loss of "
        "activity vs wild type suggests that site."),
    "CHEMBL5125942": ("opener", "high",
        "Tested in the presence of ztz240 (occlusion experiment): useful for site assignment."),
    "CHEMBL4235059": ("opener", "high", "Derived potency ratio vs retigabine, not a primary potency value."),
    "CHEMBL4403818": ("opener", "high", "Derived potency ratio vs retigabine, not a primary potency value."),
    "CHEMBL5116585": ("opener", "high", "Derived potency ratio vs retigabine, not a primary potency value."),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", default=str(DIRS["chembl_raw"] / "kv7_assay_review_template.csv"))
    parser.add_argument("--output", default=str(DIRS["processed"] / "kv7_assay_labels.csv"))
    parser.add_argument("--force", action="store_true", help="overwrite an existing labels file")
    args = parser.parse_args()

    in_path = Path(args.input)
    if not in_path.is_absolute():
        in_path = PROJECT_DIR / in_path
    out_path = Path(args.output)
    if out_path.exists() and not args.force:
        raise SystemExit(f"{out_path} already exists; refusing to overwrite your labels. Use --force to replace it.")

    df = pd.read_csv(in_path)
    for column in ("kcnq2_specific", "needs_review"):
        df[column] = df[column].astype(str).str.lower().eq("true")
    df["manual_label"] = df["manual_label"].astype("object")
    df["label_confidence"] = ""
    df["label_note"] = ""

    unresolved = []
    for index, row in df[df["kcnq2_specific"]].iterrows():
        if row["assay_chembl_id"] in OVERRIDES:
            label, confidence, note = OVERRIDES[row["assay_chembl_id"]]
        elif row["needs_review"]:
            unresolved.append(row["assay_chembl_id"])
            continue
        else:
            hint = str(row["suggested_label_HINT_ONLY"]).rstrip("?")
            label, confidence, note = (hint if hint in ("opener", "blocker") else "unclear"), "high", ""
        df.loc[index, ["manual_label", "label_confidence", "label_note"]] = [label, confidence, note]

    if unresolved:
        raise SystemExit(f"Flagged assays without an override (add them to OVERRIDES): {unresolved}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)

    spec = df[df["kcnq2_specific"]]
    print("KCNQ2-specific assays by label and confidence:")
    print(spec.groupby(["manual_label", "label_confidence"]).agg(assays=("n_records", "size"), records=("n_records", "sum")))
    print("Saved:", out_path)


if __name__ == "__main__":
    main()
