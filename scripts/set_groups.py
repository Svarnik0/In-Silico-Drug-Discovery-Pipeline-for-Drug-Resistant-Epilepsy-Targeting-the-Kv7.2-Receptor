"""
Fill the 'group' column of a GEO samples template from a numeric column, using a threshold.

Example for GSE127871 (seizures per month; <= 4 = low, > 4 = high):
  python scripts/set_groups.py --samples data/processed/geo/GSE127871_samples_template.csv ^
         --column char_seizures_month --threshold 4 --low low_freq --high high_freq

The original file is kept as <name>.bak. Also fills patient_id from the 'title' column when it is empty.
Check the split against the paper's own definition of low/high frequency before relying on it.
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--samples", required=True)
    parser.add_argument("--column", required=True)
    parser.add_argument("--threshold", type=float, required=True, help="values <= threshold go to --low")
    parser.add_argument("--low", default="low")
    parser.add_argument("--high", default="high")
    args = parser.parse_args()

    path = Path(args.samples)
    table = pd.read_csv(path)
    values = pd.to_numeric(table[args.column], errors="coerce")
    if values.isna().any():
        raise SystemExit(f"Non-numeric or missing values in {args.column}: {table.loc[values.isna(), 'sample_id'].tolist()}")
    shutil.copyfile(path, path.with_suffix(path.suffix + ".bak"))
    table["group"] = np_where(values <= args.threshold, args.low, args.high)
    if "patient_id" in table.columns and "title" in table.columns:
        empty = table["patient_id"].astype(object).fillna("").astype(str) == ""
        table["patient_id"] = table["patient_id"].astype(object)
        table.loc[empty, "patient_id"] = table.loc[empty, "title"]
    table.to_csv(path, index=False)
    print(table[["sample_id", "title", args.column, "group"]].to_string(index=False))
    print("\n" + table["group"].value_counts().to_string())
    print(f"\nSaved {path} (backup: {path.with_suffix(path.suffix + '.bak').name})")


def np_where(condition, if_true, if_false):
    return pd.Series([if_true if c else if_false for c in condition], index=condition.index)


if __name__ == "__main__":
    main()
