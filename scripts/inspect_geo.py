"""
Inspect downloaded GEO series: build a sample table and describe the data files.

For each series it
  1. parses the series matrix header (sample titles + characteristics) into a sample table,
  2. writes data/processed/geo/<GSE>_samples_template.csv with a 'suggested_group' guess and an
     empty 'group' column that YOU confirm,
  3. describes every supplementary file: featureCounts matrices, plain tables, and *_RAW.tar archives
     (extracted to suppl/RAW/ with the first lines of the first file printed so the format is visible).

Usage: python scripts/inspect_geo.py [--series GSE134697 GSE127871]
"""
from __future__ import annotations

import argparse
import gzip
import os
import re
import tarfile
from pathlib import Path

import pandas as pd

from common import DIRS, ensure_directories

CONTROL = re.compile(r"control|healthy|non-?epilep|post-?mortem|autopsy", re.I)
HIPPO = re.compile(r"hippocamp|amygdal|\bHC\b|\bDG\b|CA[13]\b|dentate|subicul", re.I)
CORTEX = re.compile(r"neocort|cortex|\bCx\b|temporal lobe cortex|\bTL\b", re.I)


def open_text(path: Path):
    return gzip.open(path, "rt", encoding="utf-8", errors="replace") if path.suffix == ".gz" else \
        path.open("rt", encoding="utf-8", errors="replace")


def parse_series_matrix(path: Path) -> pd.DataFrame:
    """Parse the '!Sample_*' header lines of a GEO series matrix file into a table."""
    fields: dict[str, list[list[str]]] = {}
    with open_text(path) as handle:
        for line in handle:
            if line.startswith("!series_matrix_table_begin"):
                break
            if not line.startswith("!Sample_"):
                continue
            key, *values = line.rstrip("\n").split("\t")
            fields.setdefault(key[len("!Sample_"):], []).append([v.strip().strip('"') for v in values])

    n = len(fields["geo_accession"][0])
    table = pd.DataFrame({"sample_id": fields["geo_accession"][0], "title": fields.get("title", [[""] * n])[0]})
    for number, row in enumerate(fields.get("characteristics_ch1", []), start=1):
        keys = {v.split(":", 1)[0].strip() for v in row if ":" in v}
        name = f"char_{sorted(keys)[0]}" if len(keys) == 1 else f"char_{number}"
        table[re.sub(r"\W+", "_", name).lower()] = [v.split(":", 1)[1].strip() if ":" in v else v for v in row]
    for key in ("source_name_ch1", "description"):
        if key in fields:
            table[key] = fields[key][0]
    return table


def suggest_group(row_text: str) -> str:
    condition = "control" if CONTROL.search(row_text) else "epilepsy"
    if HIPPO.search(row_text) and not CORTEX.search(row_text):
        region = "hippocampus"
    elif CORTEX.search(row_text) and not HIPPO.search(row_text):
        region = "neocortex"
    else:
        region = "unknown"
    return f"{condition}_{region}"


def safe_extract(tar_path: Path, destination: Path) -> list[Path]:
    destination.mkdir(parents=True, exist_ok=True)
    out = []
    with tarfile.open(tar_path) as archive:
        for member in archive.getmembers():
            target = (destination / member.name).resolve()
            if not str(target).startswith(str(destination.resolve()) + os.sep) or not member.isfile():
                continue  # refuse paths that escape the folder, skip non-files
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.extractfile(member) as src, target.open("wb") as dst:
                    dst.write(src.read())
            out.append(target)
    return sorted(out)


def peek_lines(path: Path, n: int = 6) -> None:
    with open_text(path) as handle:
        for _, line in zip(range(n), handle):
            print("      " + line.rstrip("\n")[:160])


def describe_table_file(path: Path, rows: int = 4) -> None:
    name = path.name.lower()
    if name.startswith("filelist"):
        print("   contents:")
        peek_lines(path, 30)
        return
    sep = "," if ".csv" in name else "\t"
    try:
        head = pd.read_csv(path, sep=sep, nrows=rows, comment="#", compression="infer", low_memory=False)
    except Exception as error:  # noqa: BLE001
        print(f"   could not read as a table: {error}")
        return
    if {"Geneid", "Length"} <= set(head.columns):
        annotation = [c for c in ("Geneid", "Chr", "Start", "End", "Strand", "Length") if c in head.columns]
        samples = [c for c in head.columns if c not in annotation]
        print(f"   featureCounts matrix: {len(samples)} sample columns, gene length available (TPM possible)")
        print(f"   example sample columns: {[Path(c.replace(chr(92), '/')).name for c in samples[:3]]}")
        print(f"   example gene IDs: {head['Geneid'].tolist()}")
        counts = head[samples]
        print("   counts look like integers:", bool(((counts.fillna(0) % 1) == 0).all().all()))
        return
    print(f"   columns: {head.shape[1]}  | first columns: {list(head.columns[:6])}")
    print(f"   first column values: {head.iloc[:, 0].tolist()}")
    ens = head.iloc[:, 0].astype(str).str.startswith("ENSG").any()
    print("   gene identifiers:", "Ensembl IDs (a gene map will be downloaded)" if ens else "symbols or other IDs")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--series", nargs="*", help="default: every series folder found in data/raw/geo")
    args = parser.parse_args()

    ensure_directories()
    root = DIRS["geo_raw"]
    series = args.series or sorted(p.name for p in root.iterdir() if p.is_dir() and p.name.startswith("GSE"))
    if not series:
        raise SystemExit("No GEO series found. Run download_geo.py first.")
    out_dir = DIRS["processed"] / "geo"
    out_dir.mkdir(parents=True, exist_ok=True)

    for gse in series:
        print(f"\n================ {gse} ================")
        matrices = sorted((root / gse / "matrix").glob("*series_matrix*"))
        for matrix in matrices:
            table = parse_series_matrix(matrix)
            text = table.drop(columns=["sample_id"]).fillna("").astype(str).agg(" | ".join, axis=1)
            table.insert(2, "suggested_group", text.map(suggest_group))
            table["group"] = ""
            table["patient_id"] = ""
            out = out_dir / f"{gse}_samples_template.csv"
            if out.exists():
                print(f"{out.name} already exists; NOT overwriting your edits (delete it to regenerate).")
                table = pd.read_csv(out)
            else:
                table.to_csv(out, index=False)
                print("Saved:", out)
            print(f"{matrix.name}: {len(table)} samples. Suggested groups:")
            print(table["suggested_group"].value_counts().to_string())
            show = [c for c in table.columns if c not in ("group", "patient_id")]
            print("First rows of the sample table:")
            print(table[show].head(4).to_string(index=False, max_colwidth=40))
            for column in [c for c in table.columns if c.startswith("char_")]:
                print(f"values of {column}: {table[column].astype(str).value_counts().head(8).to_dict()}")
        if not matrices:
            print("No series matrix file found.")

        for path in sorted((root / gse / "suppl").glob("*")):
            if path.is_dir():
                continue
            print(f"\n supplementary: {path.name} ({path.stat().st_size / 1e6:.1f} MB)")
            if path.suffix == ".tar":
                files = safe_extract(path, path.parent / "RAW")
                print(f"   archive contains {len(files)} files, extracted to {path.parent / 'RAW'}")
                for f in files[:3]:
                    print("   ", f.name)
                if files:
                    print(f"   first lines of {files[0].name}:")
                    peek_lines(files[0])
            elif re.search(r"\.(txt|tsv|csv)(\.gz)?$", path.name, re.I):
                describe_table_file(path)
            else:
                print("   (not a plain table; inspect manually)")


if __name__ == "__main__":
    main()