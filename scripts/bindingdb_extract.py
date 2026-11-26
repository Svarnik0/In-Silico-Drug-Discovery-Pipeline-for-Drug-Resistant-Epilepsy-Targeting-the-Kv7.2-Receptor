#!/usr/bin/env python
r"""
Extract the KCNQ2 / KCNQ3 rows from the big BindingDB TSV zip files (streamed straight from the zip; nothing is unzipped to disk).
Usage:  python bindingdb_extract.py OUT.tsv ZIP1 [ZIP2 ...]
Example (type the exact file names, Windows does not expand wildcards): python scripts\bindingdb_extract.py data\external\bindingdb_kcnq.tsv PATENTS.zip ARTICLES.zip
A row is kept when its text contains 'KQT member 2' or 'KQT member 3' (UniProt names of KCNQ2 / KCNQ3) or 'KCNQ2' / 'KCNQ3'.
Prints how many rows, how many have an EC50 value, and how many different articles / patents they come from. No data is changed.
"""
import sys
import zipfile
from collections import Counter

KEYS = ("kqt member 2", "kqt member 3", "kcnq2", "kcnq3")


def main():
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    out, zips = sys.argv[1], sys.argv[2:]
    kept, header, per_file = 0, None, Counter()
    rows = []
    with open(out, "w", encoding="utf-8", newline="") as fo:
        for z in zips:
            with zipfile.ZipFile(z) as zf:
                names = [n for n in zf.namelist() if n.lower().endswith(".tsv")]
                if not names:
                    print(f"{z}: no .tsv inside, skipped")
                    continue
                with zf.open(names[0]) as fh:
                    for i, raw in enumerate(fh):
                        line = raw.decode("utf-8", errors="replace").rstrip("\r\n")
                        if i == 0:
                            if header is None:
                                header = line.split("\t")
                                fo.write(line + "\n")
                            continue
                        low = line.lower()
                        if any(k in low for k in KEYS):
                            fo.write(line + "\n")
                            rows.append(line.split("\t"))
                            kept += 1
                            per_file[z] += 1
    print(f"Kept {kept} rows -> {out}")
    for z, n in per_file.items():
        print(f"  {z}: {n}")
    if header is None or not rows:
        return
    col = {h: i for i, h in enumerate(header)}

    def find(sub):
        return next((i for h, i in col.items() if sub.lower() in h.lower()), None)
    ec, pat, doi, pm = find("EC50"), find("Patent Number"), find("Article DOI"), find("PMID")
    get = lambda r, i: r[i].strip() if i is not None and i < len(r) else ""
    has_ec50 = sum(1 for r in rows if get(r, ec))
    srcs = {get(r, pat) or get(r, doi) or get(r, pm) for r in rows} - {""}
    print(f"Rows with an EC50 value: {has_ec50}; different patents / articles: {len(srcs)}")
    print("Check the columns before trusting this: " + ", ".join(h for h in header if any(s in h for s in ("EC50", "Patent", "DOI", "PMID", "SMILES", "Target Name", "Curation"))))


if __name__ == "__main__":
    main()
