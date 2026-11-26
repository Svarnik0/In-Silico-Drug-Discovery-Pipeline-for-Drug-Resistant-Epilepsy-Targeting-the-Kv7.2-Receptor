#!/usr/bin/env python
"""
E108 (feasibility only): how many of our P / H_art structures are in the Tox21 library files that carry the autofluorescence profiling data? Declared in docs/experiment_log.md BEFORE it is run.
This script COUNTS overlaps and prints file structure. It does NOT read or print any autofluorescence activity value, so the later analysis (if any) cannot be tuned on outcomes.
Input: put the Tox21 files (e.g. tox21-spec-hek293-p1.zip and tox21-spec-hepg2-p1.zip from https://opendata.ncats.nih.gov/public/tox21/assay/data , and, if their tables carry no structures, a Tox21 structure file) in data/external/tox21/ . Zips are unpacked to data/external/tox21/_unzipped/.
Matching: InChIKey connectivity block (first 14 characters) of RDKit-standardised structures, to our unique P and H_art structures (reports/e78_pubchem_groups.csv, as E102/E106); also the full key.
Gate F (feasibility): overlap >= 30 compounds with >= 8 P and >= 8 H_art (connectivity block). Below that the autofluorescence idea is closed; above it, a separate analysis is declared in the log after the column format is known.
Usage: python scripts/tox21_overlap_eval.py
"""
from __future__ import annotations

import zipfile

import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.inchi import MolToInchiKey

from artefact_alternatives_eval import load_pool
from chem_utils import standardize
from common import DIRS, ensure_directories

RDLogger.DisableLog("rdApp.*")
F_TOTAL, F_CLASS = 30, 8


def smiles_column(t):
    """column whose values parse as SMILES (content-based; header names in the raw Tox21 tables are shifted)"""
    best, rate = None, 0.0
    for c in t.columns:
        if str(c).startswith(("DATA", "CONC")):
            continue
        v = t[c].dropna().astype(str).str.strip().str.strip('"')
        v = v[v != ""].unique()[:150]
        if len(v) < 20 or float(pd.Series(v).str.len().mean()) < 6:
            continue
        r = sum(Chem.MolFromSmiles(x) is not None for x in v) / len(v)
        if r > rate:
            best, rate = c, r
    return best if rate >= 0.8 else None


def main():
    ensure_directories()
    P_, R = DIRS["processed"], DIRS["reports"]
    folder = R.parent / "data" / "external" / "tox21"
    if not folder.exists():
        raise SystemExit(f"{folder} does not exist: create it and put the Tox21 files there (stop)")
    out = folder / "_unzipped"
    for z in list(folder.glob("*.zip")):
        with zipfile.ZipFile(z) as zf:
            zf.extractall(out / z.stem)
    files = [f for f in list(folder.glob("*")) + list(out.glob("**/*")) if f.is_file() and f.suffix.lower() in (".txt", ".csv", ".tsv", ".tab")]
    print(f"files found: {len(files)}")
    smiles, keys, tox_cid = {}, {}, set()
    for f in files:
        if "description" in f.name.lower():
            continue
        try:
            t = pd.read_csv(f, sep="\t", dtype=str, keep_default_na=False, quoting=3, on_bad_lines="skip", encoding_errors="replace")
        except Exception as e:
            print(f"   {f.name}: unreadable ({str(e)[:80]})")
            continue
        sc = smiles_column(t)
        kc = [c for c in t.columns if "inchikey" in c.lower()]
        # in the raw Tox21 tables the header is shifted one column to the left of the data (the first data column became the index):
        # the value under 'SAMPLE_NAME' is the SMILES, and the PubChem CID sits under 'CAS'. Detected from content, printed below.
        cidc = "CAS" if sc == "SAMPLE_NAME" else ("PUBCHEM_CID" if "PUBCHEM_CID" in t.columns else None)
        nb = int((t[sc].str.strip() != "").sum()) if sc else 0
        print(f"   {f.name}: {len(t)} rows; SMILES detected by content in column {sc!r} (non-empty {nb}); CID column assumed {cidc!r}; InChIKey column {kc[:1]}")
        if sc:
            for s in t[sc].dropna().unique():
                s = s.strip().strip('"').strip("'").strip()
                if s:
                    smiles.setdefault(s, f.name)
        if cidc:
            for v in pd.to_numeric(t[cidc], errors="coerce").dropna().astype(int).unique():
                tox_cid.add(int(v))
        if kc:
            for k in t[kc[0]].dropna().unique():
                keys.setdefault(k, f.name)
    if not smiles and not keys:
        print("\nNo structure column (SMILES or InChIKey) in the files: a Tox21 structure file is needed (see the docstring). Stop: nothing to count.")
        return
    tox_full, tox_conn = set(), set()
    print("example SMILES strings read:", list(smiles)[:3])
    bad = 0
    for s in smiles:
        m = standardize(s) if isinstance(s, str) and s else None
        if m is None:
            bad += 1
            continue
        k = MolToInchiKey(m)
        if k:
            tox_full.add(k)
            tox_conn.add(k[:14])
    print(f"SMILES strings that could not be standardised: {bad} of {len(smiles)}")
    for k in keys:
        if isinstance(k, str) and len(k) >= 14:
            tox_full.add(k)
            tox_conn.add(k[:14])
    print(f"\nTox21 structures parsed: {len(tox_conn)} distinct connectivity blocks (from {len(smiles)} distinct SMILES strings)")
    if not tox_conn:
        print("DATA GAP, not a result: no usable structure was parsed from the files (see the per-file lines above). Gate F is NOT evaluated.")
        return
    g, y, _ = load_pool(R)
    g["key"] = [MolToInchiKey(m) for m in g["m"]]
    g["conn"] = g["key"].str[:14]
    g["in_conn"] = g["conn"].isin(tox_conn)
    g["in_full"] = g["key"].isin(tox_full)
    sp = pd.read_csv(P_ / "hts_split.csv")
    cc = [c for c in sp.columns if c.lower() in ("cid", "pubchem_cid")][0]
    devc = set(pd.to_numeric(sp.loc[sp["split"] == "dev", cc], errors="coerce").dropna().astype(int))
    g["dev"] = g["cid"].isin(devc)
    g["in_cid"] = g["cid"].isin(tox_cid)
    print(f"(descriptive) overlap by PubChem CID of the Tox21 sample: {int(g['in_cid'].sum())} (P {int((g['in_cid'] & (g['group'] == 'P')).sum())}, H_art {int((g['in_cid'] & (g['group'] == 'H_art')).sum())}); CIDs of salts/mixtures differ from parent CIDs, so the structure match below is the declared one")
    print(f"our unique structures: P {int((g['group'] == 'P').sum())}, H_art {int((g['group'] == 'H_art').sum())}")
    for col, nm in (("in_conn", "connectivity block"), ("in_full", "full InChIKey")):
        s = g[g[col]]
        print(f"   overlap by {nm}: total {len(s)}; P {int((s['group'] == 'P').sum())}, H_art {int((s['group'] == 'H_art').sum())}; dev {int(s['dev'].sum())}, non-dev {int((~s['dev']).sum())}")
    s = g[g["in_conn"]]
    nP, nH = int((s["group"] == "P").sum()), int((s["group"] == "H_art").sum())
    ok = len(s) >= F_TOTAL and nP >= F_CLASS and nH >= F_CLASS
    print(f"\n== PRE-DECLARED READING (E108) ==\n   GATE F (overlap >= {F_TOTAL}, >= {F_CLASS} P and >= {F_CLASS} H_art): {ok}")
    print("   feasible: a separate analysis will be declared once the column format is known" if ok else "   not feasible: the Tox21 autofluorescence route is closed (small overlap)")
    s[["cid", "group", "smi", "dev"]].to_csv(R / "e108_tox21_overlap.csv", index=False)


if __name__ == "__main__":
    main()
