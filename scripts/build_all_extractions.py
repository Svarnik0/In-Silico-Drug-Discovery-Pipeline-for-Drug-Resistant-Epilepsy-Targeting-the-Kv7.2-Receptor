#!/usr/bin/env python
"""Combine every extracted compound table (papers, patents) into ONE csv: reports\\all_extractions_combined.csv.
Columns: origin_file, source, institution, compound, label, value_printed, structure_source, smiles, formula, inchikey, ik14, in_n_files, label_note.
Files in the common schema keep their labels; the Angelini/Icagen patent parses (e54_*) carry no label, so label is left empty and the EC50 (uM) goes to value_printed. No rows are dropped or de-duplicated; in_n_files counts how many files contain the same InChIKey block 1.
Usage: python scripts\\build_all_extractions.py   (run from the project root; missing files are skipped and listed)
"""
from pathlib import Path
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.inchi import MolToInchiKey
RDLogger.DisableLog("rdApp.*")
R = Path("reports") if Path("reports").exists() else Path(".")
COMMON = ["e75_compounds.csv", "e75b_ml213_compounds.csv", "e75c_hernandez_compounds.csv", "e77a_liu_compounds.csv", "e77b_amato_compounds.csv",
          "e81_musella_compounds.csv", "e166_new_paper_compounds.csv", "e167_new_paper_compounds_2.csv", "e171_wang_grtx_rows.csv",
          "e172_knopp_patent_rows.csv", "e186_legacy_patent_rows.csv", "e187_biohaven_wo2023133256_rows.csv", "e189_zhimeng_us11365181_rows.csv", "e190_hansoh_wo2024067819_rows.csv", "e191_valeant_us8293911_rows.csv", "e192_biohaven_wo2023164537_rows.csv", "e195_simcere_wo2014048165_rows.csv", "e199_lundbeck_us10590067_rows.csv", "e200_icagen_roche_us20240316020_rows.csv", "e201_biohaven_wo2023164536_rows.csv", "e202_biohaven_wo2023164538_rows.csv", "e203_neurosearch_us8178544_rows.csv", "e207_ono_us10196358_rows.csv", "e208_biohaven_us12351559_rows.csv"]
E54 = ["e54_source1_parsed.csv", "e54_source2_parsed.csv", "e54_s3_parsed.csv", "e54_s4_parsed.csv", "e54_s5a_parsed.csv", "e54_s5b_parsed.csv"]
OUT = ["origin_file", "source", "institution", "compound", "label", "value_printed", "structure_source", "smiles", "formula", "inchikey", "label_note"]
parts, missing = [], []
for f in COMMON:
    p = R / f
    if not p.exists():
        missing.append(f); continue
    d = pd.read_csv(p, dtype=str, keep_default_na=False)
    d["origin_file"] = f; d["institution"] = d.get("institution", ""); d["label_note"] = ""
    parts.append(d)
for f in E54:
    p = R / f
    if not p.exists():
        missing.append(f); continue
    d = pd.read_csv(p, dtype=str, keep_default_na=False)
    o = pd.DataFrame({"origin_file": f, "source": d["source"], "institution": d.get("institution", ""),
                      "compound": d["compound_no"] if "compound_no" in d else d.get("example_no", ""),
                      "label": "", "value_printed": "EC50 " + d["ec50_as_printed"] + " (" + d["ec50_uM"] + " uM)",
                      "structure_source": "patent name/SMILES as parsed in " + f,
                      "smiles": d["smiles"], "formula": "", "inchikey": "", "label_note": "no label in source file (EC50 kept)"})
    parts.append(o)
A = pd.concat(parts, ignore_index=True)
for c in OUT:
    if c not in A: A[c] = ""
def ik(s):
    m = Chem.MolFromSmiles(s) if s else None
    return MolToInchiKey(m) if m is not None else ""
need = A["inchikey"].eq("")
A.loc[need, "inchikey"] = A.loc[need, "smiles"].map(ik)
A["ik14"] = A["inchikey"].str[:14]
cnt = A[A["ik14"] != ""].groupby("ik14")["origin_file"].nunique()
A["in_n_files"] = A["ik14"].map(cnt).fillna(0).astype(int)
A = A[OUT + ["ik14", "in_n_files"]]
A.to_csv(R / "all_extractions_combined.csv", index=False)
print(f"rows {len(A)}; unique structures {A.loc[A.ik14 != '', 'ik14'].nunique()}; files used {A.origin_file.nunique()}; missing {missing}")
print(A.groupby("origin_file").size().to_string())
print("rows with empty/invalid smiles:", int((A.ik14 == '').sum()))
