#!/usr/bin/env python
"""
E55b (descriptive; applies the E55 rule exactly as declared): which compounds have BOTH a wild-type potency (benchmark median_pEC50) and a QUANTITATIVE mutant record?
Reads reports/chembl_mutant_records.csv and reports/chembl_audit_rows.csv. Writes reports/chembl_site_table.csv. No labels are assigned here.
Usage: python scripts/chembl_site_table.py
"""
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold as MS

from common import DIRS

RDLogger.DisableLog("rdApp.*")
R = DIRS["reports"]
rec = pd.read_csv(R / "chembl_mutant_records.csv")
bm = pd.read_csv(R / "chembl_audit_rows.csv")
ik = "inchikey" if "inchikey" in bm.columns else "ik"
bm = bm.drop_duplicates(ik)


def gen(s):
    m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
    if m is None:
        return None
    try:
        return Chem.MolToSmiles(MS.MakeScaffoldGeneric(MS.GetScaffoldForMol(m)))
    except Exception:
        return None


rec["mutant_text"] = rec["assay_variant_mutation"].fillna("").astype(str) + " " + rec["assay_description"].fillna("")
rec["quant"] = rec["standard_value"].notna() & rec["standard_type"].isin(["EC50", "AC50", "Potency", "Activity", "Emax", "Fold", "dV1/2"]) | rec["pchembl_value"].notna()
rec["is_mutant"] = rec["mutant_text"].str.contains(r"W236|F168|F137|L299|S303|V302|A306|A316|A278|mutant|mutation|insensitive", case=False, regex=True)
mut = rec[rec["is_mutant"]]
j = mut.merge(bm[[ik, "median_pEC50", "smiles"]].rename(columns={ik: "inchikey"}), on="inchikey", how="left")
j["generic_scaffold"] = j["smiles"].map(gen)
j.to_csv(R / "chembl_site_table.csv", index=False)

print(f"mutant-type records {len(mut)}; compounds {mut['inchikey'].nunique()}")
print("\nstandard_type x relation of mutant records:")
print(mut.groupby(["standard_type", "standard_relation"], dropna=False).size().to_string())
ok = j[j["median_pEC50"].notna() & j["standard_value"].notna()]
print(f"\ncompounds with a benchmark wild-type pEC50 AND a mutant record with a numeric value: {ok['inchikey'].nunique()} in {ok['generic_scaffold'].nunique()} generic scaffolds")
print("by mutation text (compounds):")
for key in ["W236L", "W236A", "L299A", "S303A", "F168L", "A306T", "A316T", "A278T", "V302A"]:
    n = ok[ok["mutant_text"].str.contains(key)]["inchikey"].nunique()
    print(f"  {key}: {n}")
rule = ok["inchikey"].nunique() >= 20 and ok["generic_scaffold"].nunique() >= 6
print(f"\nE55 rule (>= 20 compounds in >= 6 generic scaffolds with WT and mutant potency): {'MET' if rule else 'NOT MET'}")
cols = ["chembl_id", "assay_chembl_id", "standard_type", "standard_relation", "standard_value", "standard_units", "median_pEC50", "generic_scaffold"]
print("\nrows (first 60):")
print(j[cols].sort_values(["assay_chembl_id"]).head(60).to_string(index=False, max_colwidth=28))
