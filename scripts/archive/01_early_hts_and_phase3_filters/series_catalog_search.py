#!/usr/bin/env python
"""
E46: substructure search of the Enamine catalogue files for the sulfonylpyrimidine-carboxamide / aminothiadiazole-amide series (declared before the real run; descriptive).
Why: whole-molecule similarity (E38/E41) cannot find analogues of this series because the warhead and the amide partner are what matter (E45: sulfonyl needed, thiadiazole amide needed).
Groups (SMARTS, applied to every catalogue compound):
  S1  exact series        [#6]S(=O)(=O)c1nccc(C(=O)Nc2nncs2)n1              sulfonyl warhead + thiadiazole amide (the 17/17 active pattern)
  S2  partner only        O=C(Nc1nncs1)c1nc([!#1;!$(S(=O)=O)])ncc1          thiadiazole amide of a 2-substituted pyrimidine-4-carboxylic acid WITHOUT the sulfonyl (the E45 negative-control direction)
  S3  warhead, other amide [#6]S(=O)(=O)c1nccc(C(=O)N)n1 but no thiadiazole amide (E45: 1/11 active)
  S4  related electrophile + partner: any 2-sulfonyl azine ([#6]S(=O)(=O)c(:n)) in a molecule that also has a thiadiazole amide C(=O)Nc1nncs1, but not S1  (new-chemistry hypotheses)
For S1 and S4 the maximum Tanimoto to the 18 HTS-active series members (reports/series_sar_members.csv) is reported. Nothing here is scored by C2; hits are hypotheses.
Usage: python scripts/series_catalog_search.py --library Enamine_Catalogue.csv Enamine_IonChannel.csv Enamine_CNS.csv Enamine_Allosteric.csv --smiles-col SMILES --id-col "Catalog ID"
Output: reports/series_catalog_hits.csv
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator

from common import DIRS, PROJECT_DIR, ensure_directories

RDLogger.DisableLog("rdApp.*")
S = {
    "S1_exact_series": "[#6]S(=O)(=O)c1nccc(C(=O)Nc2nncs2)n1",
    "S2_partner_no_sulfonyl": "O=C(Nc1nncs1)c1nc([!#1;!$(S(=O)=O)])ncc1",
    "S3_warhead_other_amide": "[#6]S(=O)(=O)c1nccc(C(=O)N)n1",
    "S_any_sulfonyl_azine": "[#6]S(=O)(=O)c(:n)",
    "S_thiadiazole_amide": "C(=O)Nc1nncs1",
}
P = {k: Chem.MolFromSmarts(v) for k, v in S.items()}
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--library", nargs="+", required=True)
ap.add_argument("--smiles-col", default="SMILES")
ap.add_argument("--id-col", default="Catalog ID")
a = ap.parse_args()
ensure_directories()
R = DIRS["reports"]
gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
ref_fps = []
mp = R / "series_sar_members.csv"
if mp.exists():
    m = pd.read_csv(mp)
    act = m[(m["label"] == 1) & (m["A_sulfonyl_pyrimidine_carboxamide"])]
    ref_fps = [gen.GetFingerprint(Chem.MolFromSmiles(s)) for s in act["smiles"]]
    print(f"{len(ref_fps)} HTS-active series members as similarity references")
hits, summary = [], []
for f in a.library:
    path = Path(f) if Path(f).exists() else PROJECT_DIR / f
    with open(path, encoding="utf-8-sig") as fh:
        first = fh.readline()
    df = pd.read_csv(path, skiprows=1 if first.lower().startswith("sep=") else 0, encoding="utf-8-sig")
    cnt = dict.fromkeys(["S1", "S2", "S3", "S4"], 0)
    for cid, smi in zip(df[a.id_col], df[a.smiles_col]):
        mol = Chem.MolFromSmiles(smi) if isinstance(smi, str) else None
        if mol is None:
            continue
        h = {k: mol.HasSubstructMatch(p) for k, p in P.items()}
        grp = None
        if h["S1_exact_series"]:
            grp = "S1"
        elif h["S2_partner_no_sulfonyl"]:
            grp = "S2"
        elif h["S3_warhead_other_amide"] and not h["S_thiadiazole_amide"]:
            grp = "S3"
        elif h["S_any_sulfonyl_azine"] and h["S_thiadiazole_amide"]:
            grp = "S4"
        if grp:
            cnt[grp] += 1
            sim = max(DataStructs.BulkTanimotoSimilarity(gen.GetFingerprint(mol), ref_fps)) if ref_fps else np.nan
            hits.append({"library": Path(f).name, "id": cid, "smiles": smi, "group": grp, "max_sim_to_active_series": round(float(sim), 3) if sim == sim else np.nan})
    summary.append({"library": Path(f).name, "rows": len(df), **cnt})
print(pd.DataFrame(summary).to_string(index=False))
h = pd.DataFrame(hits).drop_duplicates(["id", "group"]) if hits else pd.DataFrame(columns=["library", "id", "smiles", "group", "max_sim_to_active_series"])
h.sort_values(["group", "max_sim_to_active_series"], ascending=[True, False]).to_csv(R / "series_catalog_hits.csv", index=False)
for g in ["S1", "S2", "S3", "S4"]:
    s = h[h["group"] == g].sort_values("max_sim_to_active_series", ascending=False)
    print(f"\n{g}: {len(s)} compounds")
    if len(s):
        print(s.head(15).to_string(index=False, max_colwidth=80))
print("\nSaved reports/series_catalog_hits.csv. Hits are hypotheses, not measured actives.")
