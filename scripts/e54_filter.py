#!/usr/bin/env python
"""
E54 step: novelty filter and pooled series count for a parsed extraction (default: reports/e54_source1_parsed.csv).
Declared in docs/experiment_log.md (E54). No model is run here.
Novel = same rule as the worklist: max Tanimoto (Morgan r2, 2048) to HTS POSITIVES < 0.40 AND Murcko scaffold absent from the HTS set; and not in the ChEMBL Kv7 benchmark set (14-char InChIKey).
Positives = EC50 <= 10 uM. Pools them with the 80 gate-passed Icagen positives (reports/bindingdb_candidates.csv) and re-clusters (Butina 0.50).
Usage: python scripts/e54_filter.py [--file reports/e54_source1_parsed.csv]
"""
import argparse, sys
import numpy as np, pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit.ML.Cluster import Butina
RDLogger.DisableLog("rdApp.*")
ap = argparse.ArgumentParser(); ap.add_argument("--file", default="reports/e54_source1_parsed.csv"); a = ap.parse_args()
MG = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
scaf = lambda s: MurckoScaffold.MurckoScaffoldSmiles(mol=Chem.MolFromSmiles(s))
ik = lambda s: Chem.MolToInchiKey(Chem.MolFromSmiles(s))[:14]
sp = pd.read_csv("data/processed/hts_split.csv")
hs = [s for s in sp["smiles_std"] if isinstance(s, str) and Chem.MolFromSmiles(s)]
hp = [MG.GetFingerprint(Chem.MolFromSmiles(s)) for s in sp.loc[sp["label"] == 1, "smiles_std"] if isinstance(s, str) and Chem.MolFromSmiles(s)]
hscaf = {scaf(s) for s in hs}
bm = pd.read_csv("data/processed/kv7_benchmark_compounds.csv"); chembl = {ik(s) for s in bm["smiles"] if isinstance(s, str) and Chem.MolFromSmiles(s)}
d = pd.read_csv(a.file, dtype=str, keep_default_na=False)
d = d[d["smiles"] != ""].copy(); d["ec"] = pd.to_numeric(d["ec50_uM"], errors="coerce")
print(f"rows with a structure: {len(d)}; EC50 <= 10 uM: {(d['ec'] <= 10).sum()}")
d = d[d["ec"] <= 10].copy()
d["max_sim_hts_pos"] = [max(DataStructs.BulkTanimotoSimilarity(MG.GetFingerprint(Chem.MolFromSmiles(s)), hp)) for s in d["smiles"]]
d["scaffold_new"] = [scaf(s) not in hscaf for s in d["smiles"]]
d["in_chembl"] = [ik(s) in chembl for s in d["smiles"]]
d["novel"] = (d["max_sim_hts_pos"] < 0.40) & d["scaffold_new"] & ~d["in_chembl"]
print(f"in ChEMBL Kv7 set: {d['in_chembl'].sum()}; max Tanimoto to HTS positives < 0.40: {(d['max_sim_hts_pos'] < 0.40).sum()}; scaffold new: {d['scaffold_new'].sum()}; NOVEL (all three): {d['novel'].sum()}")
n = d[d["novel"]].copy()
old = pd.read_csv("reports/bindingdb_candidates.csv", dtype=str, keep_default_na=False)
old = old[old["source"].isin(["US20240336571", "US20240316020"])]
if "new_positive" in old.columns: old = old[old["new_positive"].str.lower().isin(["true", "1", "yes"])]
osmi = [c for c in old.columns if c.lower() in ("smiles", "bindingdb_smiles", "smiles_std")][0]
allsmi = list(old[osmi]) + list(n["smiles"]); lab = ["Icagen-80"] * len(old) + [a.file.split("/")[-1]] * len(n)
f = [MG.GetFingerprint(Chem.MolFromSmiles(s)) for s in allsmi]
dist = [1 - x for i in range(1, len(f)) for x in DataStructs.BulkTanimotoSimilarity(f[i], f[:i])]
cl = Butina.ClusterData(dist, len(f), 0.5, isDistData=True)
print(f"\nPOOLED with the 80 Icagen positives: {len(allsmi)} compounds, {len(cl)} series; sizes {sorted((len(c) for c in cl), reverse=True)}")
print("series containing new-source compounds:", sum(any(lab[i] != 'Icagen-80' for i in c) for c in cl), "| series made only of new-source compounds:", sum(all(lab[i] != 'Icagen-80' for i in c) for c in cl))
k = len(cl); print("tier:", "below 2" if k < 2 else "descriptive (2-5)" if k <= 5 else "intermediate (6-9)" if k <= 9 else "modest (10-20)" if k <= 20 else "exploratory (21-29)" if k < 30 else "candidate G-C replacement (>=30)")
n.drop(columns=["ec"]).to_csv(a.file.replace(".csv", "_novel.csv"), index=False); print("saved", a.file.replace(".csv", "_novel.csv"))
