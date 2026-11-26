"""E53c: apply the E53 gate outcome to the worklist and count independent series.
Keeps only gate-PASSED sources (default: the two Icagen patents), new positives only,
re-clusters (Butina, Tanimoto >= 0.50, Morgan r2 2048 bits) and prints series per tier.
Run: python scripts\\gate_filter_clusters.py
"""
import sys, pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem
from rdkit.ML.Cluster import Butina
PASS = ["US20240336571", "US20240316020"]
W = "reports/bindingdb_candidates.csv"   # per-compound file (bindingdb_worklist.csv is only the per-source summary)
d = pd.read_csv(W, dtype=str, keep_default_na=False)
def col(*names):
    for n in names:
        for c in d.columns:
            if c.lower() == n.lower(): return c
    sys.exit(f"column not found among {names}; columns are {list(d.columns)}")
src, smi = col("source"), col("smiles", "bindingdb_smiles", "smiles_std")
k = d[d[src].isin(PASS)].copy()
if "new_positive" in d.columns:
    k = k[k["new_positive"].str.lower().isin(["true", "1", "yes"])]
print("new positives from passed sources:", len(k)); print(k[src].value_counts().to_string())
fps, keep = [], []
for i, s in zip(k.index, k[smi]):
    m = Chem.MolFromSmiles(s)
    if m is not None:
        fps.append(AllChem.GetMorganFingerprintAsBitVect(m, 2, 2048)); keep.append(i)
dist = []
for i in range(1, len(fps)):
    sims = DataStructs.BulkTanimotoSimilarity(fps[i], fps[:i]); dist.extend(1 - x for x in sims)
cl = Butina.ClusterData(dist, len(fps), 0.5, isDistData=True)
print("independent series (Butina 0.50):", len(cl), "| sizes:", sorted((len(c) for c in cl), reverse=True))
n = len(cl); tier = "below tier 2" if n < 2 else "descriptive (2-5)" if n <= 5 else "intermediate (6-9)" if n <= 9 else "modest (10-20)" if n <= 20 else "exploratory (21-29)" if n < 30 else "candidate G-C replacement (>=30)"
print("tier:", tier, "| source families behind it: 2 (Icagen priorities 2021-11-19 and 2021-12-22)")
